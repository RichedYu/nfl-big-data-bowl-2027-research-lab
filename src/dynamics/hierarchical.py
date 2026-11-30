"""Gaussian athlete, game, and play likelihoods and sequential conditioning."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

from src.dynamics.conditional import logdensity


def block(tau, diagonal):
    """Covariance of game means from a shared athlete intercept."""
    diagonal = np.asarray(diagonal)
    return tau + np.diag(diagonal)


def update(tau, residual, diagonal):
    """Posterior mean and variance of an athlete intercept."""
    residual, diagonal = np.asarray(residual), np.asarray(diagonal)
    posterior = 1/(1/tau+np.sum(1/diagonal))
    return posterior*np.sum(residual/diagonal), posterior


def joint_nll(residual, tau, diagonal):
    return float(-logdensity(np.asarray(residual)[None],block(tau,diagonal))[0])


def prequential(residual, tau, diagonal):
    """Score each game before conditioning on its observed outcome."""
    precision, numerator = 1/tau, 0.
    score, mean, variance = [], [], []
    for r,d in zip(residual,diagonal):
        m, v = numerator/precision, d+1/precision
        mean.append(m)
        variance.append(v)
        score.append(-norm.logpdf(r,loc=m,scale=np.sqrt(v)))
        precision += 1/d
        numerator += r/d
    return np.asarray(score),np.asarray(mean),np.asarray(variance)


def play_nll(residual, games, tau, gamma, sigma):
    """Direct play-level covariance likelihood for verifying the collapsed fit."""
    r, g = np.asarray(residual), np.asarray(games)
    covariance = tau + gamma*np.equal.outer(g,g)+sigma*np.eye(len(r))
    return float(-logdensity(r[None],covariance)[0])


@dataclass
class Fit:
    location: np.ndarray
    persistent: np.ndarray
    within: np.ndarray
    log_game: float
    converged: bool
    iterations: int
    objective: float

    def variances(self, athlete_scale, play_scale):
        return np.exp(athlete_scale@self.persistent), np.exp(self.log_game), np.exp(play_scale@self.within)


class Design:
    """An unbalanced set of plays with athlete-level variance designs."""
    def __init__(self, y, x, player, games, athlete_scale, play_scale):
        self.y, self.x = np.asarray(y), np.asarray(x)
        _, self.player, counts = np.unique(player,return_inverse=True,return_counts=True)
        groups = np.column_stack((self.player,games))
        keys, self.game, self.count = np.unique(groups,axis=0,return_inverse=True,return_counts=True)
        self.owner = keys[:,0].astype(int)
        self.a, self.w = np.asarray(athlete_scale), np.asarray(play_scale)
        self.plays = counts
        self.game_counts = np.bincount(self.owner)
        self.weight = counts.mean()/counts

    def evaluate(self, theta, penalty=None, athlete_equal=False, gradient=False):
        """Collapse game means using determinant and inverse rank-one identities."""
        n,k = self.x.shape[1],self.a.shape[1]
        location, persistent, within = theta[:n],theta[n:n+k],theta[n+k:-1]
        tau, sigma, gamma = np.exp(self.a@persistent),np.exp(self.w@within),np.exp(theta[-1])
        owner, game, p, m = self.owner,self.game,self.player,self.count
        r = self.y-self.x@location
        rbar = np.bincount(game,weights=r)/m
        centered = r-rbar[game]
        sse = np.bincount(p,weights=centered**2)
        d = gamma+sigma[owner]/m
        q = np.bincount(owner,weights=1/d)
        u = np.bincount(owner,weights=rbar/d)
        v = 1/(1/tau+q)
        post = v*u
        conditional = (rbar-post[owner])/d
        within_count = self.plays-self.game_counts
        normalizer = np.bincount(owner,weights=np.log(m*d))
        quad = np.bincount(owner,weights=rbar**2/d)-v*u**2
        losses = .5*(self.plays*np.log(2*np.pi)+within_count*np.log(sigma)+sse/sigma
                     +normalizer+np.log1p(tau*q)+quad)
        weight = self.weight if athlete_equal else np.ones(len(tau))
        value = float(weight@losses)
        if penalty is not None:
            value += .5*float(np.dot(penalty,theta**2))
        if not gradient:
            return value
        variance_score = 1/d-v[owner]/d**2-conditional**2
        grad = np.r_[
            -self.x.T@(weight[p]*(centered/sigma[p]+(conditional/m)[game])),
            self.a.T@(.5*weight*tau*(q/(1+tau*q)-(u/(1+tau*q))**2)),
            self.w.T@(.5*weight*(within_count-sse/sigma+np.bincount(
                owner,weights=variance_score*sigma[owner]/m))),
            .5*gamma*np.dot(weight[owner],variance_score),
        ]
        if penalty is not None:
            grad += penalty*theta
        return value,grad


def fit(design, penalties):
    n,k,w = design.x.shape[1],design.a.shape[1],design.w.shape[1]
    init = np.zeros(n+k+w+1)
    init[:n] = np.linalg.lstsq(design.x,design.y,rcond=None)[0]
    typical = max(.02,np.var(design.y-design.x@init[:n])/3)
    init[[n,n+k,-1]] = np.log(typical)
    bounds = ([(None,None)]*n + [(-9.,6.)]+[(-2.,2.)]*(k-1)
              +[(-9.,6.)]+[(-2.,2.)]*(w-1)+[(-9.,6.)])
    answer = minimize(design.evaluate,init,args=(penalties,True,True),jac=True,
                      method="L-BFGS-B",bounds=bounds,options={"maxiter":330,"ftol":1e-10,"gtol":1e-6})
    v = answer.x
    return Fit(v[:n],v[n:n+k],v[n+k:-1],float(v[-1]),
               bool(answer.success),int(answer.nit),float(answer.fun))
