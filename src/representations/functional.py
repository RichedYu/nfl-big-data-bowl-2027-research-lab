"""Training-only covariance components for unbalanced three-level curves."""
import numpy as np

from src.dynamics.conditional import logdensity


def outer(x):
    return np.outer(x,x)


def positive(cov):
    """Project sampling-indefinite moments onto the positive semidefinite cone."""
    values,vectors = np.linalg.eigh((cov+cov.T)/2)
    return (vectors*np.maximum(values,0))@vectors.T, values


def components(curves, athletes, games):
    """Use raw cross-products across distinct games and within the same game.

    Equal weighting is applied to eligible athletes, then games or game pairs.
    Pairing distinct plays removes the play-specific term from the first two
    moments, regardless of the number of observed plays in a game.
    """
    curve, athletes, games = np.asarray(curves), np.asarray(athletes), np.asarray(games)
    total, same, across = [],[],[]
    for athlete in np.unique(athletes):
        member = athletes == athlete
        means, within, vv = [],[],[]
        for game in np.unique(games[member]):
            c = curve[member & (games==game)]
            square = c.T@c
            vv.append(square/len(c))
            m = c.mean(0)
            means.append(m)
            if len(c)>1:
                within.append((len(c)**2*outer(m)-square)/(len(c)*(len(c)-1)))
        total.append(np.mean(vv,axis=0))
        if within:
            same.append(np.mean(within,axis=0))
        if len(means)>1:
            u = np.asarray(means)
            across.append((outer(u.sum(0))-u.T@u)/(len(u)*(len(u)-1)))
    if not same or not across:
        raise ValueError("Repeated games and repeated plays are required")
    t,s,a = (np.mean(rows,axis=0) for rows in (total,same,across))
    raw = [a,s-a,t-s]
    return [positive(c) for c in raw],t,[len(total),len(same),len(across)]


def leading(cov,n):
    return np.linalg.eigh(cov)[1][:,-n:][:,::-1]


def models(residual, athletes, games, rank, noise):
    pieces,pooled,n = components(residual,athletes,games)
    a,g,e = (item[0] for item in pieces)
    fixed = np.zeros((8,3))
    fixed[::2,0], fixed[::2,1], fixed[1::2,2] = np.ones(4)/2, np.array([-3,-1,1,3])/np.sqrt(20),np.ones(4)/2
    pooled_basis = leading(pooled,rank)
    span = np.column_stack([leading(c,1) for c in (a,g,e)])
    multilevel = np.linalg.svd(span,full_matrices=False)[0][:,:rank]
    strategies = {}
    diagonal = np.diag(np.maximum(np.diag(pooled),noise))
    for name,basis in (("template",np.zeros((8,0))),("fixed",fixed),
                       ("pooled",pooled_basis),("multilevel",multilevel)):
        projector = basis@basis.T
        covariance = (diagonal if name=="template" else
                      projector@(a+g+e if name=="multilevel" else pooled)@projector
                      +(np.eye(8)-projector)@diagonal@(np.eye(8)-projector))
        covariance += noise*np.eye(8)
        strategies[name] = (basis,covariance)
    return strategies,pieces,n


def evaluate(residual, basis, covariance):
    projected = residual@basis@basis.T
    return ((residual-projected)**2).mean(1), -logdensity(residual,covariance)
