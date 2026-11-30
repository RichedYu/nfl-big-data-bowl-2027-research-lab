"""Two-task Gaussian effects with exact game-route cell likelihood."""
import numpy as np
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.optimize import minimize, minimize_scalar

from src.dynamics.conditional import logdensity


def covariance(left, right, games_left, games_right, task, game):
    return left@task@right.T + game*np.equal.outer(games_left,games_right)


def noise_cov(load, games, counts, task, game, play):
    return covariance(load,load,games,games,task,game)+np.diag(play/np.asarray(counts))


def condition(mean, cov, known, observed, target):
    """Condition a joint forecast on known coordinates using a Cholesky solve."""
    target = np.asarray(target,int)
    known = np.asarray(known,int)
    future = cov[np.ix_(target,target)]
    if not len(known):
        return mean[target],future
    cross = cov[np.ix_(known,target)]
    factor = cholesky(cov[np.ix_(known,known)],lower=True)
    gain = cho_solve((factor,True),cross)
    moment = mean[target]+(observed-mean[known])@gain
    return moment,future-cross.T@gain


def cells(values, games, task):
    """Collapse repeated observations with identical random-effect loadings."""
    keys,group,count = np.unique(np.column_stack([games,task]),axis=0,return_inverse=True,return_counts=True)
    aggregate = np.zeros((len(keys),values.shape[1]))
    np.add.at(aggregate,group,values)
    aggregate /= count[:,None]
    within = values-aggregate[group]
    return aggregate,within.T@within,keys[:,0],np.eye(2)[keys[:,1].astype(int)],count


def collapsed_nll(residual,games,task_index,task,game,play):
    mean,ss,g,l,n = cells(np.asarray(residual)[:,None],games,task_index)
    base = -logdensity(mean.T,noise_cov(l,g,n,task,game,play))[0]
    return float(base+.5*((sum(n)-len(n))*np.log(2*np.pi*play)+np.log(n).sum()+ss[0,0]/play))


def fit_tasks(y,x,player,games,tasks,correlation_penalty,location_penalty=2.,modes=("m0","m1","m2","m3")):
    """Profile the common context mean; M3 changes only M2's correlation."""
    data = np.column_stack((y,x))
    blocks = [cells(data[player==p],games[player==p],tasks[player==p]) for p in np.unique(player)]
    widths = np.array([sum(z[-1]) for z in blocks])
    weights = widths.mean()/widths
    n = len(y)

    def criterion(task,game,play,frozen=None):
        gram = np.zeros((data.shape[1],data.shape[1]))
        logdet = 0.
        for weight,(d,gram_w,g,l,m) in zip(weights,blocks):
            a = cholesky(noise_cov(l,g,m,task,game,play),lower=True)
            v = solve_triangular(a,d,lower=True)
            gram += weight*(v.T@v+gram_w/play)
            logdet += weight*(2*np.log(a.diagonal()).sum()+np.log(m).sum()
                              +(m.sum()-len(m))*np.log(play))
        penalty = np.eye(x.shape[1])*location_penalty
        penalty[0,0] = 0.
        beta = (np.linalg.solve(gram[1:,1:]+penalty+1e-10*np.eye(x.shape[1]),gram[1:,0])
                if frozen is None else frozen)
        residual = np.r_[1.,-beta]
        return float(.5*(logdet+residual@gram@residual+beta@penalty@beta)/n),beta

    def unpack(u,mode):
        var = np.exp(u)
        if mode=="m0":
            task = np.zeros((2,2))
        elif mode=="m1":
            task = np.full((2,2),var[2])
        else:
            task = np.diag(var[2:])
        return task,var[0],var[1]

    def package(k,g,s,b,result,niter,rho):
        return {"task":k.tolist(),"game":float(g),"play":float(s),"beta":b.tolist(),
                "converged":bool(result),"iterations":int(niter),"rho":float(rho),
                "boundary":bool(min(g,s)<=np.exp(-8.99) or
                                np.any((np.diag(k)>0)&(np.diag(k)<=np.exp(-8.99))))}

    out = {}
    for mode,d in (("m0",2),("m1",3),("m2",4)):
        if mode not in modes and not (mode=="m2" and "m3" in modes):
            continue
        pos = minimize(lambda u:criterion(*unpack(u,mode))[0],
                       np.log([.08,.5,.06,.06][:d]),method="L-BFGS-B",bounds=[(-9,4)]*d,
                       options={"maxiter":140,"ftol":1e-10})
        k,g,s = unpack(pos.x,mode)
        beta = criterion(k,g,s)[1]
        out[mode] = package(k,g,s,beta,pos.success,pos.nit,1. if mode=="m1" else 0.)
    if "m3" in modes:
        base = out["m2"]
        k,g,s,beta = map(np.asarray,(base["task"],base["game"],base["play"],base["beta"]))
        cross = np.sqrt(k[0,0]*k[1,1])
        def candidate(r):
            return k+np.array([[0,r*cross],[r*cross,0]])
        pos = minimize_scalar(lambda r:criterion(candidate(r),g,s,beta)[0]+.5*correlation_penalty*r*r,
                              bounds=(-.95,.95),method="bounded",options={"xatol":1e-6})
        rho = pos.x if pos.success and base["converged"] else 0.
        out["m3"] = package(candidate(rho),g,s,beta,pos.success and base["converged"],pos.nfev,rho)
        out["m3"]["boundary"] = bool(out["m3"]["boundary"] or abs(rho)>.949)
    return out
