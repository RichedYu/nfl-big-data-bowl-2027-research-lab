"""Gaussian and mixture trajectory conditioning on arbitrary measured coordinates."""
from math import comb
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.special import logsumexp


def bernstein(time,degree):
    t=np.asarray(time)/np.max(time)
    return np.stack([comb(degree,k)*t**k*(1-t)**(degree-k) for k in range(degree+1)],axis=-1)


def condition(mean,cov,obs,values,target,noise):
    """Conditional predictive Gaussian; values can be batched with the shared index mask."""
    obs=np.asarray(obs,dtype=int)
    target=np.asarray(target,dtype=int)
    marginal=cov[np.ix_(target,target)]
    if not len(obs):
        return mean[...,target],marginal,np.zeros(mean.shape[:-1])
    oo=cov[np.ix_(obs,obs)]+noise**2*np.eye(len(obs))
    cross=cov[np.ix_(obs,target)]
    chol=cho_factor(oo)
    gain=cho_solve(chol,cross)
    residual=values-mean[...,obs]
    out=mean[...,target]+residual@gain
    return out,marginal-cross.T@gain,logdensity(residual,oo)


def logdensity(residual,cov):
    factor=np.linalg.cholesky(cov)
    z=solve_triangular(factor,residual.T,lower=True).T
    return -.5*(np.sum(z*z,axis=-1)+2*np.log(np.diag(factor)).sum()+cov.shape[0]*np.log(2*np.pi))


def mixture_log_density(target,means,covs,logweights):
    parts=np.stack([logdensity(target-mean,cov) for mean,cov in zip(means,covs)],axis=-1)
    return logsumexp(logweights+parts,axis=-1)
