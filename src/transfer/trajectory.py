"""Low-dimensional motion distributions and a matched direct Gaussian baseline."""
import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm
from sklearn.linear_model import Ridge
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from src.dynamics.conditional import bernstein, condition, mixture_log_density


def shrink(values,frac,weight):
    centered=values-np.average(values,axis=0,weights=weight)
    cov=(centered*weight[:,None]).T@centered/weight.sum()
    return (1-frac)*cov+frac*np.diag(np.diag(cov))+np.eye(cov.shape[0])*1e-7


class MotionPrior:
    def __init__(self,cfg):
        self.cfg=cfg

    def transfer(self,x,path,weights,mixture_rows=None):
        """Fit a shared regression mean and probabilistic motion-basis residual."""
        self.design=np.kron(bernstein(np.arange(1,path.shape[1]+1)*.1,4),np.eye(2))
        values=path.reshape(len(path),-1)
        coef=np.linalg.lstsq(self.design,values.T,rcond=None)[0].T
        self.scaler=None
        self.model=None
        if x.shape[1]:
            self.scaler=StandardScaler().fit(x,sample_weight=weights)
            self.model=Ridge(alpha=self.cfg["ridge"]).fit(self.scaler.transform(x),coef,sample_weight=weights)
        self.intercept=np.average(coef,axis=0,weights=weights)
        trained=self.coef_mean(x)
        resid=coef-trained
        self.model_error=np.maximum(np.average((values-coef@self.design.T)**2,axis=0,weights=weights),1e-5)
        cov=shrink(resid,self.cfg["cov_shrink"],weights)
        self.components=[(1.,np.zeros(cov.shape[0]),cov)]
        self.bic_gain=None
        if mixture_rows is not None and len(mixture_rows)>35:
            sub=resid[mixture_rows]
            scale=np.maximum(sub.std(axis=0),1e-4)
            z=sub/scale
            models=[GaussianMixture(k,covariance_type='diag',random_state=self.cfg["seed"],
                                    n_init=3,reg_covar=.03).fit(z) for k in (1,2)]
            self.bic_gain=float(models[0].bic(z)-models[1].bic(z))
            fitted=models[1]
            if self.bic_gain>10 and fitted.weights_.min()>.10:
                self.components=[(pi,mean*scale,.9*np.diag(var*scale**2)+.1*cov)
                                 for pi,mean,var in zip(fitted.weights_,fitted.means_,fitted.covariances_)]
        return self

    def coef_mean(self,x):
        if self.model is None:
            return np.broadcast_to(self.intercept,(len(x),len(self.intercept)))
        return self.model.predict(self.scaler.transform(x))

    def condition(self,x,observed,observations,target):
        prior=self.coef_mean(x)
        means=[];covs=[];logweights=[]
        for weight,offset,cov in self.components:
            marginal=(prior+offset)@self.design.T
            joint=self.design@cov@self.design.T+np.diag(self.model_error)
            m,c,density=condition(marginal,joint,observed,observations,target,self.cfg["measurement_sd"])
            means.append(m)
            covs.append(c)
            logweights.append(np.log(weight)+density)
        prob=np.stack(logweights,axis=-1)
        return means,covs,prob-logsumexp(prob,axis=-1,keepdims=True)

    def state(self):
        state={"basis":self.design,"intercept":self.intercept,"model_error":self.model_error,
               "weights":np.asarray([v[0] for v in self.components]),"centers":np.stack([v[1] for v in self.components]),
               "coefficient_covariance":np.stack([v[2] for v in self.components])}
        if self.model is not None:
            state.update(x_mean=self.scaler.mean_,x_scale=self.scaler.scale_,coef=self.model.coef_,
                         ridge_intercept=self.model.intercept_)
        return state


def direct(train,y,test,weights,cfg,shrink_fraction=None):
    scaler=StandardScaler().fit(train,sample_weight=weights)
    ridge=Ridge(alpha=cfg["ridge"]).fit(scaler.transform(train),y,sample_weight=weights)
    residual=y-ridge.predict(scaler.transform(train))
    cov=shrink(residual,cfg["cov_shrink"] if shrink_fraction is None else shrink_fraction,weights)
    return [ridge.predict(scaler.transform(test))],[cov],np.zeros((len(test),1))


def quantile(means,covs,logweights,q):
    sd=np.stack([np.sqrt(np.diag(c)) for c in covs])
    if len(means)==1:
        return means[0]+norm.ppf(q)*sd[0]
    a=np.stack(means)
    lo=np.min(a-8*sd[:,None,:],axis=0)
    hi=np.max(a+8*sd[:,None,:],axis=0)
    for _ in range(25):
        mid=(lo+hi)/2
        cdf=np.sum(norm.cdf((mid[None]-a)/sd[:,None,:])*np.exp(logweights.T)[...,None],axis=0)
        lo=np.where(cdf<q,mid,lo)
        hi=np.where(cdf>=q,mid,hi)
    return (lo+hi)/2


def evaluate(y,means,covs,logweights,rng,draws):
    mean=np.sum(np.stack(means)*np.exp(logweights.T)[...,None],axis=0)
    low=quantile(means,covs,logweights,.1)
    high=quantile(means,covs,logweights,.9)
    prob=np.exp(logweights).cumsum(axis=-1)
    samples=[]
    for _ in range(2):
        u=rng.random((draws,len(y)))
        z=rng.normal(size=(draws,*y.shape))
        index=np.minimum((u[...,None]>prob[None]).sum(axis=-1),len(means)-1)
        sample=np.zeros_like(z)
        for k,(m,c) in enumerate(zip(means,covs)):
            candidate=z@np.linalg.cholesky(c).T+m[None]
            sample=np.where((index==k)[...,None],candidate,sample)
        samples.append(sample)
    first,second=samples
    score={"nlpd":-mixture_log_density(y,means,covs,logweights),
           "mse":np.mean((y-mean)**2,axis=1),"coverage80":np.mean((y>=low)&(y<=high),axis=1),
           "width80":np.mean(high-low,axis=1),"energy":np.mean(np.linalg.norm(first-y,axis=-1)
                        -.5*np.linalg.norm(first-second,axis=-1),axis=0),
           "final_position_error":np.linalg.norm((y-mean)[:,-2:],axis=1)}
    return score,(mean,low,high,first)
