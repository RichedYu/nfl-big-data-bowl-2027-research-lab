"""Shared local temporal encoder and displacement-preserving composition."""
import numpy as np
from scipy.interpolate import CubicSpline
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


def interpolate(paths, observed, cubic=False):
    """Fill positions for a baseline, keeping the observation mask with the caller."""
    paths=np.asarray(paths)
    masks=np.broadcast_to(observed, paths.shape[:-1])
    result=np.empty(paths.shape)
    t=np.arange(paths.shape[-2])
    for i,(path,mask) in enumerate(zip(paths,masks)):
        if mask.sum()<2:
            raise ValueError("Interpolation requires at least two measured positions")
        if cubic and mask.sum()>=4:
            result[i]=CubicSpline(t[mask],path[mask],axis=0)(t)
        else:
            result[i]=np.column_stack([np.interp(t,t[mask],coord[mask]) for coord in path.T])
    return result


def inputs(paths, observed, time):
    observed=np.broadcast_to(observed,paths.shape[:-1])
    reference=interpolate(paths,observed)
    delta=np.diff(reference,axis=1,prepend=reference[:,:1])
    time=np.broadcast_to(np.asarray(time),observed.shape)
    dt=np.diff(time,axis=1,prepend=time[:,:1])
    measured_step=observed & np.roll(observed,1,axis=1)
    measured_step[:,0]=False
    x=np.concatenate([delta,dt[...,None],observed[...,None],measured_step[...,None]],axis=2)
    return x.reshape(len(paths),-1),reference


class LocalEncoder:
    """Small shared bottleneck with masked residual reconstruction and causal readout."""

    def __init__(self,width,latent,epochs,seed):
        self.config=(width,latent,epochs,seed)

    def fit(self,paths,future,masks,time):
        width,latent,epochs,seed=self.config
        batches=[]
        targets=[]
        truth=paths-paths[:,:1]
        ahead=future-paths[:,-1:]
        for mask in masks:
            x,interp=inputs(paths,mask,time)
            residual=truth-(interp-interp[:,:1])
            y=np.concatenate([residual.reshape(len(paths),-1),ahead.reshape(len(paths),-1)],axis=1)
            batches.append(x)
            targets.append(y)
        x=np.concatenate(batches)
        y=np.concatenate(targets)
        self.scale=StandardScaler().fit(x)
        self.target_scale=np.maximum(y.std(axis=0), .035)
        self.net=MLPRegressor(hidden_layer_sizes=(width,latent),activation="tanh",
                              solver="adam",max_iter=epochs,batch_size=128,
                              learning_rate_init=.004,random_state=seed)
        self.net.fit(self.scale.transform(x),y/self.target_scale)
        self.frames=paths.shape[1]
        return self

    def encode(self,paths,observed,time):
        x,_=inputs(paths,observed,time)
        z=self.scale.transform(x)
        for w,b in zip(self.net.coefs_[:-1],self.net.intercepts_[:-1]):
            z=np.tanh(z@w+b)
        return z

    def decode(self,z,paths,observed):
        reference=interpolate(paths,observed)
        y=(z@self.net.coefs_[-1]+self.net.intercepts_[-1])*self.target_scale
        residual=y[:,:2*self.frames].reshape(reference.shape)
        decoded=np.where(np.broadcast_to(observed,paths.shape[:-1])[...,None],reference,reference+residual)
        return decoded,y[:,2*self.frames:].reshape(len(paths),-1,2)+reference[:,-1:]

    def state(self):
        values={"input_mean":self.scale.mean_,"input_scale":self.scale.scale_,"target_scale":self.target_scale}
        for i,(w,b) in enumerate(zip(self.net.coefs_,self.net.intercepts_)):
            values[f"w{i}"]=w
            values[f"b{i}"]=b
        return values


def compose(left,right):
    """Join relative decoded pieces at a common endpoint on the native grid."""
    return np.concatenate([left, right[...,1:,:]-right[...,:1,:]+left[...,-1:,:]],axis=-2)
