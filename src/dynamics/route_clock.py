"""Native observed speed and discrete competing-event mass functions."""
import numpy as np


def speed(xy, seconds, span=5, native=.1, tolerance=.0005):
    """Net displacement speed and chord-to-length ratio on complete observed windows."""
    xy, seconds = np.asarray(xy), np.asarray(seconds)
    out = np.full(len(xy),np.nan)
    ratio = out.copy()
    finite = np.isfinite(seconds) & np.isfinite(xy).all(axis=1)
    if len(xy) <= span:
        return out,ratio
    good = finite[:-span].copy()
    for lag in range(1,span+1):
        good &= finite[lag:len(xy)-span+lag]
    step = np.diff(seconds)
    for lag in range(span):
        good &= np.abs(step[lag:len(xy)-span+lag]-native)<=tolerance
    ix = np.flatnonzero(good)
    delta = np.linalg.norm(xy[ix+span]-xy[ix],axis=1)
    length = np.linalg.norm(np.diff(xy,axis=0),axis=1)
    total = sum(length[ix+k] for k in range(span))
    out[ix+span] = delta/(seconds[ix+span]-seconds[ix])
    ratio[ix+span] = np.divide(delta,total,out=np.ones_like(delta),where=total>0)
    return out,ratio


def classify(speed, observed, limit, terminal, threshold):
    """Return observed endpoint, risk length and first possible unknown event tick."""
    horizon = len(observed)-1
    football = min(limit,horizon+1)
    valid = np.flatnonzero(~np.asarray(observed,bool))
    loss = valid[0] if len(valid) else horizon+1
    longest = min(loss,football,horizon+1)
    hits = np.asarray(speed)>=threshold
    yes = np.flatnonzero(hits[:-1]&hits[1:])+1
    yes = yes[yes<longest]
    if len(yes):
        return "speed",int(yes[0]),None
    if football<=loss and football<=horizon and terminal:
        return terminal,int(football),None
    if loss<=horizon and loss<football:
        first_possible = max(6,int(loss)+(1 if loss>=5 and not hits[loss-1] else 0))
        can_attain = first_possible<=horizon and first_possible<football
        return ("tracking_censor",int(max(0,loss-1)),first_possible if can_attain else None)
    return "administrative",horizon,None


def mass(prob):
    """Route-level probability mass indexed by tick and cause, plus horizon survival."""
    p = np.asarray(prob)
    survived = np.cumprod(p[...,0],axis=-1)
    prefix = np.concatenate((np.ones_like(survived[...,:1]),survived[...,:-1]),axis=-1)
    return prefix[...,None]*p[...,1:],survived


def route_loss(prob, tick, cause):
    """Log score of event mass, or of continued survival at the latest observed tick."""
    p = np.asarray(prob)
    c = np.asarray(cause)
    n = np.asarray(tick)-1
    idx = np.arange(len(p))
    event,survive = mass(p)
    value = np.where(c==0,survive[idx,n],event[idx,n,np.maximum(c-1,0)])
    return -np.log(np.maximum(value,1e-300))
