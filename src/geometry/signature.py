"""Truncated signatures of ordered piecewise-linear paths with native time."""
import numpy as np


def compose(left, right):
    """Chen product preserving both concatenation order and increment cross terms."""
    if len(left) != len(right) or len(left) not in (2, 3):
        raise ValueError("Choose a common signature depth of 2 or 3")
    a, b = left[:2]
    c, d = right[:2]
    l2 = b + d + np.einsum('...i,...j->...ij', a, c)
    if len(left) == 2:
        return a+c, l2
    l3 = (left[2] + right[2] + np.einsum('...ij,...k->...ijk', b,c)
          + np.einsum('...i,...jk->...ijk',a,d))
    return a+c, l2, l3


def encode(path, depth=2):
    """Signatures of batches of finite paths, with shape (..., time, channel)."""
    p=np.asarray(path,dtype=float)
    if depth not in (2,3) or p.ndim<2 or p.shape[-2]<2 or not np.isfinite(p).all():
        raise ValueError("Need finite complete paths and depth 2 or 3")
    ds=np.diff(p,axis=-2)
    prototype=ds[...,0,:]
    dim=p.shape[-1]
    result=tuple(np.zeros(prototype.shape[:-1]+(dim,)*i) for i in range(1,depth+1))
    for inc in np.moveaxis(ds,-2,0):
        twice=np.einsum('...i,...j->...ij',inc,inc)
        piece=(inc,twice/2)
        if depth==3:
            piece+= (np.einsum('...ij,...k->...ijk',twice,inc)/6,)
        result=compose(result,piece)
    return result


def log_features(signature):
    """Tensor-log coordinates, keeping independent level-two antisymmetric entries."""
    a,b=signature[:2]
    log2=b-.5*np.einsum('...i,...j->...ij',a,a)
    row,col=np.triu_indices(a.shape[-1],1)
    parts=[a,log2[...,row,col]]
    if len(signature)==3:
        log3=(signature[2]-.5*(np.einsum('...i,...jk->...ijk',a,b)
                               +np.einsum('...ij,...k->...ijk',b,a))
              +np.einsum('...i,...j,...k->...ijk',a,a,a)/3)
        parts.append(log3.reshape(*a.shape[:-1],-1))
    return np.concatenate(parts,axis=-1)
