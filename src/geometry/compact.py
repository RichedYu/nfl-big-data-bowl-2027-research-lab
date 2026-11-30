"""Degree-three free Lie coordinates for paths with three channels."""
from hashlib import sha256

import numpy as np

from src.geometry import signature


def bracket(left, right):
    """Tensor commutator in lexicographic word order."""
    return np.outer(left, right).ravel() - np.outer(right, left).ravel()


a, b, c = np.eye(3)
ab, ac, bc = bracket(a, b), bracket(a, c), bracket(b, c)
BASIS = np.column_stack([
    bracket(a, ab), bracket(a, ac), bracket(ab, b), bracket(a, bc),
    bracket(ac, b), bracket(ac, c), bracket(b, bc), bracket(bc, c),
])
BASIS_SHA256 = sha256(BASIS.astype("<i1").tobytes()).hexdigest()
BASIS.setflags(write=False)
_PROJECTION = np.linalg.solve(BASIS.T @ BASIS, BASIS.T)
ROW, COL = np.triu_indices(3, 1)


def compact(tensor_log):
    """Project the historical 33 columns onto fourteen independent coordinates."""
    z = np.asarray(tensor_log)
    return np.concatenate((z[..., :6], z[..., 6:] @ _PROJECTION.T), axis=-1)


def expand(coordinates):
    z = np.asarray(coordinates)
    return np.concatenate((z[..., :6], z[..., 6:] @ BASIS.T), axis=-1)


def to_signature(coordinates):
    z = expand(coordinates)
    a = z[..., :3]
    b = np.zeros(a.shape[:-1] + (3, 3))
    b[..., ROW, COL] = z[..., 3:6]
    b[..., COL, ROW] = -z[..., 3:6]
    c = z[..., 6:].reshape(a.shape[:-1] + (3, 3, 3))
    aa = np.einsum("...i,...j->...ij", a, a)
    return (
        a, b + aa / 2,
        c + (np.einsum("...i,...jk->...ijk", a, b)
             + np.einsum("...ij,...k->...ijk", b, a)) / 2
        + np.einsum("...ij,...k->...ijk", aa, a) / 6,
    )


def encode(path):
    return compact(signature.log_features(signature.encode(path, 3)))


def compose(left, right):
    """Compose increment signatures for segments sharing exactly one endpoint."""
    return compact(signature.log_features(signature.compose(to_signature(left), to_signature(right))))


def matched_rotator(scale, active):
    """Orthonormal coordinates for the Lie span after full-feature scaling."""
    lift = np.zeros((33, 14))
    lift[:6, :6] = np.eye(6)
    lift[6:, 6:] = BASIS
    lift = lift[active] / scale[active, None]
    # Column norms can vary sharply when a fold leaves out an entire route.
    # A nonzero column rescaling preserves the span and makes rank detection stable.
    magnitude = np.linalg.norm(lift,axis=0)
    lift = lift[:,magnitude>0] / magnitude[magnitude>0]
    # The singular-vector orientation is immaterial for isotropic Ridge.
    u, s, _ = np.linalg.svd(lift, full_matrices=False)
    return u[:, s > s[0] * 1e-12]
