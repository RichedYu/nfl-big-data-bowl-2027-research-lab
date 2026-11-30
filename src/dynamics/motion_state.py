"""Causal two-dimensional motion frames and continuous multiscale states."""
import numpy as np

NATIVE_TICK = .1
DIRECTION_MIN_YARDS = .2


def boundary(prefix, time):
    """Use the last three native timestamps and a fixed-frame fallback."""
    p = np.asarray(prefix)
    t = np.asarray(time)
    if p.shape[-2] != t.shape[-1] or p.shape[-2] < 3:
        raise ValueError("Need at least three positions at the boundary")
    if not np.allclose(np.diff(t[..., -3:], axis=-1), NATIVE_TICK, atol=.0005, rtol=0):
        raise ValueError("Boundary timestamps must be contiguous native ticks")
    delta = p[..., -1, :] - p[..., -3, :]
    length = np.linalg.norm(delta, axis=-1)
    reliable = length >= DIRECTION_MIN_YARDS
    longitudinal = np.where(reliable[..., None], delta / np.maximum(length[..., None], 1e-15), [1, 0])
    lateral = np.stack([-longitudinal[..., 1], longitudinal[..., 0]], axis=-1)
    return delta / .2, np.stack([longitudinal, lateral], axis=-1), reliable


def continuous(prefix, time):
    """Return a common short-history state and optional longer-scale diagnostics."""
    p = np.asarray(prefix)
    t = np.asarray(time)
    if len(p) < 7:
        raise ValueError("Continuous state requires seven position slots")
    v, frame, reliable = boundary(p, t)

    def changes(k):
        span = slice(-1-2*k,None)
        if (not np.isfinite(p[span]).all()
                or not np.allclose(np.diff(t[span]), NATIVE_TICK, atol=.0005, rtol=0)):
            return 0., 0., False
        before = p[-1-k] - p[-1-2*k]
        after = p[-1] - p[-1-k]
        a, b = np.linalg.norm(before), np.linalg.norm(after)
        supported = min(a, b) >= DIRECTION_MIN_YARDS
        cross = before[0]*after[1] - before[1]*after[0]
        angle = np.arctan2(cross, before @ after) if supported else 0.
        return angle, (b-a)/(k*NATIVE_TICK), supported

    turn, speed_delta, support = changes(3)
    state = np.asarray([np.linalg.norm(v), turn, speed_delta, float(support), float(reliable)])
    long = changes(6) if len(p) >= 13 else (0., 0., False)
    return state, long, v, frame
