"""Three generated controls, independent of competition data."""
import argparse
import json
from pathlib import Path

import numpy as np

from src.evaluation.paired_transfer import folds, oof, paired_squared_gain


def arrival(t, x, threshold):
    """First observed passage bracket after a verified below-threshold sample."""
    for i in range(1, len(t)):
        if x[i-1] < threshold <= x[i]:
            return np.array([t[i-1], t[i]])
    raise ValueError("No bracket in the observed sequence")


def anchors(rng):
    rows = []
    for _ in range(160):
        v, a = rng.uniform(1.8, 2.2), rng.uniform(.9, 1.3)
        t = np.arange(-1, 41)/10
        x = 30 + v*t + a*t*t/2
        noise = rng.normal(0,.04,len(x))
        p = x + noise
        base_t, base = t[1:],p[1:]
        abs_base = arrival(base_t,base,36).mean()-arrival(base_t,base,33).mean()
        rel_base = arrival(base_t,base,base[0]+6).mean()-arrival(base_t,base,base[0]+3).mean()
        speed = (base[15]-base[5])
        root = lambda threshold: (-v+np.sqrt(v*v+2*a*(threshold-30)))/a
        for start in (0,2):
            z, u = p[start:],t[start:]
            rows.append([abs((z[15]-z[5])-speed),
                         abs(arrival(u,z,36).mean()-arrival(u,z,33).mean()-abs_base),
                         abs(arrival(u,z,z[0]+6).mean()-arrival(u,z,z[0]+3).mean()-rel_base),
                         abs(abs_base-(root(36)-root(33)))])
    arr = np.array(rows)
    assert np.max(arr[:,1]) < 1e-12 and np.mean(arr[:,0]) > .03 and np.mean(arr[:,2]) > .01
    return dict(mean_absolute_anchor_shift_fixed_temporal_speed_yps=float(arr[:,0].mean()),
                mean_absolute_anchor_shift_fixed_markers_seconds=float(arr[:,1].mean()),
                mean_absolute_anchor_shift_moving_markers_seconds=float(arr[:,2].mean()),
                median_noisy_midpoint_error_vs_truth_seconds=float(np.median(arr[:,3])))


def transfer(rng):
    result = {}
    for label, gamma, noise, shuffle in (("gamma_zero",0,.35,False),("signal",1,.35,False),
                                         ("noisy_specialty",1,1.75,False),("shuffled_D",1,.35,True)):
        rows = []
        for seed in range(100):
            n = 30
            g, u = rng.normal(size=(2,n))
            b = g+rng.normal(0,.4,n)
            s = g+rng.normal(0,.4,n)
            d = g+u+rng.normal(0,noise,n)
            if shuffle:
                d = rng.permutation(d)
            x = np.column_stack([b,s,d])
            go = g+rng.normal(0,.55,n)
            out = g+gamma*u+rng.normal(0,.55,n)
            partition = folds(np.arange(n),5,seed)
            f = np.array([partition[i] for i in range(n)])
            gains = []
            for y in (go,out,out-go):
                p = oof(x,y,f,{"MS":[0,1],"MSD":[0,1,2]},10)
                gains.append(np.mean(paired_squared_gain(y,p["MS"],p["MSD"])))
            rows.append(gains)
        z = np.array(rows)
        result[label] = dict(mean_gain=dict(zip(("GO","OUT","OUT_minus_GO"),z.mean(0).tolist())),
                             positive_fraction=dict(zip(("GO","OUT","OUT_minus_GO"),(z>0).mean(0).tolist())))
    assert result["signal"]["mean_gain"]["OUT_minus_GO"] > .2
    assert abs(result["shuffled_D"]["mean_gain"]["OUT_minus_GO"]) < .10
    return result


def termination(rng):
    t = rng.uniform(.65,2,20_000)
    result = []
    for end in (1.0,1.65):
        hit = t <= end
        uncertain = (~hit)&(rng.random(len(t))<.2)
        n = int((hit|uncertain).sum())
        result.append(dict(observed_hit_rate=float(hit.mean()), mean_among_hits=float(t[hit].mean()),
                           partial_identification=[float(hit.mean()),n/len(t)],
                           latent_arrival_mean=float(t.mean()),
                           latent_arrive_by_1_5=float(np.mean(t<=1.5))))
    assert result[0]["latent_arrival_mean"] == result[1]["latent_arrival_mean"]
    assert result[0]["mean_among_hits"] < result[1]["mean_among_hits"]
    return result


def run(seed=41293):
    rng = np.random.default_rng(seed)
    return {"anchor":anchors(rng),"task_transfer":transfer(rng),"termination":termination(rng)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.write_text(json.dumps(run(),indent=2)+"\n")
