"""Physical range used by the multi-start rollout analyses (one rule for every setting):
for each state, |x| <= 2 x the largest absolute value in ALL of the setting's data (training and test files together);
a negative value is allowed only for a state that is negative somewhere in that data (vx: the real car never reverses,
the sim car does). Plus: finite.
  real (Putnam train + LVMS B):   0 <= vx <= 65 m/s,  |vy| <= 2.6 m/s,  |yaw rate| <= 1.2 rad/s
  sim  (both sim tracks):         |vx| <= 7.2 m/s,    |vy| <= 4.2 m/s,  |yaw rate| <= 39 rad/s
"""
import numpy as np

FILES = {"real": ["Putnam_train_15", "LVMS_23_01_04_B_15"],
         "sim": ["DYN-PP-ETHZ_5", "DYN-PP-ETHZMobil_5"]}


def physical_range(setting, data_dir="../data"):
    """returns (lo, hi), each of shape (3,) for vx, vy, yaw rate"""
    ys = []
    for f in FILES[setting]:
        d = np.load("{}/{}.npz".format(data_dir, f))
        k = d["features"].any(axis=(1, 2))
        ys.append(d["labels"][k][:, :3])
    y = np.concatenate(ys)
    hi = 2 * np.abs(y).max(0)
    lo = np.where(y.min(0) < 0, -hi, 0.0)
    return lo, hi


def inside(p, lo, hi):
    """p (S, N, 3) rollouts -> (S, N) bool: still inside the range at step n (once outside, stays outside)"""
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(p).all(-1) & (p >= lo).all(-1) & (p <= hi).all(-1)
    return np.cumprod(ok, axis=1).astype(bool)


def describe(lo, hi):
    names, units = ["vx", "vy", "yaw rate"], ["m/s", "m/s", "rad/s"]
    out = []
    for nm, u, a, b in zip(names, units, lo, hi):
        out.append("{:.2g} <= {} <= {:.2g} {}".format(a, nm, b, u) if a == 0 else "|{}| <= {:.2g} {}".format(nm, b, u))
    return ", ".join(out)
