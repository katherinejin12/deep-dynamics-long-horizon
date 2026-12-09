#!/usr/bin/env python3
"""Compact figures for the slides (same data, protocol and style as the report figures):
  slide_baseline.png             standard training: rollout RMSE vx, vy, yaw rate + % inside the physical range
  slide_{noise,pushforward,comparison,rolltrain}.png  top row: rollout RMSE (vx, vy, yaw rate) + % inside the range (y range = standard);
                                 bottom row: power spectra (vx, vy, yaw rate) + legend
Protocol: Putnam-trained, LVMS run B, 90 starts x 1000 steps from t = 5 s, RMSE over all starts, median over seeds 0, 1, 2;
spectra: Welch (10.24 s segments) over all 1000 steps of every rollout, mean over starts, median over seeds.

Usage (from deep_dynamics/model):  python3 slide_figures.py      Output: ../report/figures/slides/
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch

import putnam_rollout_cache as C
from physical_range import inside, physical_range

OUT = "../report/figures/slides/"
os.makedirs(OUT, exist_ok=True)
SEEDS, NSEG, H = [0, 1, 2], 256, C.H
FS = 1 / C.Ts
STATES = [r"$v_x$ (m/s)", r"$v_y$ (m/s)", r"yaw rate $r$ (rad/s)"]
STD = "dd_putnam_reset_s{}"
GROUPS = {"pushforward": [("dd_putnam_pfauthor_u{}_pfsel_s{{}}".format(u), "pushforward K = {}".format(u + 1), c)
                          for u, c in zip((1, 3, 31, 63), plt.cm.Reds(np.linspace(0.35, 0.95, 4)))],
          "noise": [("dd_putnam_rwnoise_d{}_s{{}}".format(f), "noise {}x".format(f), c)
                    for f, c in zip((1, 3, 10), plt.cm.Greens(np.linspace(0.45, 0.95, 3)))],
          "comparison": [("dd_putnam_rwnoise_d3_s{}", "noise 3x", plt.cm.Greens(0.6)),
                         ("dd_putnam_rwnoise_d10_s{}", "noise 10x", plt.cm.Greens(0.95)),
                         ("dd_putnam_pfauthor_u31_pfsel_s{}", "pushforward K = 32", plt.cm.Reds(0.6)),
                         ("dd_putnam_pfauthor_u63_pfsel_s{}", "pushforward K = 64", plt.cm.Reds(0.95))],
          "rolltrain": [("dd_putnam_rollpf_u{}_s{{}}".format(u), "rollout training K = {}".format(u + 1), c)
                        for u, c in zip((1, 3, 31, 63), plt.cm.Purples(np.linspace(0.35, 0.95, 4)))]}
D = C.data()
T = D["target"]
LO, HI = physical_range("real")
n = np.arange(1, H + 1)
BLUE = "tab:blue"
light = tuple(0.45 * np.array(mcolors.to_rgb(BLUE)) + 0.55)
plt.rcParams.update({"font.size": 11})


def seed_median(c):
    a = np.stack(c)
    m = np.median(np.where(np.isfinite(a), a, np.inf), 0)
    return np.where(np.isfinite(m), m, np.nan)


def rmse(p):
    with np.errstate(all="ignore"):
        return np.sqrt(np.mean((p - T) ** 2, 0))


def psd_all(v):
    P = []
    for i in range(len(v)):
        if not np.isfinite(v[i]).all():
            P.append(np.full((NSEG // 2 + 1, 3), np.inf))
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            f, p = welch(v[i], fs=FS, nperseg=NSEG, axis=0)
        P.append(np.where(np.isfinite(p), p, np.inf))
    return np.mean(P, 0)


def evaluate(pattern):
    preds = [C.get(pattern.format(s))["pred"] for s in SEEDS]
    return dict(err=seed_median([rmse(p) for p in preds]), psd=seed_median([psd_all(p) for p in preds]),
                inr=np.median([100 * inside(p, LO, HI).mean(0) for p in preds], 0))


f, Ptrue = welch(T, fs=FS, nperseg=NSEG, axis=1)
Ptrue = Ptrue.mean(0)
one_p = [C.get(STD.format(s))["one"][D["idx"]] for s in SEEDS]
one = dict(err=seed_median([rmse(p) for p in one_p]), psd=seed_median([psd_all(p) for p in one_p]))
std = evaluate(STD)
hold = rmse(D["hold"])
res = {tag: [(evaluate(p), lab, c) for p, lab, c in runs] for tag, runs in GROUPS.items()}

ylim = []
for j in range(3):
    f_, a_ = plt.subplots()
    for v in (one["err"], std["err"], hold):
        a_.plot(n, v[:, j], ".")
    a_.set_xscale("log")
    a_.set_yscale("log")
    ylim.append(a_.get_ylim())
    plt.close(f_)
allp = [Ptrue, one["psd"], std["psd"]] + [r["psd"] for g in res.values() for r, _, _ in g]
plim = []
for j in range(3):
    v = np.concatenate([a[1:, j] for a in allp])
    v = v[np.isfinite(v) & (v > 0)]
    plim.append((v.min() / 2, v.max() * 2))


def rollout_row(ax, series, legend_ax=None):
    for j in range(3):
        a = ax[j]
        a.plot(n, one["err"][:, j], ".", color=light, ms=2.4, label="one-step prediction")
        for r, lab, c in series:
            v = r["err"][:, j]
            out = ~np.isfinite(v) | (v > ylim[j][1])
            k = int(np.argmax(out)) if out.any() else len(v)
            a.plot(n[:k], v[:k], ".", color=c, ms=2.0, label=lab)
            if out.any() and np.isfinite(v[k]):
                a.plot(n[k], ylim[j][1], "^", color=c, ms=7, clip_on=False)
        a.plot(n, hold[:, j], ".", color="0.45", ms=2.0, label="hold start state")
        a.set_yscale("log")
        a.set_ylim(*ylim[j])
        a.set_title("rollout RMSE: " + STATES[j], fontsize=11)
    a3 = ax[3]
    for r, lab, c in series:
        a3.plot(n, r["inr"], ".", color=c, ms=2.0)
    a3.set_ylim(-3, 103)
    a3.set_title("% of rollouts inside physical range", fontsize=11)
    for a in ax:
        a.set_xscale("log")
        a.set_xlim(0.8, H)
        a.set_box_aspect(1)
        a.set_xlabel(r"rollout step $n$ ($\Delta t$ = 0.04 s)", fontsize=10)
        a.grid(alpha=0.3, which="both")


# baseline: one row
fig, ax = plt.subplots(1, 4, figsize=(16, 4.6))
rollout_row(ax, [(std, "rollout", BLUE)])
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, markerscale=5, frameon=False, fontsize=11)
fig.subplots_adjust(left=0.04, right=0.99, top=0.92, bottom=0.2, wspace=0.3)
plt.savefig(OUT + "slide_baseline.png", dpi=200)
plt.close()

for tag in ("noise", "pushforward", "comparison", "rolltrain"):
    series = [(std, "rollout: standard training", BLUE)] + [(r, "rollout: " + lab, c) for r, lab, c in res[tag]]
    fig, ax = plt.subplots(2, 4, figsize=(16, 8.4))
    rollout_row(ax[0], series)
    for j in range(3):
        a = ax[1, j]
        a.plot(f[1:], Ptrue[1:, j], ".", color="k", ms=2.6, label="truth")
        a.plot(f[1:], one["psd"][1:, j], ".", color=light, ms=2.4)
        for r, lab, c in series:
            ok = np.isfinite(r["psd"][1:, j]).all()
            if ok:
                a.plot(f[1:], r["psd"][1:, j], ".", color=c, ms=2.0)
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_ylim(*plim[j])
        a.set_box_aspect(1)
        a.set_title("power spectrum: " + STATES[j], fontsize=11)
        a.set_xlabel("frequency (Hz)", fontsize=10)
        a.grid(alpha=0.3, which="both")
    ax[1, 3].axis("off")
    h, l = ax[0, 0].get_legend_handles_labels()
    ht, lt = ax[1, 0].get_legend_handles_labels()
    labels = [lab if np.isfinite(r["psd"]).all() or lab.startswith("rollout: standard") else lab + " (explodes)"
              for (r, lab, _) in [(one, "one-step prediction", None)] + series] + ["hold start state"]
    ax[1, 3].legend(ht + h, lt + labels, loc="center", markerscale=5, frameon=False, fontsize=10)
    fig.subplots_adjust(left=0.04, right=0.99, top=0.95, bottom=0.07, wspace=0.3, hspace=0.38)
    plt.savefig(OUT + "slide_{}.png".format(tag), dpi=200)
    plt.close()
print("saved", sorted(os.listdir(OUT)))
