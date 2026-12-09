#!/usr/bin/env python3
"""Report figures for the training variants, same style and protocol as report_putnam_figure.py:
trained on Putnam Park, tested on LVMS run B; 90 starts every 100 steps from t = 5 s, 1000-step rollouts; RMSE over ALL
starts at rollout step n (no filter), median over seeds 0, 1, 2 (a non-finite seed counts as the worst); right panel:
% of starts still inside the physical range (median over seeds).
One figure for pushforward (K = 2, 4, 32, 64) and one for random-walk noise injection (1x, 3x, 10x the per-step change),
each with standard training (one-step prediction and rollout) and hold start state. Same y range as the standard-training figure (putnam_rollout_standard_v2).
A curve stops at the first step where it goes above the top of the axis (one ^ marks that step on the edge)
or becomes infinite; later steps are not drawn.

Usage (from deep_dynamics/model):  python3 report_putnam_variants_figure.py
Output: ../report/figures/putnam_rollout_pushforward.{pdf,png}, ../report/figures/putnam_rollout_noise.{pdf,png}
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

import putnam_rollout_cache as C
from physical_range import inside, physical_range

OUT = "../report/figures/putnam_rollout_{}_stdrange"
SEEDS = [0, 1, 2]
STATES = [r"$v_x$ (m/s)", r"$v_y$ (m/s)", r"yaw rate $r$ (rad/s)"]
Y_CAP = [1e3, 1e3, 1e2]
STD = "dd_putnam_reset_s{}"
GROUPS = [("pushforward", [("dd_putnam_pfauthor_u{}_pfsel_s{{}}".format(u), "pushforward K = {}".format(u + 1), c)
                           for u, c in zip((1, 3, 31, 63), plt.cm.Reds(np.linspace(0.35, 0.95, 4)))]),
          ("noise", [("dd_putnam_rwnoise_d{}_s{{}}".format(f), "noise {}x".format(f), c)
                     for f, c in zip((1, 3, 10), plt.cm.Greens(np.linspace(0.45, 0.95, 3)))]),
          ("rolltrain", [("dd_putnam_rollpf_u{}_s{{}}".format(u), "rollout training K = {}".format(u + 1), c)
                         for u, c in zip((1, 3, 31, 63), plt.cm.Purples(np.linspace(0.35, 0.95, 4)))])]
D = C.data()
T, H = D["target"], C.H
LO, HI = physical_range("real")
n = np.arange(1, H + 1)


def rmse(p):
    with np.errstate(all="ignore"):
        return np.sqrt(np.mean((p - T) ** 2, 0))


def seed_median(c):
    a = np.stack(c)
    m = np.median(np.where(np.isfinite(a), a, np.inf), 0)
    return np.where(np.isfinite(m), m, np.nan)


def evaluate(pattern):
    preds = [C.get(pattern.format(s))["pred"] for s in SEEDS]
    return dict(err=seed_median([rmse(p) for p in preds]),
                inr=np.median([100 * inside(p, LO, HI).mean(0) for p in preds], 0))


std = evaluate(STD)
one = seed_median([rmse(C.get(STD.format(s))["one"][D["idx"]]) for s in SEEDS])
hold = rmse(D["hold"])
res = {tag: [(evaluate(p), lab, c) for p, lab, c in runs] for tag, runs in GROUPS}

# same y range as the standard-training report figure (report_putnam_figure.py): draw its three curves on a scratch
# axis with the same settings and take matplotlib's limits; variant values outside are drawn as ^ (above) on the edge
ylim = []
for j in range(3):
    f_, a_ = plt.subplots()
    for v in (one, std["err"], hold):
        a_.plot(n, v[:, j], ".")
    a_.set_xscale("log")
    a_.set_yscale("log")
    ylim.append(a_.get_ylim())
    plt.close(f_)

BLUE = "tab:blue"
light = tuple(0.45 * np.array(mcolors.to_rgb(BLUE)) + 0.55)
plt.rcParams.update({"font.size": 10})
for tag, _ in GROUPS:
    series = [(std, "rollout: standard training", BLUE)] + [(r, "rollout: " + lab, c) for r, lab, c in res[tag]]
    fig, ax = plt.subplots(1, 4, figsize=(20, 5.8))
    for j in range(3):
        a = ax[j]
        a.plot(n, one[:, j], ".", color=light, ms=2.4, label="one-step prediction")
        for r, lab, c in series:
            v = r["err"][:, j]
            out = ~np.isfinite(v) | (v > ylim[j][1])        # above the axis or infinite
            k = int(np.argmax(out)) if out.any() else len(v)
            a.plot(n[:k], v[:k], ".", color=c, ms=2.0, label=lab)  # curve stops at the first step above the axis
            if out.any() and np.isfinite(v[k]):
                a.plot(n[k], ylim[j][1], "^", color=c, ms=7, clip_on=False)   # one arrow where it leaves
        a.plot(n, hold[:, j], ".", color="0.45", ms=2.0, label="hold start state")
        a.set_yscale("log")
        a.set_ylim(*ylim[j])
        a.set_title(STATES[j])
        a.set_ylabel("RMSE at rollout step $n$")
    a3 = ax[3]
    for r, lab, c in series:
        a3.plot(n, r["inr"], ".", color=c, ms=2.0)
    a3.set_ylim(-3, 103)
    a3.set_title("rollouts inside the physical range")
    a3.set_ylabel("% of starts")
    for a in ax:
        a.set_xscale("log")
        a.set_xlim(0.8, H)
        a.set_box_aspect(1)
        a.set_xlabel(r"rollout step $n$  ($\Delta t$ = 0.04 s)")
        a.grid(alpha=0.3, which="both")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, markerscale=5, frameon=False)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.93, bottom=0.24, wspace=0.38)
    plt.savefig(OUT.format(tag) + ".pdf")
    plt.savefig(OUT.format(tag) + ".png", dpi=150)
    plt.close()
    print("saved", OUT.format(tag) + ".pdf/.png")
