#!/usr/bin/env python3
"""Report figures: power spectra of the rollouts for pushforward and noise injection, same rollouts, protocol and style
as report_putnam_variants_figure.py (Putnam-trained, LVMS run B, 90 starts x 1000 steps from t = 5 s, seeds 0, 1, 2).

Spectrum (as putnam_physics_metrics.py): Welch power spectral density of each state over the full 1000 steps of every
rollout (Hann window, 256-step segments = 10.24 s, 50% overlap, constant detrend; fs = 25 Hz, 0.098 Hz bins up to the
Nyquist frequency 12.5 Hz), averaged over ALL 90 starts (no filter; a start with a non-finite value makes the seed's
spectrum infinite), then the median over seeds (a non-finite seed counts as the worst; a model whose median is infinite
is not drawn and marked in the legend). Truth and one-step prediction (standard training) over the same stretches.
Holding the start state has no power (constant), so it is not shown. Same y range in both figures.

Usage (from deep_dynamics/model):  python3 report_putnam_spectra_figure.py
Output: ../report/figures/putnam_spectra_{pushforward,noise,rolltrain,comparison}.{pdf,png}
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch

import putnam_rollout_cache as C

OUT = "../report/figures/putnam_spectra_{}"
SEEDS, NSEG = [0, 1, 2], 256
FS = 1 / C.Ts
STATES = [r"$v_x$ (m/s)", r"$v_y$ (m/s)", r"yaw rate $r$ (rad/s)"]
UNITS = [r"(m/s)$^2$/Hz", r"(m/s)$^2$/Hz", r"(rad/s)$^2$/Hz"]
STD = "dd_putnam_reset_s{}"
GROUPS = [("pushforward", [("dd_putnam_pfauthor_u{}_pfsel_s{{}}".format(u), "pushforward K = {}".format(u + 1), c)
                           for u, c in zip((1, 3, 31, 63), plt.cm.Reds(np.linspace(0.35, 0.95, 4)))]),
          ("noise", [("dd_putnam_rwnoise_d{}_s{{}}".format(f), "noise {}x".format(f), c)
                     for f, c in zip((1, 3, 10), plt.cm.Greens(np.linspace(0.45, 0.95, 3)))]),
          ("rolltrain", [("dd_putnam_rollpf_u{}_s{{}}".format(u), "rollout training K = {}".format(u + 1), c)
                         for u, c in zip((1, 3, 31, 63), plt.cm.Purples(np.linspace(0.35, 0.95, 4)))]),
          ("comparison", [("dd_putnam_rwnoise_d3_s{}", "noise injection 3x", plt.cm.Greens(0.8)),
                          ("dd_putnam_pfauthor_u31_pfsel_s{}", "pushforward K = 32", plt.cm.Reds(0.8)),
                          ("dd_putnam_rollpf_u31_s{}", "rollout training K = 32", plt.cm.Purples(0.8))])]
D = C.data()
T = D["target"]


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


def seed_median(c):
    a = np.stack(c)
    m = np.median(np.where(np.isfinite(a), a, np.inf), 0)
    return np.where(np.isfinite(m), m, np.nan)


def spectrum(pattern):
    return seed_median([psd_all(C.get(pattern.format(s))["pred"]) for s in SEEDS])


f, Ptrue = welch(T, fs=FS, nperseg=NSEG, axis=1)
Ptrue = Ptrue.mean(0)
one = seed_median([psd_all(C.get(STD.format(s))["one"][D["idx"]]) for s in SEEDS])
std = spectrum(STD)
res = {tag: [(spectrum(p), lab, c) for p, lab, c in runs] for tag, runs in GROUPS}

allv = [Ptrue, one, std] + [r for g in res.values() for r, _, _ in g]
ylim = []
for j in range(3):
    v = np.concatenate([a[1:, j] for a in allv])
    v = v[np.isfinite(v) & (v > 0)]
    ylim.append((v.min() / 2, v.max() * 2))

BLUE = "tab:blue"
light = tuple(0.45 * np.array(mcolors.to_rgb(BLUE)) + 0.55)
plt.rcParams.update({"font.size": 10})
for tag, _ in GROUPS:
    series = [(one, "one-step prediction", light, 2.4), (std, "rollout: standard training", BLUE, 2.0)] + \
             [(r, "rollout: " + lab, c, 2.0) for r, lab, c in res[tag]]
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.8))
    for j in range(3):
        a = ax[j]
        a.plot(f[1:], Ptrue[1:, j], ".", color="k", ms=2.6, label="truth")
        for v, lab, c, ms in series:
            ok = np.isfinite(v[1:, j]).all()
            a.plot(f[1:], v[1:, j] if ok else np.full(len(f) - 1, np.nan), ".", color=c, ms=ms,
                   label=lab if ok else lab + " (not drawn: rollouts explode)")
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_ylim(*ylim[j])
        a.set_box_aspect(1)
        a.set_title(STATES[j])
        a.set_xlabel("frequency (Hz)")
        a.set_ylabel("power spectral density " + UNITS[j])
        a.grid(alpha=0.3, which="both")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, markerscale=5, frameon=False)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.93, bottom=0.25, wspace=0.35)
    plt.savefig(OUT.format(tag) + ".pdf")
    plt.savefig(OUT.format(tag) + ".png", dpi=150)
    plt.close()
    print("saved", OUT.format(tag) + ".pdf/.png")

# band ratios (model power / true power) for the text
BANDS = [(0, 0.5), (0.5, 2), (2, 12.5)]
for v, lab in [(one, "one-step"), (std, "standard rollout")] + [(r, lab) for g in res.values() for r, lab, _ in g]:
    br = [[v[(f >= a) & (f < b), j].sum() / Ptrue[(f >= a) & (f < b), j].sum() for a, b in BANDS] for j in range(3)]
    print("{:<22}".format(lab) + "  ".join("/".join("%.2g" % x for x in br[j]) for j in range(3)))
