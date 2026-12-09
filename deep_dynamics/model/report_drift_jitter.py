#!/usr/bin/env python3
"""Report figure: what the low- and high-frequency power of the rollouts look like in time (drift vs jitter).

Same rollouts as the other report figures (Putnam-trained, LVMS run B, 1000 steps = 40 s). One start point (START) of
seed SEED, chosen so that the rollouts of all four models stay inside the physical range for the full 40 s.
Left column: the full 40 s rollout of v_x, v_y and yaw rate against the truth (the slow departure = drift, i.e. the
low-frequency power). Right column: the high-pass part (> 2 Hz, 4th-order zero-phase Butterworth) of the same signals
over a 4 s window (the fast oscillation = jitter, i.e. the high-frequency power).

Printed: (1) share of the rollout error's mean square below 0.5 Hz (low-pass of the error / error), and (2) RMS of the
high-pass (> 2 Hz) part of the rollout divided by that of the truth; both over all 90 starts that stay inside the
physical range (a diverged rollout has no meaningful spectrum), median over seeds 0, 1, 2.

Usage (from deep_dynamics/model):  python3 report_drift_jitter.py
Output: ../report/figures/putnam_drift_jitter.{pdf,png}
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, sosfiltfilt

import putnam_rollout_cache as C
from physical_range import inside, physical_range

OUT = "../report/figures/putnam_drift_jitter"
SEED, START, ZOOM = 1, 8, (20.0, 24.0)
FS = 1 / C.Ts
RUNS = [("standard training", "dd_putnam_reset_s{}", "tab:blue"),
        ("noise injection 3x", "dd_putnam_rwnoise_d3_s{}", plt.cm.Greens(0.8)),
        ("pushforward K = 32", "dd_putnam_pfauthor_u31_pfsel_s{}", plt.cm.Reds(0.8)),
        ("rollout training K = 32", "dd_putnam_rollpf_u31_s{}", plt.cm.Purples(0.8))]
STATES = [r"$v_x$ (m/s)", r"$v_y$ (m/s)", r"yaw rate $r$ (rad/s)"]
D = C.data()
T = D["target"]
LO, HI = physical_range("real")
low = butter(4, 0.5, "low", fs=FS, output="sos")
high = butter(4, 2.0, "high", fs=FS, output="sos")

# ---- numbers for the text ----
print("share of error mean square below 0.5 Hz | high-pass (>2 Hz) RMS rollout / truth   (vx, vy, yaw rate)")
for lab, pat, _ in RUNS:
    share, ratio = [], []
    for s in (0, 1, 2):
        p = C.get(pat.format(s))["pred"]
        ok = inside(p, LO, HI)[:, -1]
        if not ok.any():
            continue
        e = p[ok] - T[ok]
        share.append((sosfiltfilt(low, e, axis=1) ** 2).mean((0, 1)) / (e ** 2).mean((0, 1)))
        ratio.append(np.sqrt((sosfiltfilt(high, p[ok], axis=1) ** 2).mean((0, 1)) /
                             (sosfiltfilt(high, T[ok], axis=1) ** 2).mean((0, 1))))
    print("{:<26}{}   {}".format(lab, np.round(np.median(share, 0), 3), np.round(np.median(ratio, 0), 2)))

# ---- figure ----
t = np.arange(1, C.H + 1) * C.Ts
z = (t >= ZOOM[0]) & (t <= ZOOM[1])
plt.rcParams.update({"font.size": 10})
fig, ax = plt.subplots(3, 2, figsize=(12, 9.5))
for j in range(3):
    a, b = ax[j, 0], ax[j, 1]
    truth = T[START, :, j]
    a.plot(t, truth, "-", color="k", lw=1.6, label="truth")
    b.plot(t[z], sosfiltfilt(high, truth)[z], "-", color="k", lw=1.6)
    for lab, pat, c in RUNS:
        p = C.get(pat.format(SEED))["pred"][START, :, j]
        a.plot(t, p, "-", color=c, lw=1.1, label="rollout: " + lab)
        b.plot(t[z], sosfiltfilt(high, p)[z], "-", color=c, lw=1.1)
    a.set_ylabel(STATES[j])
    b.set_ylabel(STATES[j] + ", > 2 Hz part")
    for x in (a, b):
        x.grid(alpha=0.3)
        x.set_xlabel("time since rollout start (s)")
    a.axvspan(*ZOOM, color="0.92", zorder=0)
ax[0, 0].set_title("full rollout (40 s): slow departure = drift (low-frequency power)")
ax[0, 1].set_title("high-pass part, {:g}-{:g} s: fast oscillation = jitter".format(*ZOOM))
h, l = ax[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, frameon=False)
fig.subplots_adjust(left=0.08, right=0.98, top=0.95, bottom=0.1, hspace=0.35, wspace=0.3)
plt.savefig(OUT + ".pdf")
plt.savefig(OUT + ".png", dpi=150)
print("saved", OUT + ".pdf/.png")
