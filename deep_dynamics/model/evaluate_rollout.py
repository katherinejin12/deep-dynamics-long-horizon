#!/usr/bin/env python3
"""One-step and multi-step rollout evaluation for Deep Dynamics / Deep Pacejka models.

One-step:  every prediction uses the TRUE past states (same as evaluate.py).
Rollout:   starting from every evaluation step, the model predicts K steps ahead,
           feeding its OWN predicted vx, vy, yaw_rate back into the history window.
           Actuator feedback, commands and VREF stay at their recorded values,
           since they do not depend on the model's state predictions.

With --rollout_steps all, a single free-running rollout is done over the whole
file: after the first window the model never sees a true state again.

Usage (from deep_dynamics/model):
    python3 evaluate_rollout.py {cfg} {dataset.npz} {weights.pth} [--rollout_steps K|all]

Plots and metrics are saved next to the weights, in
    {weights dir}/eval_{dataset name}_{K}steps/   (or _freerun/)
"""
import argparse
import os
import pickle

import matplotlib
matplotlib.use("Agg")  # save figures without needing a display
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from tqdm import tqdm

from deep_dynamics.model.models import string_to_dataset, string_to_model

if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

STATE_NAMES = ["vx", "vy", "yaw_rate"]
STATE_UNITS = ["m/s", "m/s", "rad/s"]
# Default rollout length = 15 steps, the ADE/FDE horizon of Chrosniak et al. (RA-L 2024):
# 15 x 0.02 s = 0.30 s for Bayesrace (sim), 15 x 0.04 s = 0.60 s for IAC (real).
# (For reference, the Bayesrace MPC in mpc/run_nmpc_orca_*.py uses 13 steps.)
DEFAULT_STEPS = {"bayesrace": 15, "iac": 15}


@torch.no_grad()
def rollout(model, scaler, X, K, starts, chunk_size=2048):
    """Roll the model out K steps from each start window index.

    X:      (N, H, F) model inputs (already column-selected for this model),
            where consecutive windows are one time step apart.
    starts: window indices to start rollouts from.
    Returns predictions of shape (len(starts), K, 3); prediction [s, k] is for
    the state at the label of window starts[s] + k.
    """
    H = X.shape[1]
    F = X.shape[2]
    preds = np.zeros((len(starts), K, 3))
    for c0 in tqdm(range(0, len(starts), chunk_size), desc="Rollout ({} steps)".format(K), leave=False):
        s = starts[c0:c0 + chunk_size]
        P = preds[c0:c0 + chunk_size]  # view into preds
        for k in range(K):
            W = X[s + k].copy()
            # Window s+k covers times s+k .. s+k+H-1. Times >= s+H were predicted
            # by the model at earlier rollout steps, so overwrite those rows' states.
            r0 = max(0, H - k)
            if r0 < H:
                W[:, r0:, :3] = P[:, k + r0 - H:k]
            W_norm = scaler.transform(W.reshape(-1, F)).reshape(W.shape)
            x = torch.from_numpy(W).float().to(device)
            x_norm = torch.from_numpy(W_norm).float().to(device)
            if model.is_rnn:
                h = model.init_hidden(len(s))
                out, _, _ = model(x, x_norm, h)
            else:
                out, _, _ = model(x, x_norm)
            P[:, k] = out.cpu().numpy()
    return preds


def rmse(err, axis=0):
    return np.sqrt(np.nanmean(err ** 2, axis=axis))


def main():
    parser = argparse.ArgumentParser(description="One-step and rollout evaluation with plots.")
    parser.add_argument("model_cfg", type=str, help="Config file for model")
    parser.add_argument("dataset_file", type=str, help="Converted dataset (.npz) at the model's horizon")
    parser.add_argument("model_state_dict", type=str, help="Model weights file (scaler.pkl must be in the same folder)")
    parser.add_argument("--rollout_steps", type=str, default=None,
                        help="Steps to roll out from each start, or 'all' for one free-running rollout "
                             "over the whole file (default: 13 Bayesrace, 25 IAC)")
    parser.add_argument("--output_dir", type=str, default=None, help="Where to save plots and metrics")
    args = parser.parse_args()

    with open(args.model_cfg, "rb") as f:
        param_dict = yaml.load(f, Loader=yaml.SafeLoader)
    name = param_dict["MODEL"]["NAME"]
    is_iac = "IAC" in name
    Ts = 0.04 if is_iac else 0.02  # matches differential_equation() defaults in models.py

    model = string_to_model[name](param_dict, eval=True)
    model.load_state_dict(torch.load(args.model_state_dict, map_location=device))
    model.to(device)
    model.eval()
    with open(os.path.join(os.path.dirname(args.model_state_dict), "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)

    data = np.load(args.dataset_file)
    features, labels = data["features"], data["labels"]
    if features.shape[1] != model.horizon:
        raise SystemExit("Dataset horizon ({}) does not match model HORIZON ({}). Convert the data at horizon {}."
                         .format(features.shape[1], model.horizon, model.horizon))
    # csv_parser.py leaves the last few windows all zeros; drop them.
    valid = features.any(axis=(1, 2))
    if not valid.all():
        n_valid = int(np.argmin(valid)) if not valid[-1] else len(valid)
        print("Dropping {} all-zero padding windows at the end of the dataset".format(len(valid) - n_valid))
        features, labels = features[:n_valid], labels[:n_valid]
    if not np.allclose(features[1:, -1, :3], labels[:-1], atol=1e-5):
        print("WARNING: windows are not one time step apart; rollout results may be invalid.")

    # Reuse the dataset class so column selection matches training exactly.
    dataset = string_to_dataset[name](features, labels, scaler)
    X = dataset.X_data.cpu().numpy()
    Y = labels
    N, H, _ = X.shape

    if args.rollout_steps is None:
        K = DEFAULT_STEPS["iac" if is_iac else "bayesrace"]
        free_run = False
    elif args.rollout_steps.lower() == "all":
        K = N
        free_run = True
    else:
        K = int(args.rollout_steps)
        free_run = False
    if K < 1 or K > N:
        raise SystemExit("rollout_steps must be between 1 and {}".format(N))

    tag = "freerun" if free_run else "{}steps".format(K)
    dataset_name = os.path.splitext(os.path.basename(args.dataset_file))[0]
    out_dir = args.output_dir or os.path.join(os.path.dirname(args.model_state_dict),
                                              "eval_{}_{}".format(dataset_name, tag))
    os.makedirs(out_dir, exist_ok=True)

    # ---- one-step: true history for every window
    one_pred = rollout(model, scaler, X, 1, np.arange(N))[:, 0]
    one_err = one_pred - Y
    one_t = (np.arange(N) + H) * Ts

    # ---- rollout
    starts = np.array([0]) if free_run else np.arange(N - K + 1)
    roll_pred = rollout(model, scaler, X, K, starts)          # (S, K, 3)
    target_idx = starts[:, None] + np.arange(K)[None, :]       # window index of each prediction
    roll_err = roll_pred - Y[target_idx]                        # (S, K, 3)
    if free_run:
        series_idx, series_pred, series_err = target_idx[0], roll_pred[0], roll_err[0]
        roll_label = "free-run rollout"
    else:
        # error of the K-th (last) prediction of each rollout, placed at the time it predicts
        series_idx, series_pred, series_err = target_idx[:, -1], roll_pred[:, -1], roll_err[:, -1]
        roll_label = "{}-step rollout ({:.2f} s ahead)".format(K, K * Ts)
    series_t = (series_idx + H) * Ts
    n_bad = int((~np.isfinite(roll_pred)).sum())
    if n_bad:
        print("WARNING: {} non-finite values in rollout predictions (model diverged)".format(n_bad))

    # ---- metrics
    lines = []
    lines.append("Model:   {} ({})".format(name, args.model_state_dict))
    lines.append("Dataset: {}  ({} windows, horizon {}, Ts {} s)".format(args.dataset_file, N, H, Ts))
    lines.append("")
    lines.append("{:<28}{:>14}{:>14}{:>14}".format("", *STATE_NAMES))
    lines.append("{:<28}{:>14.6f}{:>14.6f}{:>14.6f}".format("One-step RMSE", *rmse(one_err)))
    lines.append("{:<28}{:>14.6f}{:>14.6f}{:>14.6f}".format("One-step max |error|", *np.nanmax(np.abs(one_err), axis=0)))
    lines.append("{:<28}{:>14.6f}{:>14.6f}{:>14.6f}".format(
        ("Free-run" if free_run else "{}-step".format(K)) + " RMSE", *rmse(series_err)))
    lines.append("{:<28}{:>14.6f}{:>14.6f}{:>14.6f}".format(
        ("Free-run" if free_run else "{}-step".format(K)) + " max |error|", *np.nanmax(np.abs(series_err), axis=0)))
    if not free_run:
        lines.append("")
        lines.append("RMSE by steps ahead (over all {} rollouts):".format(len(starts)))
        lines.append("{:>6}{:>10}{:>14}{:>14}{:>14}".format("step", "time(s)", *STATE_NAMES))
        per_step = rmse(roll_err, axis=0)  # (K, 3)
        for k in range(K):
            lines.append("{:>6}{:>10.2f}{:>14.6f}{:>14.6f}{:>14.6f}".format(k + 1, (k + 1) * Ts, *per_step[k]))
    report = "\n".join(lines)
    print(report)
    with open(os.path.join(out_dir, "metrics.txt"), "w") as f:
        f.write(report + "\n")
    np.savez(os.path.join(out_dir, "results.npz"),
             one_step_time=one_t, one_step_pred=one_pred, one_step_err=one_err, truth=Y,
             rollout_starts=starts, rollout_pred=roll_pred, rollout_err=roll_err, Ts=Ts, horizon=H,
             rollout_init_state=X[starts, -1, :3])  # true [vx, vy, yaw_rate] at each rollout start (for ADE/FDE)

    # ---- plots
    title = "{} on {}".format(name, dataset_name)

    fig, ax = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    for i in range(3):
        ax[i].plot(one_t, Y[:, i], "k", lw=1.2, label="ground truth")
        ax[i].plot(one_t, one_pred[:, i], "--", color="tab:blue", lw=1, label="one-step")
        ax[i].plot(series_t, series_pred[:, i], "--", color="tab:red", lw=1, label=roll_label)
        ax[i].set_ylabel("{} ({})".format(STATE_NAMES[i], STATE_UNITS[i]))
        ax[i].grid(alpha=0.3)
    ax[0].legend(loc="upper right")
    ax[0].set_title("Predictions: " + title)
    ax[-1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "predictions.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    for i in range(3):
        ax[i].plot(one_t, np.abs(one_err[:, i]), color="tab:blue", lw=1,
                   label="one-step (RMSE {:.4g})".format(rmse(one_err)[i]))
        ax[i].plot(series_t, np.abs(series_err[:, i]), color="tab:red", lw=1, alpha=0.8,
                   label="{} (RMSE {:.4g})".format(roll_label, rmse(series_err)[i]))
        ax[i].set_ylabel("|{} error| ({})".format(STATE_NAMES[i], STATE_UNITS[i]))
        ax[i].grid(alpha=0.3)
        ax[i].legend(loc="upper right")
    ax[0].set_title("Absolute error at every evaluation step: " + title)
    ax[-1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "errors.png"), dpi=150)
    plt.close(fig)

    if not free_run:
        per_step = rmse(roll_err, axis=0)
        steps_t = np.arange(1, K + 1) * Ts
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
        for i in range(3):
            ax[i].plot(steps_t, per_step[:, i], "o-", color="tab:red", ms=3)
            ax[i].set_title(STATE_NAMES[i])
            ax[i].set_xlabel("prediction time ahead (s)")
            ax[i].set_ylabel("RMSE ({})".format(STATE_UNITS[i]))
            ax[i].grid(alpha=0.3)
        fig.suptitle("Rollout RMSE vs. steps ahead: " + title)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "rmse_vs_steps.png"), dpi=150)
        plt.close(fig)

    print("\nSaved plots and metrics to {}".format(out_dir))


if __name__ == "__main__":
    main()
