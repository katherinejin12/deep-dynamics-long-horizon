"""Shared helpers for the LVMS-B free-run scripts (compare_lvmsA_K.py, plot_free_run_states_lvmsB.py): model
loading, safe scaler, divergence mask, and the LVMS run B windows from t = T_SKIP (free-run start; 5 s since the change from 10 s). Import only;
running it does nothing."""
import glob
import os
import pickle
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from deep_dynamics.model.models import string_to_dataset, string_to_model
from evaluate_rollout import rollout

torch.set_num_threads(1)
# same settings and free-run start as compare_lvmsA_putnam.py
# T_SKIP: start of the free run and of the evaluated part of LVMS B. Was 10 s; 5 s skips only the first
# seconds (startup artifact in vy at about 0.6 s, car accelerating 6.5 -> 10 m/s).
CFG, Ts = "deep_dynamics_iac", 0.04
# test file: LVMS run B by default; override e.g. LVMS_TEST=Putnam_park2023_run4_1_15 (outputs then get a tag)
TEST = os.environ.get("LVMS_TEST", "LVMS_23_01_04_B_15")
TEST_NAME = {"LVMS_23_01_04_B_15": "LVMS run B", "Putnam_park2023_run4_1_15": "Putnam run4_1"}.get(TEST, TEST)
TEST_TAG = "" if TEST == "LVMS_23_01_04_B_15" else "_on_" + TEST.replace("_15", "")
T_SKIP = float(os.environ.get("LVMS_T_SKIP", 5.0))  # override: LVMS_T_SKIP=0.6 python3 ... (0.6 s = first window)
STATES = ["vx (m/s)", "vy (m/s)", "yaw rate (rad/s)"]
param_dict = yaml.safe_load(open("../cfgs/model/{}.yaml".format(CFG)))


def run_dir(run):
    return "../output/{}/{}".format(CFG, run)


def load(run):
    rd = run_dir(run)
    ep = max(int(re.search(r"epoch_(\d+)\.pth", q).group(1)) for q in glob.glob(rd + "/epoch_*.pth"))
    m = string_to_model["DeepDynamicsIAC"](param_dict, eval=True)
    m.load_state_dict(torch.load("{}/epoch_{}.pth".format(rd, ep), map_location="cpu"))
    m.eval()
    return m, pickle.load(open(rd + "/scaler.pkl", "rb")), ep


class SafeScaler:  # a free run that blows up must not crash the scaler
    def __init__(self, sc):
        self.sc = sc

    def transform(self, a):
        return self.sc.transform(np.nan_to_num(a, nan=0.0, posinf=1e6, neginf=-1e6))


def diverge_mask(pred, rr):  # running RMSE set to NaN from the first non-finite or |state| > 1e3 step
    bad = ~np.isfinite(pred).all(1) | (np.abs(pred) > 1e3).any(1)
    if bad.any():
        rr = rr.copy()
        rr[int(np.argmax(bad)):] = np.nan
        return rr, int(np.argmax(bad)) + 1
    return rr, None


d = np.load("../data/{}.npz".format(TEST))
feats, labels = d["features"], d["labels"]
keep = feats.any(axis=(1, 2))
feats, labels = feats[keep], labels[keep]
s0 = int(round(T_SKIP / Ts)) - feats.shape[1]
feats, Y = feats[s0:], labels[s0:]
idx = np.arange(len(feats))
steps = np.arange(1, len(Y) + 1)
running = lambda v: np.sqrt(np.cumsum((v - Y) ** 2, axis=0) / steps[:, None])
