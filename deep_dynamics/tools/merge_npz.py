#!/usr/bin/env python3
"""Concatenate parsed datasets (output of csv_parser.py / bayesrace_parser.py) into one training file.

Used for the real-data training set (Putnam run2_1 + run4_2, closest in size to the paper's 13,418 windows):
    python3 merge_npz.py ../data/Putnam_train_15.npz ../data/Putnam_park2023_run2_1_15.npz ../data/Putnam_park2023_run4_2_15.npz
    python3 merge_npz.py ../data/Putnam_train_16.npz ../data/Putnam_park2023_run2_1_16.npz ../data/Putnam_park2023_run4_2_16.npz
Every array (features, labels, poses) is concatenated as-is, in the given order; each recording keeps its all-zero
padding windows, as in every file from csv_parser.py.
"""
import sys

import numpy as np

if len(sys.argv) < 4:
    sys.exit(__doc__)
out, inputs = sys.argv[1], [np.load(f) for f in sys.argv[2:]]
keys = inputs[0].files
merged = {k: np.concatenate([d[k] for d in inputs]) for k in keys}
np.savez(out, **merged)
print(out, {k: v.shape for k, v in merged.items()})
