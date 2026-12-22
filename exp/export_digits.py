"""Export the sklearn-bundled UCI optdigits test set (1797 x 64) as CSV, rows shuffled with a fixed seed.
Format: label,f0..f63 with features scaled by 1/16 into [0,1].
Usage: python3 export_digits.py out.csv
"""
import sys
import numpy as np
from sklearn.datasets import load_digits

d = load_digits()
rng = np.random.default_rng(2026)
perm = rng.permutation(len(d.target))
X = d.data[perm] / 16.0
y = d.target[perm]
with open(sys.argv[1], "w") as f:
    for yi, xi in zip(y, X):
        f.write(str(int(yi)) + "," + ",".join(f"{v:.6f}" for v in xi) + "\n")
print("wrote", len(y), "rows")
