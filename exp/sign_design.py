"""Design composite odd polynomials approximating sign(x) on [delta,1] and report
the CKKS depth needed per gap delta.

Each stage is an odd polynomial of degree d (levels = ceil(log2(d+1)): 3->2, 7->3, 15->4)
found by LP (minimax |p(x)-1| on the current [lo,hi], |p| <= 1+t on [0,hi]).
Compared with the repo's composite f(z)=1.5z-0.5z^3 (2 levels per iteration).

Usage: python3 sign_design.py [--json out.json]
"""
import json
import sys
import itertools
import numpy as np
from scipy.optimize import linprog

LEVELS = {3: 2, 7: 3, 15: 4}
SLACK = 0.08   # stage domains are widened so soft-swap drift cannot push inputs outside
_cache = {}


def design(lo, hi, d):
    key = (round(lo, 12), round(hi, 12), d)
    if key in _cache:
        return _cache[key]
    m = (d + 1) // 2
    pw = np.arange(1, d + 1, 2)
    xs1 = np.linspace(lo, hi, 400)
    xs0 = np.linspace(0, hi, 400)
    # variables: c[0..m-1], t.  minimise t
    A, b = [], []
    for x in xs1:
        row = x ** pw
        A.append(np.append(row, -1.0)); b.append(1.0)      # p-1 <= t
        A.append(np.append(-row, -1.0)); b.append(-1.0)    # 1-p <= t
    for x in xs0:
        row = x ** pw
        A.append(np.append(row, -1.0)); b.append(1.0)      # p <= 1+t
        A.append(np.append(-row, -1.0)); b.append(1.0)     # -p <= 1+t
    cost = np.zeros(m + 1); cost[-1] = 1.0
    r = linprog(cost, A_ub=np.array(A), b_ub=np.array(b),
                bounds=[(None, None)] * m + [(0, None)], method="highs")
    if not r.success:
        _cache[key] = None
        return None
    c = r.x[:m]; t = r.x[-1]
    res = (c, t)
    _cache[key] = res
    return res


def evalp(c, x):
    return sum(ci * x ** (2 * i + 1) for i, ci in enumerate(c))


def search(delta, tmax=0.05, maxlev=20):
    """Cheapest degree sequence reaching error t<=tmax from gap delta."""
    best = None
    stack = [(delta, 1.0 * (1 + SLACK), [], 0)]
    while stack:
        lo, hi, seq, lev = stack.pop()
        for d in (3, 7, 15):
            L = lev + LEVELS[d]
            if L > maxlev or (best and L >= best[0]):
                continue
            r = design(lo, hi, d)
            if r is None:
                continue
            c, t = r
            nseq = seq + [(d, c)]
            if t <= tmax:
                if best is None or L < best[0]:
                    best = (L, nseq, t)
                continue
            stack.append((1 - t, (1 + t) * (1 + SLACK), nseq, L))
    return best


def f1_levels(delta, tmax=0.05):
    x = delta; k = 0
    while True:
        x = 1.5 * x - 0.5 * x ** 3
        k += 1
        if 1 - x <= tmax or k > 200:
            return 2 * k, k


if __name__ == "__main__":
    out = {}
    print("delta,tmax,f1_levels,best_levels,best_degrees,final_t")
    for tmax in (0.05, 0.01):
        for delta in (0.03, 0.01, 0.003):
            fl, fk = f1_levels(delta, tmax)
            b = search(delta, tmax)
            if b is None:
                print(f"{delta},{tmax},{fl},none,,")
                continue
            L, seq, t = b
            degs = "-".join(str(d) for d, _ in seq)
            print(f"{delta},{tmax},{fl},{L},{degs},{t:.4f}")
            out[f"{delta}_{tmax}"] = {"levels": L, "t": t,
                                      "stages": [{"deg": d, "coef": list(map(float, c))} for d, c in seq]}
    if "--json" in sys.argv:
        json.dump(out, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
