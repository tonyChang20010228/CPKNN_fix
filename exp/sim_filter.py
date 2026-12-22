"""Plaintext model of the corrected data-oblivious local filter (value-bisection variant).

Circuit being modelled (everything is a fixed arithmetic circuit in the encrypted version):
  s_j   = (score_j - lo) / (hi - lo) in [0,1],   score_j = ||x_j||^2 - 2<x_j,q>
  theta = 0.5
  for t = 1..T:
      m_j   = 0.5 - 0.5 * P(s_j - theta)             # ApproxLT(s_j, theta), P = composite sign poly
      cnt   = sum_j m_j
      dir   = 0.5 - 0.5 * P((K_t - cnt) / n)          # ~ 1[cnt >= K_t]  (K_t = pruning target)
      theta = theta - (2*dir - 1) * 2^-(t+1)           # too many below theta -> lower it
  m_j = ApproxLT(s_j, theta); rank_j = round(cumsum(m)) ; output = first K_cap items with m_j>0.5 by rank,
  padded with Delta dummies.  (ScatterByIndex is modelled as exact on integer ranks.)

Metrics per query: miss = some true top-k record absent from the output; overflow = selected > K_cap;
underflow = selected < k.  Comparator error model = designed composite polynomials from sign_design.json
(gap delta, tolerance t in the key "delta_tmax").

Usage: python3 sim_filter.py sign_design.json [n_queries]
"""
import json
import sys
import numpy as np
from sklearn.datasets import load_digits


def compose(stages, z):
    for st in stages:
        z = sum(ci * z ** (2 * i + 1) for i, ci in enumerate(st["coef"]))
    return z


def lt(stages, a, b):
    return np.clip(0.5 - 0.5 * compose(stages, a - b), -0.1, 1.1)


def run_query(s, stages, T, K_t, K_cap, k):
    n = len(s)
    theta = 0.5
    for t in range(1, T + 1):
        cnt = lt(stages, s, theta).sum()
        d = lt(stages, K_t / n, cnt / n)          # ApproxLT(K_t, cnt) -> 1 iff cnt > K_t
        theta -= (2 * d - 1) * 2.0 ** -(t + 1)
    m = lt(stages, s, theta)
    sel = np.flatnonzero(m > 0.5)
    rank = np.rint(np.cumsum(m))[sel]
    out = sel[rank <= K_cap]
    return out, len(sel)


def main(path, nq):
    sd = json.load(open(path))
    X = load_digits().data / 16.0
    n, d = X.shape
    rng = np.random.default_rng(7)
    qs = rng.choice(n, nq, replace=False)
    k = 5
    # public bound options for the score range
    bounds = {"worst[-d,d]": (-float(d), float(d))}
    allsc = np.array([(X ** 2).sum(1) - 2 * X @ X[q] for q in qs])
    bounds["empirical"] = (allsc.min() - 1e-6, allsc.max() + 1e-6)
    print("bound,design,levels,T,K_cap,K_target,miss_pct,overflow_pct,underflow_pct,mean_selected")
    for bname, (lo, hi) in bounds.items():
        for dname, info in sd.items():
            if not dname.endswith("_0.05"):
                continue
            for T in (8, 12, 16):
                for K_cap in (64, 128, 256):
                    for K_t in (K_cap // 2, int(K_cap * 0.75)):
                        miss = ov = un = 0
                        sel_tot = 0
                        for q in qs:
                            sc = (X ** 2).sum(1) - 2 * X @ X[q]
                            keep = np.arange(n) != q          # exclude the query itself
                            sc = sc[keep]
                            s = (sc - lo) / (hi - lo)
                            out, ns = run_query(s, info["stages"], T, K_t, K_cap, k)
                            true = np.argsort(sc, kind="stable")[:k]
                            miss += not set(true) <= set(out)
                            ov += ns > K_cap
                            un += ns < k
                            sel_tot += ns
                        print(f"{bname},{dname},{info['levels'] + 1},{T},{K_cap},{K_t},"
                              f"{100 * miss / nq:.1f},{100 * ov / nq:.1f},{100 * un / nq:.1f},{sel_tot / nq:.1f}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 100)
