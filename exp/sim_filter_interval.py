"""Plaintext check of the interval form of the corrected pivot Quick-Select ObliviousFilter.

Claim: with the corrected PartitionByMask (cnt>=r drops the >=pivot
side, cnt<r accepts the <pivot side and r -= cnt), public-index pivots into the ORIGINAL list (V1, dead pivots
wasted) and exact comparisons, the set ACC u A that survives T rounds equals
    { j : d_j < hi },   hi = min{ v_t : B(v_t) >= K_t },   B(v) = #{ d_j < v },  v_t = d[pivot_t]
and, with b_jt = 1[d_j < v_t] and c_t = 1[B(v_t) >= K_t],   m_j = prod_t (1 - c_t * (1 - b_jt)).

Part A  : exactness test against the state-machine V1 of exp/sim_quickselect.py (same pivots).
Part B  : approximate-comparator model. ApproxLT outputs 0.5 when |a-b| < gap (a worst-case stand-in for the
          polynomial's unresolved zone) and the count comparison outputs 0.5 when |B - K_t| < delta.
          Reports the miss rate (some true top-k record has m < 0.5, after truncation to the first K_cap
          positions) and the output size.
Usage: python3 sim_filter_interval.py [n_queries]
"""
import sys
import numpy as np
from sklearn.datasets import load_digits


def v1_state_machine(sc, K_t, T, pivots):
    N = len(sc)
    alive = np.arange(N)
    acc = np.empty(0, dtype=int)
    r = K_t
    alive_set = set(range(N))
    for t in range(T):
        pi = pivots[t]
        v = sc[pi] if pi in alive_set else np.inf
        below = sc[alive] < v
        cnt = int(below.sum())
        if cnt >= r:
            alive = alive[below]
        else:
            acc = np.concatenate([acc, alive[below]])
            r -= cnt
            alive = alive[~below]
        alive_set = set(alive.tolist())
    return set(acc.tolist()) | set(alive.tolist())


def interval_exact(sc, K_t, T, pivots):
    hi = np.inf
    for t in range(T):
        v = sc[pivots[t]]
        if (sc < v).sum() >= K_t:
            hi = min(hi, v)
    return set(np.nonzero(sc < hi)[0].tolist())


def soft_mask(dn, K_t, T, pivots, gap, delta):
    """m_j under the approximate-comparator model."""
    N = len(dn)
    m = np.ones(N)
    for t in range(T):
        v = dn[pivots[t]]
        z = v - dn                                   # >0  <=>  d_j < v
        b = np.where(np.abs(z) < gap, 0.5, (z > 0).astype(float))
        B = b.sum()
        c = 0.5 if abs(B - (K_t - 0.5)) < delta else float(B >= K_t)
        m *= 1 - c * (1 - b)
    return m


def main(nq):
    X = load_digits().data / 16.0
    n = len(X)
    rng = np.random.default_rng(11)
    qs = rng.choice(n, nq, replace=False)
    scores = []
    for q in qs:
        sc = (X ** 2).sum(1) - 2 * X @ X[q]
        scores.append(sc[np.arange(n) != q])
    lo = min(s.min() for s in scores)
    hi = max(s.max() for s in scores)
    rng_ = 1.02 * (hi - lo)
    k = 5

    # ---- Part A: exactness ----
    bad = 0
    tot = 0
    for K_t in (32, 64, 128, 256):
        for T in (8, 24, 48):
            for qi, sc in enumerate(scores):
                prg = np.random.default_rng(1000 + qi)
                piv = [int(prg.integers(0, len(sc))) for _ in range(T)]
                a = v1_state_machine(sc, K_t, T, piv)
                b = interval_exact(sc, K_t, T, piv)
                tot += 1
                bad += (a != b)
    print(f"partA,configs,{tot},mismatches,{bad}")

    # ---- Part B: approximate comparator ----
    print("partB,K_t,K_cap,T,gap,delta,miss_pct,mean_out,max_out,mean_fuzzy,overflow_pct")
    for gap in (0.0, 0.01, 0.03):
        for K_t, K_cap in ((32, 64), (64, 128), (64, 256), (128, 256), (128, 128)):
            delta = max(1.0, K_t / 4.0)
            for T in (8, 16, 24, 32):
                miss = 0
                outs = []
                fuzz = []
                over = 0
                for qi, sc in enumerate(scores):
                    dn = (sc - lo) / rng_
                    prg = np.random.default_rng(1000 + qi)
                    piv = [int(prg.integers(0, len(sc))) for _ in range(T)]
                    m = soft_mask(dn, K_t, T, piv, gap, delta)
                    sel = np.nonzero(m >= 0.5)[0]
                    outs.append(len(sel))
                    fuzz.append(int(((m > 0.01) & (m < 0.99)).sum()))
                    over += len(sel) > K_cap
                    kept = sel[:K_cap]                      # truncation by position
                    true = np.argsort(sc, kind="stable")[:k]
                    miss += not set(true.tolist()) <= set(kept.tolist())
                print(f"partB,{K_t},{K_cap},{T},{gap},{delta:.0f},{100 * miss / nq:.1f},{np.mean(outs):.0f},"
                      f"{max(outs)},{np.mean(fuzz):.1f},{100 * over / nq:.1f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100)
