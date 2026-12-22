"""Plaintext model of the corrected Quick-Select-style ObliviousFilter that KEEPS the original
public-index pivot (pivot position = PRF(seed||t) mod buffer_size, independent of the data).

State: alive set A (starts as all N records), accepted set ACC, remaining need r (starts at K_t).
Round t:  v = value at public position pi_t of the current buffer (a Delta dummy => v = +inf)
          below = {x in A : x < v};  cnt = |below|
          cnt >= r : A <- below                      (discard >= v side; pivot dropped)
          cnt <  r : ACC <- ACC + below; r -= cnt; A <- A minus below   (pivot stays in A)
          (this is the corrected Alg.6: the '< pivot' side is never dropped when cnt < r)
Output after T rounds: ACC + front of A, truncated to K_cap.

Variants of the buffer holding A:
  V1  no compaction: buffer = the full list of N slots, dead slots are masked (never shrinks)
  V2  compaction (prefix-sum + scatter) into a public shrinking schedule m_t = max(m_min, ceil(N * rho^t));
      records beyond m_t are dropped by position (data-independent truncation).

Comparisons here are EXACT (isolates algorithmic failure from comparator error).
Metrics: miss = some true top-k record not in the output; cost = sum over rounds of buffer size
(= number of ApproxLT calls); rounds_wasted = rounds whose pivot was a dead/dummy slot.

Usage: python3 sim_quickselect.py [n_queries]
"""
import sys
import numpy as np
from sklearn.datasets import load_digits


def run(sc, K_t, K_cap, T, rho, m_min, rng, compact):
    N = len(sc)
    alive = np.arange(N)            # ids of alive records in buffer order (front-packed)
    acc = np.empty(0, dtype=int)
    r = K_t
    m = N
    cost = 0
    wasted = 0
    for t in range(1, T + 1):
        cost += m
        pi = rng.integers(0, m)
        if compact:
            v = sc[alive[pi]] if pi < len(alive) else np.inf
            dead = pi >= len(alive)
        else:
            # no compaction: slot pi of the original list; dead if already discarded/accepted
            v = sc[pi] if (pi in alive_set) else np.inf
            dead = pi not in alive_set
        wasted += dead
        below_mask = sc[alive] < v
        cnt = int(below_mask.sum())
        if cnt >= r:
            alive = alive[below_mask]
        else:
            acc = np.concatenate([acc, alive[below_mask]])
            r -= cnt
            alive = alive[~below_mask]
        if compact:
            m_t = max(m_min, int(np.ceil(N * rho ** t)))
            if len(alive) > m_t:
                alive = alive[:m_t]
            m = m_t
        else:
            alive_set.clear(); alive_set.update(alive.tolist())
    out = np.concatenate([acc, alive])[:K_cap]
    return out, cost, wasted


def main(nq):
    X = load_digits().data / 16.0
    n, d = X.shape
    rng = np.random.default_rng(11)
    qs = rng.choice(n, nq, replace=False)
    k = 5
    print("variant,rho,K_cap,T,miss_pct,mean_cost,mean_wasted")
    global alive_set
    for K_cap in (64, 128, 256):
        for T in (8, 16, 24, 32, 48):
            cfgs = [("V1", None, False)] + [("V2", rho, True) for rho in (0.9, 0.75, 0.5)]
            for name, rho, comp in cfgs:
                miss = 0; cost = 0; wasted = 0
                for qi, q in enumerate(qs):
                    sc = (X ** 2).sum(1) - 2 * X @ X[q]
                    sc = sc[np.arange(n) != q]
                    alive_set = set(range(len(sc)))
                    out, c, w = run(sc, K_cap, K_cap, T, rho or 1.0, 2 * K_cap, np.random.default_rng(1000 + qi), comp)
                    true = np.argsort(sc, kind="stable")[:k]
                    miss += not set(true) <= set(out.tolist())
                    cost += c; wasted += w
                print(f"{name},{rho},{K_cap},{T},{100 * miss / nq:.1f},{cost / nq:.0f},{wasted / nq:.1f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100)
