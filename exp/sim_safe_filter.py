"""PLAINTEXT simulation of the interval-form ObliviousFilter on datasets where N_i >> K_out.

Checks the filter properties:
  Thm 2 (no wrongful pruning): if no cloud overflows (|S_i| <= K_out), the candidates contain a true global kNN set.
  Thm 3 (overflow probability): Pr[|S_i| > K_out] = (1-p_i)^T, p_i = #{j : K <= B(s_j) <= K_out} / N_i.
  Thm 4 (sufficient margin):    how often U_i + delta + 0.5 <= K holds for a comparator that resolves eps.
Nothing here is encrypted. Compaction accuracy (fractional masks breaking the prefix sum) is NOT modelled;
the soft model only reports how many masks end up fractional.

Usage: python3 -P sim_safe_filter.py <digits|mnist|covtype> <data_dir> <out_dir> [n_queries]
"""
import csv
import sys
import time

import numpy as np

SEED = 11


def load(name, data_dir):
    """Return database X (features in [0,1]), labels y, queries Q, number of clouds M."""
    from sklearn import datasets
    rng = np.random.default_rng(SEED)
    if name == "digits":
        d = datasets.load_digits()
        X, y, M, split = d.data / 16.0, d.target, 2, None
    elif name == "mnist":
        d = datasets.fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff", data_home=data_dir)
        X, y, M, split = d.data / 255.0, d.target.astype(int), 10, 60000     # standard train/test split
    elif name == "covtype":
        d = datasets.fetch_covtype(data_home=data_dir)
        X = d.data.astype(np.float64)
        lo, hi = X.min(0), X.max(0)
        X = (X - lo) / np.where(hi > lo, hi - lo, 1)
        y, M, split = d.target - 1, 10, None
    else:
        raise SystemExit("unknown dataset " + name)
    X = X.astype(np.float32)
    if split:
        pool = X[split:]
        db, yd = X[:split], y[:split]
    else:
        perm = rng.permutation(len(X))
        pool = X[perm[:1000]]
        db, yd = X[perm[1000 if name == "covtype" else 100:]], y[perm[1000 if name == "covtype" else 100:]]
        if name == "digits":
            pool = X[perm[:100]]
    return db, np.asarray(yd), pool, M


def vote(scores, labels, ids, k):
    order = np.lexsort((ids, scores))[:k]
    return int(np.argmax(np.bincount(labels[order], minlength=10))), np.sort(scores[order])


def main(name, data_dir, out_dir, nq):
    t0 = time.time()
    X, y, pool, M = load(name, data_dir)
    rng = np.random.default_rng(SEED + 1)
    Q = pool[rng.choice(len(pool), min(nq, len(pool)), replace=False)]
    nq = len(Q)
    parts = np.array_split(rng.permutation(len(X)), M)          # random horizontal partition
    norm2 = np.einsum("ij,ij->i", X, X)
    scores = norm2[None, :] - 2.0 * (Q @ X.T)                   # (nq, N): s = |x|^2 - 2<x,q>
    tau = 1.02 * float(scores.max() - scores.min())             # public scaling constant (empirical range)
    Ni = min(len(p) for p in parts)
    print(f"{name}: N={len(X)} d={X.shape[1]} M={M} N_i~{Ni} queries={nq} tau={tau:.2f} load={time.time()-t0:.0f}s")

    Ks, ratios, Ts, ks, epss = (32, 128, 512), (2, 4, 8), (16, 32, 64, 128, 256), (1, 3, 5, 10, 20), (0.0, 0.001, 0.01)
    Tmax = max(Ts)
    agg = {}                                                    # (K, Kout, T, k) -> counters
    margin = {}                                                 # (K, k, eps) -> [holds, total]
    soft = {}                                                   # (K, Kout, T, eps) -> counters
    violations = []

    for qi in range(nq):
        s = scores[qi]
        top = np.argpartition(s, 64)[:65]
        top = top[np.lexsort((top, s[top]))]                    # nearest 65, ties by index
        clouds = []
        for ci, ids in enumerate(parts):
            sc = s[ids]
            srt = np.sort(sc)
            piv = np.random.default_rng([SEED, qi, ci]).integers(0, len(sc), Tmax)
            v = sc[piv]
            B = np.searchsorted(srt, v, "left")
            Brec = np.searchsorted(srt, srt, "left")            # B(s_j) of every record
            clouds.append((ids, sc, srt, v, B, Brec))
        truth = {k: vote(s[top], y[top], top, k) for k in ks}

        # ---- exact comparisons: Thm 2 and Thm 3 ----
        for K in Ks:
            for ratio in ratios:
                Kout = K * ratio
                if Kout >= Ni:
                    continue                                    # filter would be inactive
                for T in Ts:
                    cand, overflow, bound = [], 0, []
                    for ids, sc, srt, v, B, Brec in clouds:
                        good = B[:T] >= K
                        h = v[:T][good].min() if good.any() else np.inf
                        S = np.nonzero(sc < h)[0]
                        overflow += len(S) > Kout
                        cand.append(ids[S[:Kout]])              # truncation by position
                        p = np.count_nonzero((Brec >= K) & (Brec <= Kout)) / len(sc)
                        bound.append((1 - p) ** T)
                    cand = np.concatenate(cand)
                    for k in ks:
                        if k > K:
                            continue
                        lab, near = vote(s[cand], y[cand], cand, k)
                        miss = len(near) < k or not np.array_equal(near, truth[k][1])
                        a = agg.setdefault((K, Kout, T, k), [0, 0, 0, 0.0, 0.0])
                        a[0] += 1
                        a[1] += miss
                        a[2] += lab != truth[k][0]
                        a[3] += overflow / M
                        a[4] += float(np.mean(bound))
                        if miss and overflow == 0:
                            violations.append((qi, K, Kout, T, k))

        # ---- Thm 4: does the sufficient margin hold? ----
        for eps in epss:
            g = eps * tau
            for k in ks:
                sk = s[top[k - 1]]
                U = [int(np.searchsorted(c[2], sk + 2 * g, "right" if eps == 0 else "left")) for c in clouds]
                for K in Ks:
                    if k > K:
                        continue
                    delta = max(1.0, K / 4.0)
                    m = margin.setdefault((K, k, eps), [0, 0])
                    m[0] += sum(u + (0 if eps == 0 else delta + 0.5) <= K for u in U)
                    m[1] += len(U)

        # ---- soft comparator model: unresolved comparisons output 0.5 ----
        if qi < min(nq, 30):
            K, ratio, T = 128, 4, 64
            Kout = K * ratio
            if Kout < Ni:
                delta = max(1.0, K / 4.0)
                for eps in epss[1:]:
                    g = eps * tau
                    cand, fuzzy, overflow = [], 0, 0
                    for ids, sc, srt, v, B, Brec in clouds:
                        mask = np.ones(len(sc))
                        for t in range(T):
                            lo_n = np.searchsorted(srt, v[t] - g, "right")
                            hi_n = np.searchsorted(srt, v[t] + g, "left")
                            Bt = lo_n + 0.5 * (hi_n - lo_n)
                            c = 0.5 if abs(Bt - (K - 0.5)) < delta else float(Bt >= K)
                            if c == 0:
                                continue
                            z = v[t] - sc
                            b = np.where(np.abs(z) < g, 0.5, (z > 0).astype(float))
                            mask *= 1 - c * (1 - b)
                        S = np.nonzero(mask >= 0.5)[0]
                        fuzzy += int(((mask > 0.01) & (mask < 0.99)).sum())
                        overflow += len(S) > Kout
                        cand.append(ids[S[:Kout]])
                    cand = np.concatenate(cand)
                    lab, near = vote(s[cand], y[cand], cand, 5)
                    a = soft.setdefault((K, Kout, T, eps), [0, 0, 0, 0.0, 0.0])
                    a[0] += 1
                    a[1] += not np.array_equal(near, truth[5][1])
                    a[2] += lab != truth[5][0]
                    a[3] += overflow / M
                    a[4] += fuzzy / M

    with open(f"{out_dir}/sim_safe_filter_{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "N", "M", "N_i", "queries", "tau", "violations_of_thm2"])
        w.writerow([name, len(X), M, Ni, nq, round(tau, 3), len(violations)])
        w.writerow(["exact", "K", "K_out", "T", "k", "queries", "miss_pct", "label_diff_pct",
                    "overflow_pct_per_cloud", "thm3_prediction_pct", "uplink_pairs", "comparisons_per_cloud"])
        for (K, Kout, T, k), a in sorted(agg.items()):
            w.writerow(["exact", K, Kout, T, k, a[0], round(100 * a[1] / a[0], 2), round(100 * a[2] / a[0], 2),
                        round(100 * a[3] / a[0], 3), round(100 * a[4] / a[0], 3), M * Kout, T * (Ni - 1)])
        w.writerow(["margin", "K", "k", "eps", "eps_in_score_units", "holds_pct"])
        for (K, k, eps), m in sorted(margin.items()):
            w.writerow(["margin", K, k, eps, round(eps * tau, 4), round(100 * m[0] / m[1], 2)])
        w.writerow(["soft", "K", "K_out", "T", "eps", "queries", "miss_pct", "label_diff_pct",
                    "overflow_pct_per_cloud", "fractional_masks_per_cloud"])
        for (K, Kout, T, eps), a in sorted(soft.items()):
            w.writerow(["soft", K, Kout, T, eps, a[0], round(100 * a[1] / a[0], 2), round(100 * a[2] / a[0], 2),
                        round(100 * a[3] / a[0], 2), round(a[4] / a[0], 1)])
    print(f"violations_of_thm2={len(violations)} total={time.time()-t0:.0f}s")
    for item in violations[:10]:
        print("violation", item)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 100)
