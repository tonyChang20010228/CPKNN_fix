// include/bitonic_fixed.h
// Corrected oblivious Bitonic sort for the CP-kNN coordinator (header-only, OpenFHE CKKS).
// Fixes versus git-HEAD Coordinator::BitonicTopK / CompareSwap:
//   * both outputs (min AND max) are written back, so the network really sorts;
//   * the direction bit (i & k) == 0 of the bitonic schedule is honoured;
//   * padding to a power of two uses a maximal-distance dummy (Delta = 1 in the normalised domain) with a zero label,
//     not a copy of the last record;
//   * the label ciphertext follows the distance through the same soft mask (min and max side);
//   * the comparator is a designed composite odd sign polynomial (exp/sign_design.py generates sign_cmp.h), not 2 iterations of 1.5z-0.5z^3;
//   * a compare-swap that cannot finish in the remaining levels THROWS (HEAD silently stopped iterating and returned
//     a non-0/1 mask); refresh by bootstrapping is the caller's job and is not done here.
// Distances must be normalised into [0,1] (z = a - b then lies in [-1,1]).
#pragma once
#include "onehot_argmax.h"

namespace bitonicfx {
using namespace lbcrypto;
using onehot::CT;

struct Rec {
    CT d, y;
};

inline uint32_t PolyDepth(size_t ncoef) {
    uint32_t deg = 2 * (uint32_t)ncoef - 1, d = 0;
    while ((1u << d) < deg + 1) d++;
    return d;
}

// levels one compare-swap consumes: sign stages + the m*(b-a) product
inline uint32_t CswapLevels(const std::vector<std::vector<double>>& st) {
    uint32_t l = 1;
    for (auto& s : st) l += PolyDepth(s.size());
    return l;
}

inline void Cswap(const CryptoContext<DCRTPoly>& cc, const Rec& a, const Rec& b, Rec& mn, Rec& mx,
                  const std::vector<std::vector<double>>& st, uint32_t total_depth) {
    const uint32_t need = CswapLevels(st);
    const uint32_t used = std::max(std::max(a.d->GetLevel(), b.d->GetLevel()), std::max(a.y->GetLevel(), b.y->GetLevel()));
    if (used + need > total_depth)
        throw std::runtime_error("Bitonic compare-swap needs " + std::to_string(need) + " levels but only " +
                                 std::to_string(total_depth - used) + " remain: bootstrapping required");
    auto z = cc->EvalSub(a.d, b.d);                                   // in [-1,1]
    for (size_t s = 0; s + 1 < st.size(); ++s) z = onehot::OddPoly(cc, z, st[s], 1.0, 0.0);
    auto m = onehot::OddPoly(cc, z, st.back(), -0.5, 0.5);            // ~1 iff a < b
    auto md = cc->EvalMult(m, cc->EvalSub(b.d, a.d));
    auto my = cc->EvalMult(m, cc->EvalSub(b.y, a.y));
    mn.d = cc->EvalSub(b.d, md);  mx.d = cc->EvalAdd(a.d, md);
    mn.y = cc->EvalSub(b.y, my);  mx.y = cc->EvalAdd(a.y, my);
}

// Ascending bitonic sort of a power-of-two list. Returns the number of compare-swaps in `n_cswap`.
inline std::vector<Rec> Sort(const CryptoContext<DCRTPoly>& cc, std::vector<Rec> v,
                             const std::vector<std::vector<double>>& st, uint32_t total_depth, long* n_cswap = nullptr) {
    const int n = (int)v.size();
    if (n & (n - 1)) throw std::runtime_error("bitonic size must be a power of two");
    long count = 0;
    for (int k = 2; k <= n; k <<= 1) {
        for (int j = k / 2; j >= 1; j >>= 1) {
            std::vector<std::pair<int, int>> pairs;
            for (int i = 0; i < n; ++i) {
                int p = i ^ j;
                if (p > i) pairs.emplace_back(i, p);
            }
            std::vector<Rec> out = v;
            std::string err;
#pragma omp parallel for
            for (int t = 0; t < (int)pairs.size(); ++t) {
                int lo = pairs[t].first, hi = pairs[t].second;
                bool asc = ((lo & k) == 0);
                try {
                    Rec mn, mx;
                    Cswap(cc, v[lo], v[hi], mn, mx, st, total_depth);
                    out[lo] = asc ? mn : mx;
                    out[hi] = asc ? mx : mn;
                } catch (const std::exception& e) {
#pragma omp critical
                    err = e.what();
                }
            }
            if (!err.empty()) throw std::runtime_error(err);
            count += (long)pairs.size();
            v = std::move(out);
        }
    }
    if (n_cswap) *n_cswap = count;
    return v;
}
}  // namespace bitonicfx
