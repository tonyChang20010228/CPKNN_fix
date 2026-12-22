// exp/qs_filter.h
// Encrypted ObliviousFilter, pivot Quick-Select version (one ciphertext per record), header-only, OpenFHE CKKS.
//
// Corrected semantics (README, Status) with public-index pivots into the ORIGINAL list. Verified in
// plaintext (exp/sim_filter_interval.py, 0 mismatches in 1200 configs) to equal the interval form
//     c_t = 1[ B(v_t) >= K_t ],  B(v) = #{ d_j < v },  v_t = d[pivot_t]
//     m_j = prod_t ( 1 - c_t * (1 - b_jt) ),  b_jt = ApproxLT(d_j, v_t)      (kept iff d_j < min{ v_t : c_t = 1 })
// The T pivot tests do not depend on each other, so there is no round-to-round state and no bootstrapping.
// The pivot record itself is excluded from its own count (b_{p_t,t} := 0 exactly, strict '<').
// Compaction follows the thesis (PrefixSum + ScatterByIndex): idx_j = sum_{l<=j} m_l and
//     e_jr = 1 - P(z)^2,  z = (idx_j - r) / Ns   (P = odd sign polynomial, so e = 1 iff idx_j = r)
//     out_r = sum_j e_jr * m_j * (d_j, y_j)  +  (1 - sum_j e_jr * m_j) * (Delta, 0)
// Distances must be normalised into [0,1]; Delta = 1.
#pragma once
#include "onehot_argmax.h"
#include <chrono>
#include <random>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace qs {
using namespace lbcrypto;
using onehot::CT;
using CC = CryptoContext<DCRTPoly>;
using Stages = std::vector<std::vector<double>>;

inline uint32_t PolyDepth(size_t ncoef) {
    uint32_t deg = 2 * (uint32_t)ncoef - 1, d = 0;
    while ((1u << d) < deg + 1) d++;
    return d;
}
inline uint32_t SignLevels(const Stages& st) {
    uint32_t l = 0;
    for (auto& s : st) l += PolyDepth(s.size());
    return l;
}
inline uint32_t CeilLog2(uint32_t x) {
    uint32_t l = 0;
    while ((1u << l) < x) l++;
    return l;
}

// off + sc * P(z), P the composite odd sign polynomial of `st`
inline CT SignP(const CC& cc, CT z, const Stages& st, double sc, double off) {
    for (size_t s = 0; s + 1 < st.size(); ++s) z = onehot::OddPoly(cc, z, st[s], 1.0, 0.0);
    return onehot::OddPoly(cc, z, st.back(), sc, off);
}
// ~ 1[a < b]
inline CT ApproxLT(const CC& cc, const CT& a, const CT& b, const Stages& st) {
    return SignP(cc, cc->EvalSub(a, b), st, -0.5, 0.5);
}

struct Params {
    uint32_t T = 16, K_t = 8, sharpen = 2;
    uint64_t seed = 1;
    double Ns = 0;                       // count normaliser (>= N)
    const Stages* sd = nullptr;          // item-vs-pivot comparator
    const Stages* sc = nullptr;          // count-vs-K_t comparator
};

// levels the mask stage needs after the input distance ciphertexts (input at level 0)
inline uint32_t MaskLevels(const Params& p) {
    return SignLevels(*p.sd) + 1 /*count scale*/ + SignLevels(*p.sc) + 1 /*c*b*/ + CeilLog2(p.T) + 2 * p.sharpen;
}
inline uint32_t CompactLevels(const Stages& se, uint32_t esq) { return 1 + SignLevels(se) + 1 + esq + 1 + 1; }

inline std::vector<uint32_t> Pivots(uint32_t N, uint32_t T, uint64_t seed) {
    std::mt19937_64 g(seed);
    std::vector<uint32_t> p(T);
    for (auto& x : p) x = (uint32_t)(g() % N);
    return p;
}

struct MaskResult {
    std::vector<CT> m, c;
    std::vector<uint32_t> piv;
    double t_pass1 = 0, t_pass2 = 0;
};

using Clock = std::chrono::steady_clock;
inline double Secs(Clock::time_point a) { return std::chrono::duration<double>(Clock::now() - a).count(); }

inline MaskResult Mask(const CC& cc, const std::vector<CT>& d, const Params& P) {
    const uint32_t N = (uint32_t)d.size();
    MaskResult R;
    R.piv = Pivots(N, P.T, P.seed);
    R.c.resize(P.T);
    // ---- pass 1: counts B_t and direction bits c_t (b_jt is recomputed in pass 2 to bound memory) ----
    auto t0 = Clock::now();
    int nth = 1;
#ifdef _OPENMP
    nth = omp_get_max_threads();
#endif
    for (uint32_t t = 0; t < P.T; ++t) {
        const uint32_t p = R.piv[t];
        std::vector<CT> part(nth);
#pragma omp parallel
        {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            CT acc;
            bool have = false;
#pragma omp for schedule(dynamic)
            for (int j = 0; j < (int)N; ++j) {
                if ((uint32_t)j == p) continue;
                CT b = ApproxLT(cc, d[j], d[p], *P.sd);
                acc = have ? cc->EvalAdd(acc, b) : b;
                have = true;
            }
            if (have) part[tid] = acc;
        }
        CT B;
        for (auto& x : part)
            if (x) B = B ? cc->EvalAdd(B, x) : x;
        CT z = cc->EvalMult(cc->EvalSub(B, (double)P.K_t - 0.5), 1.0 / P.Ns);
        R.c[t] = SignP(cc, z, *P.sc, 0.5, 0.5);                  // ~ 1[B >= K_t]
    }
    R.t_pass1 = Secs(t0);
    // ---- pass 2: m_j = prod_t (1 - c_t + c_t * b_jt) ----
    auto t1 = Clock::now();
    std::vector<CT> omc(P.T);
    for (uint32_t t = 0; t < P.T; ++t) omc[t] = cc->EvalAdd(cc->EvalNegate(R.c[t]), 1.0);
    R.m.resize(N);
#pragma omp parallel for schedule(dynamic)
    for (int j = 0; j < (int)N; ++j) {
        std::vector<std::pair<int, CT>> stk;
        for (uint32_t t = 0; t < P.T; ++t) {
            CT u;
            if ((uint32_t)j == R.piv[t]) u = omc[t];
            else u = cc->EvalAdd(cc->EvalMult(R.c[t], ApproxLT(cc, d[j], d[R.piv[t]], *P.sd)), omc[t]);
            stk.emplace_back(0, u);
            while (stk.size() >= 2 && stk[stk.size() - 1].first == stk[stk.size() - 2].first) {
                CT pr = cc->EvalMult(stk[stk.size() - 2].second, stk.back().second);
                int lv = stk.back().first + 1;
                stk.pop_back(); stk.pop_back();
                stk.emplace_back(lv, pr);
            }
        }
        CT m = stk.back().second;
        for (int i = (int)stk.size() - 2; i >= 0; --i) m = cc->EvalMult(m, stk[i].second);
        for (uint32_t s = 0; s < P.sharpen; ++s) {               // m <- m^2 (3 - 2m): pushes toward {0,1}
            CT sq = cc->EvalMult(m, m);
            CT l = cc->EvalAdd(cc->EvalMult(m, -2.0), 3.0);
            m = cc->EvalMult(sq, l);
        }
        R.m[j] = m;
    }
    R.t_pass2 = Secs(t1);
    return R;
}

struct CompactResult {
    std::vector<CT> D, Y;
    double t_compact = 0;
    uint32_t level_idx = 0;
};

inline CompactResult Compact(const CC& cc, const std::vector<CT>& d, const std::vector<CT>& y, uint32_t esq,
                             const std::vector<CT>& m, uint32_t K_cap, double Ns_i, const Stages& se) {
    const uint32_t N = (uint32_t)d.size();
    CompactResult R;
    auto t0 = Clock::now();
    std::vector<CT> zj(N);
    CT run;
    for (uint32_t j = 0; j < N; ++j) {                          // PrefixSum: additions only
        run = j ? cc->EvalAdd(run, m[j]) : m[j];
        zj[j] = cc->EvalMult(run, 1.0 / Ns_i);
    }
    R.level_idx = zj[N - 1]->GetLevel();
    R.D.resize(K_cap);
    R.Y.resize(K_cap);
#pragma omp parallel for schedule(dynamic)
    for (int r = 0; r < (int)K_cap; ++r) {
        CT Sd, Sy, Sf;
        for (uint32_t j = 0; j < N; ++j) {
            CT z = cc->EvalSub(zj[j], (double)(r + 1) / Ns_i);
            CT Pz = SignP(cc, z, se, 1.0, 0.0);
            CT e = cc->EvalAdd(cc->EvalNegate(cc->EvalMult(Pz, Pz)), 1.0);   // ~ 1[idx_j == r+1]
            for (uint32_t s = 0; s < esq; ++s) e = cc->EvalMult(e, e);   // non-matches ~2t -> (2t)^(2^esq), matches stay 1
            CT em = cc->EvalMult(e, m[j]);
            CT td = cc->EvalMult(em, d[j]);
            CT ty = cc->EvalMult(em, y[j]);
            Sd = j ? cc->EvalAdd(Sd, td) : td;
            Sy = j ? cc->EvalAdd(Sy, ty) : ty;
            Sf = j ? cc->EvalAdd(Sf, em) : em;
        }
        R.D[r] = cc->EvalAdd(cc->EvalSub(Sd, Sf), 1.0);          // Delta = 1 where no record was placed
        R.Y[r] = Sy;
    }
    R.t_compact = Secs(t0);
    return R;
}
}  // namespace qs
