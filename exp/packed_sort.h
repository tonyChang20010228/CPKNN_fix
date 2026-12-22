// exp/packed_sort.h
// Slot-packed oblivious Bitonic sort: the local ObliviousFilter backend (header-only, OpenFHE CKKS).
//
// Layout: record at position pos (0..W-1, W a power of two) owns slots pos*C .. pos*C+C-1.
//   D : distance of the record replicated in its C slots (normalised into [0,1]; padding = 1)
//   Y : one-hot class vector of the record (C slots; padding = 0)
// One bitonic stage (k, j) is ONE batch of operations on the two ciphertexts D, Y instead of W/2 pair-wise
// compare-swaps on 2W ciphertexts:
//   p   = partner values   (rotations by +-j*C, selected by public 0/1 masks, 1 level)
//   z   = tau * (p - X)    tau = -1 where the slot keeps the MIN of its pair, +1 where it keeps the MAX
//   g   = 0.5 + 0.5*P(z)   P = composite odd sign polynomial        (g ~ 1 iff the slot must take p)
//   X'  = X + (p - X) * g  applied to D and to Y with the SAME g (labels follow their distances)
// Levels per stage = 1 (mask) + PolyDepth(sign stages) + 1 (product).
// Records closer than the design gap of the sign polynomial are blended instead of swapped (epsilon-approximate
// order); after the sort the first K_cap positions are the filter output, positions >= K_cap are dropped.
#pragma once
#include "onehot_argmax.h"

namespace packed {
using namespace lbcrypto;
using onehot::CT;
using CC = CryptoContext<DCRTPoly>;

struct Layout {
    uint32_t W = 0;        // positions (power of two)
    uint32_t C = 0;        // slots per position (classes)
    uint32_t slots = 0;    // ciphertext slot count (power of two >= W*C)
};

inline uint32_t PolyDepth(size_t ncoef) {
    uint32_t deg = 2 * (uint32_t)ncoef - 1, d = 0;
    while ((1u << d) < deg + 1) d++;
    return d;
}

inline uint32_t StageLevels(const std::vector<std::vector<double>>& st) {
    uint32_t l = 2;
    for (auto& s : st) l += PolyDepth(s.size());
    return l;
}

inline uint32_t NumStages(uint32_t W) {
    uint32_t m = 0;
    while ((1u << m) < W) m++;
    return m * (m + 1) / 2;
}

// rotation indices the sort needs (positive and negative j*C for j = 1,2,4,..,W/2)
inline std::vector<int32_t> RotationsNeeded(const Layout& L) {
    std::vector<int32_t> r;
    for (uint32_t j = 1; j < L.W; j <<= 1) {
        r.push_back((int32_t)(j * L.C));
        r.push_back(-(int32_t)(j * L.C));
    }
    return r;
}

// One bitonic stage on (D, Y). `k` is the bitonic block size, `j` the compare distance (both in positions).
inline void Stage(const CC& cc, const Layout& L, CT& D, CT& Y, uint32_t k, uint32_t j,
                  const std::vector<std::vector<double>>& st) {
    const uint32_t S = L.slots;
    std::vector<double> m0(S, 0.0), m1(S, 0.0), tm0(S, 0.0), tm1(S, 0.0), tx(S, 0.0);
    for (uint32_t pos = 0; pos < L.W; ++pos) {
        const bool low = ((pos & j) == 0);                       // partner at pos + j
        const bool keep_min = low == ((pos & k) == 0);           // asc block: low keeps min; desc block: high keeps min
        const double tau = keep_min ? -1.0 : 1.0;
        for (uint32_t c = 0; c < L.C; ++c) {
            const uint32_t s = pos * L.C + c;
            (low ? m0 : m1)[s] = 1.0;
            (low ? tm0 : tm1)[s] = tau;
            tx[s] = tau;
        }
    }
    auto pt = [&](const std::vector<double>& v) { return cc->MakeCKKSPackedPlaintext(v, 1, 0, nullptr, S); };
    Plaintext pm0 = pt(m0), pm1 = pt(m1), ptm0 = pt(tm0), ptm1 = pt(tm1), ptx = pt(tx);
    const int32_t sh = (int32_t)(j * L.C);

    auto partner = [&](const CT& X, const Plaintext& a, const Plaintext& b) {
        auto up = cc->EvalRotate(X, sh);      // slot s holds X[s + j*C]
        auto dn = cc->EvalRotate(X, -sh);     // slot s holds X[s - j*C]
        return cc->EvalAdd(cc->EvalMult(up, a), cc->EvalMult(dn, b));
    };
    CT pD = partner(D, pm0, pm1);
    CT pY = partner(Y, pm0, pm1);
    CT tpD = partner(D, ptm0, ptm1);          // tau * partner value
    CT z = cc->EvalSub(tpD, cc->EvalMult(D, ptx));    // tau * (p - X), in [-1,1]
    for (size_t s = 0; s + 1 < st.size(); ++s) z = onehot::OddPoly(cc, z, st[s], 1.0, 0.0);
    CT g = onehot::OddPoly(cc, z, st.back(), 0.5, 0.5);
    CT dD = cc->EvalSub(pD, D), dY = cc->EvalSub(pY, Y);
    D = cc->EvalAdd(D, cc->EvalMult(dD, g));
    Y = cc->EvalAdd(Y, cc->EvalMult(dY, g));
}

// Full ascending sort. `refresh(D,Y)` is called before every stage and must bootstrap when needed.
template <class Refresh>
inline long Sort(const CC& cc, const Layout& L, CT& D, CT& Y, const std::vector<std::vector<double>>& st,
                 Refresh refresh) {
    long stages = 0;
    for (uint32_t k = 2; k <= L.W; k <<= 1)
        for (uint32_t j = k >> 1; j >= 1; j >>= 1) {
            refresh(D, Y);
            Stage(cc, L, D, Y, k, j, st);
            ++stages;
        }
    return stages;
}

// Pack per-record ciphertexts into (D,Y).
//   d[i] : scalar score replicated in every slot (output of Cloud::InnerProduct minus norm part), unnormalised
//   y[i] : one-hot class in slots 0..C-1, other slots 0
// Normalisation dn = (s - lo) / range is folded into the mask multiplication (no extra level).
// Records i >= d.size() are padded with D = pad (1.0), Y = 0.
inline void Pack(const CC& cc, const Layout& L, const std::vector<CT>& d, const std::vector<CT>& y, double lo,
                 double range, CT& D, CT& Y) {
    const uint32_t S = L.slots, n = (uint32_t)d.size();
    std::vector<double> mC(S, 0.0), mCs(S, 0.0), padv(S, 0.0), offv(S, 0.0);
    for (uint32_t c = 0; c < L.C; ++c) { mC[c] = 1.0; mCs[c] = 1.0 / range; offv[c] = -lo / range; }
    for (uint32_t pos = n; pos < L.W; ++pos)
        for (uint32_t c = 0; c < L.C; ++c) padv[pos * L.C + c] = 1.0;
    auto pt = [&](const std::vector<double>& v) { return cc->MakeCKKSPackedPlaintext(v, 1, 0, nullptr, S); };
    Plaintext pScale = pt(mCs), pMask = pt(mC), pOff = pt(offv), pPad = pt(padv);

    std::vector<CT> ld(n), ly(n);
#pragma omp parallel for
    for (int i = 0; i < (int)n; ++i) {
        ld[i] = cc->EvalAdd(cc->EvalMult(d[i], pScale), pOff);   // normalised distance in slots 0..C-1
        ly[i] = cc->EvalMult(y[i], pMask);
    }
    // binary tree of shifted adds: block of 2^t records, shift by -2^t*C moves the right half over the left
    auto tree = [&](std::vector<CT> v) {
        for (uint32_t t = 0; (1u << t) < n; ++t) {
            const int32_t sh = -(int32_t)((1u << t) * L.C);
            std::vector<CT> nx((v.size() + 1) / 2);
#pragma omp parallel for
            for (int a = 0; a < (int)nx.size(); ++a) {
                if (2 * a + 1 < (int)v.size()) nx[a] = cc->EvalAdd(v[2 * a], cc->EvalRotate(v[2 * a + 1], sh));
                else nx[a] = v[2 * a];
            }
            v = std::move(nx);
        }
        return v[0];
    };
    D = cc->EvalAdd(tree(ld), pPad);
    Y = tree(ly);
}

// Rotation keys needed by Pack for n records (negative powers of two times C).
inline std::vector<int32_t> PackRotations(const Layout& L, uint32_t n) {
    std::vector<int32_t> r;
    for (uint32_t t = 0; (1u << t) < n; ++t) r.push_back(-(int32_t)((1u << t) * L.C));
    return r;
}
}  // namespace packed
