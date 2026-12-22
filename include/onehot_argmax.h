// include/onehot_argmax.h
// Depth-frugal encrypted ArgMax that returns a ONE-HOT class vector (header-only, OpenFHE CKKS).
//
// Input : ct_votes with votes v_c in slots 0..C-1 (integers 0..k_max), every other slot 0.
// Output: slot c = 1 iff c is the argmax (ties -> lowest class index), all other slots ~0.
//
// Idea: class c wins iff it beats every other class c'; the C-1 comparisons are done in parallel on
// rotated copies of the vote vector and multiplied in a balanced tree.
//   u  = v' + Rot(v', -C)                       (copy of the vote block in slots C..2C-1, v' = v / sigma)
//   r_s = Rot(u, s)         s = 1..C-1          (slot c<C holds v'_{(c+s) mod C})
//   x_s = v' - r_s + off_s   with off_s[c] = +0.5/sigma if (c+s)<C   (c' > c : c wins on v_c >= v_c')
//                                          = -0.5/sigma otherwise     (c' < c : c wins only on v_c > v_c')
//                                          = -1/sigma   for slots c>=C (forces the factor to ~0)
//   m_s = 0.5 + 0.5 * P(x_s)                     (P = composite odd sign polynomial, |x_s| <= 1)
//   out = prod_s m_s                             (balanced multiplication tree, ceil(log2(C-1)) levels)
// Votes are integers, so |v_c - v_c'| is 0 or >= 1 and |x_s| >= 0.5/sigma; the design gap `kSignGap`
// must not exceed that, i.e. sigma <= 0.5 / gap.  Depth = 1 (scaling) + sign levels + ceil(log2(C-1)).
// Needs rotation keys for indices 1..C-1 and -C under the evaluating key.
#pragma once
#include "openfhe.h"
#include <algorithm>
#include <cmath>
#include <vector>

namespace onehot {
using namespace lbcrypto;
using CT = Ciphertext<DCRTPoly>;

// off + sc * sum_k c[k] z^(2k+1), multiplicative depth ceil(log2(deg+1)) (power-of-two ladder).
inline CT OddPoly(const CryptoContext<DCRTPoly>& cc, const CT& z, const std::vector<double>& c, double sc,
                  double off) {
    const uint32_t deg = 2 * (uint32_t)c.size() - 1;
    std::vector<CT> pw{z};
    for (uint32_t b = 1; (1u << b) <= deg; b++) pw.push_back(cc->EvalMult(pw.back(), pw.back()));
    CT acc;
    bool have = false;
    for (size_t k = 0; k < c.size(); k++) {
        const uint32_t i = 2 * (uint32_t)k + 1;
        std::vector<std::pair<uint32_t, CT>> items;
        for (uint32_t b = 0; (1u << b) <= i; b++)
            if (i & (1u << b)) items.emplace_back(b, pw[b]);
        items[0] = {items[0].first + 1, cc->EvalMult(items[0].second, sc * c[k])};
        while (items.size() > 1) {
            std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            auto m = cc->EvalMult(items[0].second, items[1].second);
            uint32_t d = std::max(items[0].first, items[1].first) + 1;
            items.erase(items.begin(), items.begin() + 2);
            items.emplace_back(d, m);
        }
        acc = have ? cc->EvalAdd(acc, items[0].second) : items[0].second;
        have = true;
    }
    return off != 0.0 ? cc->EvalAdd(acc, off) : acc;
}

// Rotation indices the evaluator must hold keys for.
inline std::vector<int> RotationsNeeded(int C) {
    std::vector<int> r;
    for (int s = 1; s < C; ++s) r.push_back(s);
    r.push_back(-C);
    return r;
}

inline CT OneHotArgMax(const CryptoContext<DCRTPoly>& cc, const CT& votes, int C, int k_max,
                       const std::vector<std::vector<double>>& sign_stages, size_t slots) {
    const double sigma = (double)k_max + 1.0;                 // |x_s| <= k_max + 0.5 < sigma
    auto vs = cc->EvalMult(votes, 1.0 / sigma);               // v' = v / sigma
    auto u = cc->EvalAdd(vs, cc->EvalRotate(vs, -C));
    std::vector<CT> m(C - 1);
#pragma omp parallel for
    for (int s = 1; s < C; ++s) {
        auto r = cc->EvalRotate(u, s);
        std::vector<double> off(slots, -1.0 / sigma);
        for (int c = 0; c < C; ++c) off[c] = ((c + s) < C ? 0.5 : -0.5) / sigma;
        Plaintext poff = cc->MakeCKKSPackedPlaintext(off);
        auto x = cc->EvalAdd(cc->EvalSub(vs, r), poff);
        for (size_t st = 0; st + 1 < sign_stages.size(); ++st) x = OddPoly(cc, x, sign_stages[st], 1.0, 0.0);
        m[s - 1] = OddPoly(cc, x, sign_stages.back(), 0.5, 0.5);      // 0.5 + 0.5 * P(x)
    }
    while (m.size() > 1) {                                    // balanced product tree
        std::vector<CT> nx;
        for (size_t i = 0; i + 1 < m.size(); i += 2) nx.push_back(cc->EvalMult(m[i], m[i + 1]));
        if (m.size() % 2) nx.push_back(m.back());
        m = std::move(nx);
    }
    return m[0];
}
}  // namespace onehot
