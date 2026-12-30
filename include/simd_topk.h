// include/simd_topk.h
// SIMD Bitonic top-K, the C++ port of simd_topk/ (final settings: --clean --onehot --fill random).
// Used by DataCloud::performSimdFilter and Coordinator::aggregateAndVoteSimd.
//
// All N positions of a party sit in the N slots of ONE distance ciphertext; each class has one label ciphertext.
//   key = (integer distance * key_space + global index) / S,   S = (distance_bound + 1) * key_space / 0.9
// The global index makes every key different, so the comparator never sees a tie. One layer is
//   diff = D - rot(D, h);  s = sign(diff on compared slots, public +-0.5 elsewhere);  w = (1 +- s)/2
//   D' = D - w*diff + rot(w*diff, -h),   labels likewise with the same w.
// sign is f3 composed simd_iterations times. The schedule, masks and fillers are public and data independent.
#pragma once
#include "FHE_Params.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace simdtopk {
using CT = Ciphertext<DCRTPoly>;

struct Layer {
    uint32_t            h;   // slot i is compared with slot i + h wherever lo[i] = 1
    std::vector<double> lo;  // 1 at the lower slot of every compared pair
    std::vector<double> dr;  // +1: the smaller key stays at i, -1: it goes to i + h
};

inline bool     IsPow2(uint64_t n) { return n && !(n & (n - 1)); }
inline uint32_t NextPow2(uint32_t n) {
    uint32_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

inline Layer Blank(uint32_t h, uint32_t N) { return {h, std::vector<double>(N, 0.0), std::vector<double>(N, 1.0)}; }

// Layers that sort `blocks` K-blocks at slots 0, gap, 2 gap, ..., alternately up and down. Every block must already
// be bitonic (first up, then down), as the blocks left by KeepSmaller are.
inline void MergeBlocks(std::vector<Layer>& L, uint32_t N, uint32_t K, uint32_t gap, uint32_t blocks) {
    for (uint32_t h = K / 2; h >= 1; h /= 2) {
        Layer l = Blank(h, N);
        for (uint32_t p = 0; p < blocks; ++p)
            for (uint32_t i = 0; i < K; ++i)
                if ((i / h) % 2 == 0) {
                    l.lo[p * gap + i] = 1;
                    l.dr[p * gap + i] = p % 2 == 0 ? 1 : -1;
                }
        L.push_back(l);
    }
}

// One layer: of every two neighbouring blocks (one up, one down) the K smaller keys stay in the first, as a bitonic
// block. The second one is not used any more.
inline void KeepSmaller(std::vector<Layer>& L, uint32_t N, uint32_t K, uint32_t gap, uint32_t blocks) {
    Layer l = Blank(gap, N);
    for (uint32_t p = 0; p < blocks; p += 2)
        for (uint32_t i = 0; i < K; ++i) l.lo[p * gap + i] = 1;
    L.push_back(l);
}

// Local filter: sort K-blocks in alternating directions, then keep the smaller half of block pairs until one block is
// left. Afterwards slots 0..K-1 hold the K smallest keys as a bitonic block, which is all CoordinatorSchedule needs.
inline std::vector<Layer> Schedule(uint32_t N, uint32_t K) {
    if (!IsPow2(N) || !IsPow2(K) || K > N / 2) throw std::runtime_error("simdtopk: N, K must be powers of two, K <= N/2");
    std::vector<Layer> L;
    for (uint32_t s = 2; s <= K; s *= 2)
        for (uint32_t h = s / 2; h >= 1; h /= 2) {
            Layer l = Blank(h, N);
            for (uint32_t i = 0; i < N; ++i)
                if ((i / h) % 2 == 0) {
                    bool up = (i / K) % 2 == 0;
                    if (((i % K) / s) % 2 == 1) up = !up;
                    l.lo[i] = 1;
                    l.dr[i] = up ? 1 : -1;
                }
            L.push_back(l);
        }
    for (uint32_t gap = K, blocks = N / K; blocks > 1;) {
        KeepSmaller(L, N, K, gap, blocks);
        gap *= 2;
        blocks /= 2;
        if (blocks > 1) MergeBlocks(L, N, K, gap, blocks);
    }
    return L;
}

// Coordinator: slots 0..n-1 hold n/K blocks, each the output of one cloud's Schedule or an ascending run of empty slots.
// Continues the local filter instead of sorting from scratch: (log2 K + 1) log2(n/K) + log2 K layers. Afterwards slots
// 0..K-1 hold the K smallest keys in ascending order; the other slots hold keys that lost a comparison.
inline std::vector<Layer> CoordinatorSchedule(uint32_t n, uint32_t K, uint32_t N) {
    if (!IsPow2(n) || !IsPow2(K) || K > n || n > N)
        throw std::runtime_error("simdtopk: CoordinatorSchedule needs powers of two K <= n <= N");
    std::vector<Layer> L;
    uint32_t           gap = K, blocks = n / K;
    MergeBlocks(L, N, K, gap, blocks);
    while (blocks > 1) {
        KeepSmaller(L, N, K, gap, blocks);
        gap *= 2;
        blocks /= 2;
        MergeBlocks(L, N, K, gap, blocks);
    }
    return L;
}

inline double KeyScale(const FHEParams& p) { return (p.distance_bound + 1) * p.key_space / 0.9; }
// Data owners and the querist multiply their integer features by this before encrypting.
inline double FeatureScale(const FHEParams& p) { return std::sqrt(p.key_space / KeyScale(p)); }

// The query of one cloud: a ciphertext holds up to simd_slots features. With P the next power of two of their number,
// slot s holds feature s mod P, or 0 if there is none; Engine::Expand turns it into one ciphertext per feature.
// Levels such a ciphertext needs: log2 P for Expand, two for the distance, and one because the first layer bootstraps the
// distances. The querist encrypts with exactly these; the full chain would make the ciphertext several times larger and
// save about two bootstrappings.
inline int QueryLevels(uint32_t features) {
    int levels = 3;
    for (uint32_t P = NextPow2(features); P > 1; P /= 2) ++levels;
    return levels;
}

// m distinct values above every key (< 0.9 plus a small dummy margin). Equal values must not be used: two empty
// slots would then give the comparator the input 0, which broke decryption at 128 bits.
inline std::vector<double> EmptySlots(uint32_t m) {
    std::vector<double> v(m, 0.91);
    for (uint32_t i = 1; i < m; ++i) v[i] = 0.91 + 0.04 * i / (m - 1);
    return v;
}

inline double F3Plain(double x) {
    const double y = x * x;
    return x * (35 + y * (-35 + y * (21 - 5 * y))) / 16;
}
// Smallest number of f3 compositions that bring an input of size x within 1e-12 of 1.
inline int IterationsFor(double x) {
    int t = 0;
    for (; 1 - x > 1e-12; ++t) x = F3Plain(x);
    return t;
}

inline void CheckParams(const FHEParams& p) {
    const double S = KeyScale(p);
    if (!IsPow2(p.simd_slots) || !IsPow2(p.key_space) || !(p.distance_bound > 0) ||
        p.distance_bound != std::floor(p.distance_bound))
        throw std::runtime_error("simdtopk: simd_slots, key_space (powers of two) or distance_bound (integer) not set");
    if (IterationsFor(1 / S) > p.simd_iterations)
        throw std::runtime_error("simdtopk: simd_iterations is too small for the minimal key gap of this data set");
}

// The homomorphic operations of one party. The CryptoContext must hold that party's evaluation keys.
class Engine {
public:
    long boots = 0;

    Engine(const CryptoContext<DCRTPoly>& context, const FHEParams& params) : cc(context), p(params), fill(p.simd_slots) {
        std::mt19937 rng(0);  // public signs; mean ~0, so bootstrapping inside sign has no common shift
        for (auto& f : fill) f = (rng() & 1u) ? 0.5 : -0.5;
    }

    // ciphertext * public vector, ciphertext + public vector
    CT MulPt(const CT& c, const std::vector<double>& v) const { return cc->EvalMult(c, cc->MakeCKKSPackedPlaintext(v)); }
    CT AddPt(const CT& c, const std::vector<double>& v) const {
        Plaintext pt = cc->MakeCKKSPackedPlaintext(v);  // EvalAdd takes a non-const reference
        return cc->EvalAdd(c, pt);
    }

    int Remaining(const CT& c) const {
        return p.mult_depth - static_cast<int>(c->GetLevel()) - (static_cast<int>(c->GetNoiseScaleDeg()) - 1);
    }

    CT Boot(const CT& c) {
        // with no level left the two-iteration bootstrapping fails inside OpenFHE ("DropLastElement")
        if (Remaining(c) < 1) throw std::runtime_error("simdtopk: a ciphertext needs one level left to be bootstrapped");
        CT r = cc->EvalBootstrap(c, 2, p.boot_precision);  // two iterations: one is not precise enough for the key gap
        ++boots;
        if (Remaining(r) < 4) throw std::runtime_error("simdtopk: too few levels after bootstrapping; raise mult_depth");
        return r;
    }

    CT F3(const CT& x) const {  // (35x - 35x^3 + 21x^5 - 5x^7) / 16, 3 levels
        CT x2 = cc->EvalMult(x, x), x4 = cc->EvalMult(x2, x2);
        CT low  = cc->EvalAdd(cc->EvalMult(x, 35.0 / 16), cc->EvalMult(cc->EvalMult(x, -35.0 / 16), x2));
        CT high = cc->EvalAdd(cc->EvalMult(x, 21.0 / 16), cc->EvalMult(cc->EvalMult(x, -5.0 / 16), x2));
        return cc->EvalAdd(low, cc->EvalMult(high, x4));
    }

    CT Sign(CT x, int iterations) {
        for (int i = 0; i < iterations; ++i) {
            if (Remaining(x) < 4) x = Boot(x);
            x = F3(x);
        }
        return x;
    }

    // `packed` holds `count` values as described at QueryLevels. Calls leaf(i, c) for i = 0..count-1 in this order, with
    // value i in every slot of c. Every step splits one ciphertext into the lower and the upper half of its period P:
    //   r = rot(c, P/2),  left = r + lower * (c - r),  right = c + r - left
    // which costs one rotation (at most P - 1 in total, all by powers of two, for which the filter has keys anyway) and
    // one level per halving. The left half goes first, so at most log2 P + 1 ciphertexts wait in memory.
    template <class Leaf>
    void Expand(const CT& packed, uint32_t count, Leaf&& leaf) const {
        struct Part {
            CT       c;
            uint32_t period, first, count;
        };
        std::vector<Part>             todo{{packed, NextPow2(count), 0, count}};
        std::map<uint32_t, Plaintext> lower;  // P -> 1 in the lower half of every P slots
        while (!todo.empty()) {
            const Part x = todo.back();
            todo.pop_back();
            if (x.period == 1) {
                leaf(x.first, x.c);
                continue;
            }
            const uint32_t half = x.period / 2;
            Plaintext&     mask = lower[x.period];
            if (!mask) {
                std::vector<double> v(p.simd_slots);
                for (uint32_t s = 0; s < p.simd_slots; ++s) v[s] = s % x.period < half ? 1.0 : 0.0;
                mask = cc->MakeCKKSPackedPlaintext(v, 1, x.c->GetLevel() + x.c->GetNoiseScaleDeg() - 1);
            }
            const CT r    = cc->EvalRotate(x.c, half);
            const CT left = cc->EvalAdd(r, cc->EvalMult(cc->EvalSub(x.c, r), mask));
            if (x.count > half)
                todo.push_back({cc->EvalSub(cc->EvalAdd(x.c, r), left), half, x.first + half, x.count - half});
            todo.push_back({left, half, x.first, std::min(x.count, half)});
        }
    }

    void Step(CT& D, std::vector<CT>& Y, const Layer& l) {
        const uint32_t      N = p.simd_slots;
        const int32_t       h = l.h;
        std::vector<double> filler(N), half(N), halfdr(N);
        for (uint32_t i = 0; i < N; ++i) {
            filler[i] = fill[i] * (1 - l.lo[i]);
            half[i]   = 0.5 * l.lo[i];
            halfdr[i] = half[i] * l.dr[i];
        }
        std::vector<CT*> V{&D};
        for (auto& y : Y) V.push_back(&y);

        int             lowest = p.mult_depth;
        std::vector<CT> diff;
        for (CT* v : V) {
            if (Remaining(*v) < 3) *v = Boot(*v);
            lowest = std::min(lowest, Remaining(*v));
            diff.push_back(cc->EvalSub(*v, cc->EvalRotate(*v, h)));
        }
        CT g = Sign(AddPt(MulPt(diff[0], l.lo), filler), p.simd_iterations);
        // Refresh the swap bit instead of D and the labels; the extra f3 removes the bootstrapping error near +-1.
        if (Remaining(g) <= lowest) g = F3(Boot(g));
        CT w = AddPt(MulPt(g, halfdr), half);
        for (size_t i = 0; i < V.size(); ++i) {
            CT t  = cc->EvalMult(diff[i], w);
            *V[i] = cc->EvalAdd(cc->EvalSub(*V[i], t), cc->EvalRotate(t, -h));
        }
    }

private:
    CryptoContext<DCRTPoly> cc;
    FHEParams               p;
    std::vector<double>     fill;
};
}  // namespace simdtopk
