// exp/packed_filter.cpp
// Local ObliviousFilter prototype: slot-packed encrypted Bitonic sort of one cloud's shard, keep the first K_cap.
// Input emulation: per-record ciphertexts exactly as Cloud::InnerProduct leaves them (score = ||x||^2 - 2<x,q>
// replicated in every slot; one-hot label in slots 0..C-1); the distance stage is validated separately.
// Metrics per query (decrypted, compared with the plaintext kNN of the same records):
//   topk_dist_err   max |decrypted D[p] - p-th smallest normalised score|, p < k
//   kcap_contains   every true top-k record has a kept slot within `tol` in distance     (no wrongful pruning)
//   vote_agree      majority label of the first k kept slots equals the plaintext kNN majority label
//   vote_l1         L1 distance between the soft vote vector and the plaintext vote vector
//   label_mass_err  |sum of all label mass after sort - N|  (soft swaps conserve mass exactly)
// Usage: packed_filter --data digits.csv --n 64 --queries 3 --kcap 16 --k 5 [--ring 32768] [--after 26]
//                      [--design cmp|sign] [--threads 16] [--tol 0.02] [--classes 10] [--seed 1]
#include "packed_sort.h"
#include "sign_cmp.h"
#include "sign_stages.h"

#include <chrono>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace lbcrypto;
using Clock = std::chrono::steady_clock;
using onehot::CT;

struct Opt {
    std::string data = "digits.csv", design = "cmp", tag = "run";
    uint32_t n = 64, queries = 3, kcap = 16, k = 5, ring = 32768, after = 26, threads = 16, C = 10, seed = 1;
    double tol = 0.02;
};

static Opt Parse(int argc, char** argv) {
    Opt o;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto need = [&]() -> std::string {
            if (i + 1 >= argc) { std::cerr << "missing value for " << a << std::endl; std::exit(2); }
            return argv[++i];
        };
        if (a == "--data") o.data = need();
        else if (a == "--design") o.design = need();
        else if (a == "--tag") o.tag = need();
        else if (a == "--n") o.n = std::stoul(need());
        else if (a == "--queries") o.queries = std::stoul(need());
        else if (a == "--kcap") o.kcap = std::stoul(need());
        else if (a == "--k") o.k = std::stoul(need());
        else if (a == "--ring") o.ring = std::stoul(need());
        else if (a == "--after") o.after = std::stoul(need());
        else if (a == "--threads") o.threads = std::stoul(need());
        else if (a == "--classes") o.C = std::stoul(need());
        else if (a == "--seed") o.seed = std::stoul(need());
        else if (a == "--tol") o.tol = std::stod(need());
        else { std::cerr << "unknown arg " << a << std::endl; std::exit(2); }
    }
    return o;
}

int main(int argc, char** argv) {
    Opt o = Parse(argc, argv);
#ifdef _OPENMP
    omp_set_num_threads((int)o.threads);
#endif
    // ---- data ----
    std::vector<int> lab;
    std::vector<std::vector<double>> X;
    {
        std::ifstream f(o.data);
        std::string line;
        while (std::getline(f, line)) {
            std::stringstream ss(line);
            std::string tok;
            std::getline(ss, tok, ',');
            lab.push_back(std::stoi(tok));
            std::vector<double> x;
            while (std::getline(ss, tok, ',')) x.push_back(std::stod(tok));
            X.push_back(x);
        }
    }
    if (X.size() < o.n + o.queries) { std::cerr << "not enough rows" << std::endl; return 2; }
    const uint32_t n = o.n, C = o.C;
    uint32_t W = 1;
    while (W < n) W <<= 1;
    packed::Layout L;
    L.W = W; L.C = C;
    L.slots = 1;
    while (L.slots < W * C) L.slots <<= 1;
    if (L.slots > o.ring / 2) { std::cerr << "need ring >= " << 2 * L.slots << std::endl; return 2; }

    const auto& st = (o.design == "sign") ? kSignStages : kCmpStages;
    const uint32_t need = packed::StageLevels(st) + 2;
    if (o.after < need) { std::cerr << "--after too small: need >= " << need << std::endl; return 2; }

    // ---- context with bootstrapping ----
    CCParams<CryptoContextCKKSRNS> p;
    p.SetSecretKeyDist(UNIFORM_TERNARY);
    p.SetSecurityLevel(HEStd_NotSet);
    p.SetRingDim(o.ring);
    p.SetScalingModSize(59);
    p.SetFirstModSize(60);
    p.SetScalingTechnique(FLEXIBLEAUTO);
    p.SetKeySwitchTechnique(HYBRID);
    std::vector<uint32_t> budget = {4, 4}, bsgs = {0, 0};
    const uint32_t depth = o.after + FHECKKSRNS::GetBootstrapDepth(budget, UNIFORM_TERNARY);
    p.SetMultiplicativeDepth(depth);
    auto t0 = Clock::now();
    auto cc = GenCryptoContext(p);
    cc->Enable(PKE); cc->Enable(KEYSWITCH); cc->Enable(LEVELEDSHE); cc->Enable(ADVANCEDSHE); cc->Enable(FHE);
    cc->EvalBootstrapSetup(budget, bsgs, L.slots);
    auto kp = cc->KeyGen();
    cc->EvalMultKeyGen(kp.secretKey);
    cc->EvalBootstrapKeyGen(kp.secretKey, L.slots);
    {
        auto r = packed::RotationsNeeded(L);
        auto r2 = packed::PackRotations(L, n);
        r.insert(r.end(), r2.begin(), r2.end());
        cc->EvalAtIndexKeyGen(kp.secretKey, r);
    }
    auto setup_s = std::chrono::duration<double>(Clock::now() - t0).count();

    const uint32_t enc_level = depth - 4;
    auto enc = [&](const std::vector<double>& v) {
        return cc->Encrypt(kp.publicKey, cc->MakeCKKSPackedPlaintext(v, 1, enc_level, nullptr, L.slots));
    };
    auto dec = [&](const CT& c) {
        Plaintext r;
        cc->Decrypt(kp.secretKey, c, &r);
        r->SetLength(L.slots);
        return r->GetRealPackedValue();
    };

    // ---- score range from the data (public bound in a real deployment) ----
    auto score = [&](uint32_t i, uint32_t q) {
        double nn = 0, ip = 0;
        for (size_t t = 0; t < X[i].size(); ++t) { nn += X[i][t] * X[i][t]; ip += X[i][t] * X[q][t]; }
        return nn - 2 * ip;
    };
    double lo = 1e18, hi = -1e18;
    for (uint32_t q = 0; q < o.queries; ++q)
        for (uint32_t i = 0; i < n; ++i) {
            double s = score(i, n + q);
            lo = std::min(lo, s); hi = std::max(hi, s);
        }
    const double range = 1.02 * (hi - lo);     // normalised scores land in [0, 0.98]; padding is 1.0

    std::cout << "### packed_filter tag=" << o.tag << " n=" << n << " W=" << W << " C=" << C << " slots=" << L.slots
              << " kcap=" << o.kcap << " k=" << o.k << " ring=" << o.ring << " depth=" << depth << " after=" << o.after
              << " design=" << o.design << " levels_per_stage=" << packed::StageLevels(st) << " stages="
              << packed::NumStages(W) << std::endl;
    std::cout << "setup_s," << setup_s << std::endl;

    long boots = 0;
    auto refresh = [&](CT& D, CT& Y) {
        const uint32_t lvl = std::max(D->GetLevel(), Y->GetLevel());
        if (depth - lvl < need) {
            D = cc->EvalBootstrap(D);
            Y = cc->EvalBootstrap(Y);
            boots += 2;
        }
    };

    double sum_pack = 0, sum_sort = 0;
    uint32_t cnt_contains = 0, cnt_vote = 0, nq = 0;
    double max_err = 0, max_vote_l1 = 0, max_mass = 0, max_inv = 0;
    for (uint32_t qi = 0; qi < o.queries; ++qi) {
        const uint32_t q = n + qi;
        std::vector<CT> d(n), y(n);
        std::vector<double> dn(n);
        for (uint32_t i = 0; i < n; ++i) {
            double s = score(i, q);
            dn[i] = (s - lo) / range;
            d[i] = enc(std::vector<double>(L.slots, s));
            std::vector<double> oh(L.slots, 0.0);
            oh[lab[i]] = 1.0;
            y[i] = enc(oh);
        }
        auto t1 = Clock::now();
        CT D, Y;
        packed::Pack(cc, L, d, y, lo, range, D, Y);
        auto t2 = Clock::now();
        const long b0 = boots;
        long stages = packed::Sort(cc, L, D, Y, st, refresh);
        auto t3 = Clock::now();
        const double tp = std::chrono::duration<double>(t2 - t1).count();
        const double ts = std::chrono::duration<double>(t3 - t2).count();
        sum_pack += tp; sum_sort += ts;

        auto vd = dec(D), vy = dec(Y);
        std::vector<uint32_t> ord(n);
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) { return dn[a] < dn[b]; });
        double err = 0;
        for (uint32_t pp = 0; pp < o.k; ++pp) err = std::max(err, std::abs(vd[pp * C] - dn[ord[pp]]));
        bool contains = true;
        for (uint32_t pp = 0; pp < o.k; ++pp) {
            bool found = false;
            for (uint32_t r = 0; r < std::min(o.kcap, W); ++r)
                if (std::abs(vd[r * C] - dn[ord[pp]]) <= o.tol) { found = true; break; }
            contains = contains && found;
        }
        std::vector<double> vote(C, 0.0), tv(C, 0.0);
        for (uint32_t pp = 0; pp < o.k; ++pp)
            for (uint32_t c = 0; c < C; ++c) vote[c] += vy[pp * C + c];
        for (uint32_t pp = 0; pp < o.k; ++pp) tv[lab[ord[pp]]] += 1.0;
        double l1 = 0;
        for (uint32_t c = 0; c < C; ++c) l1 += std::abs(vote[c] - tv[c]);
        const int am = (int)(std::max_element(vote.begin(), vote.end()) - vote.begin());
        const int tm = (int)(std::max_element(tv.begin(), tv.end()) - tv.begin());
        // a plaintext vote tie has no defined winner (no fixed tie-break in the circuit): count it as agreeing
        // when the soft winner is one of the tied classes
        const bool tie = std::count(tv.begin(), tv.end(), tv[tm]) > 1;
        const bool agree = tie ? (tv[am] == tv[tm]) : (am == tm);
        double mass = 0;
        for (uint32_t s = 0; s < W * C; ++s) mass += vy[s];
        double inv = 0;
        for (uint32_t pp = 0; pp + 1 < std::min(o.kcap, W); ++pp) inv = std::max(inv, vd[pp * C] - vd[(pp + 1) * C]);

        ++nq;
        cnt_contains += contains;
        cnt_vote += agree;
        max_err = std::max(max_err, err);
        max_vote_l1 = std::max(max_vote_l1, l1);
        max_mass = std::max(max_mass, std::abs(mass - n));
        max_inv = std::max(max_inv, inv);
        std::cout << "query," << qi << ",pack_s," << tp << ",sort_s," << ts << ",stages," << stages << ",boots,"
                  << (boots - b0) << ",topk_dist_err," << err << ",kcap_contains," << contains << ",vote_agree,"
                  << agree << ",vote_l1," << l1 << ",mass_err," << std::abs(mass - n) << ",max_inversion," << inv
                  << ",final_level," << D->GetLevel() << std::endl;
    }
    std::cout << "summary,queries," << nq << ",mean_pack_s," << sum_pack / nq << ",mean_sort_s," << sum_sort / nq
              << ",mean_stage_s," << sum_sort / nq / packed::NumStages(W) << ",kcap_contains_pct,"
              << 100.0 * cnt_contains / nq << ",vote_agree_pct," << 100.0 * cnt_vote / nq << ",max_topk_dist_err,"
              << max_err << ",max_vote_l1," << max_vote_l1 << ",max_mass_err," << max_mass << ",max_inversion,"
              << max_inv << std::endl;
    return 0;
}
