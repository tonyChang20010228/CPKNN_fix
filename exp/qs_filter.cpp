// exp/qs_filter.cpp
// Harness for the encrypted pivot Quick-Select ObliviousFilter (exp/qs_filter.h).
// Per-record input ciphertexts emulate Cloud::InnerProduct output: raw score s=||x||^2-2<x,q> replicated in every
// slot (fresh, level 0), one-hot label in slots 0..C-1. Normalisation (s-lo)/range is done homomorphically (1 level).
// Reported per query:
//   mask:    max |m_j - m*_j| over unambiguous records, #ambiguous records, level of m, pass1/pass2 time
//            (m* = plaintext interval form with the same pivots, exact comparisons; "ambiguous" = within the
//             comparator gap of a pivot value with c_t=1, or above a pivot whose count test is unresolved)
//   compact: kcap_contains (every true top-k record has a kept slot within tol in distance AND label),
//            n_placed (sum of filled slots), label_mass_err, time and time per equality evaluation
// Usage: qs_filter --data digits.csv --n 32 --queries 3 --T 16 --Kt 8 --kcap 16 --k 5 [--compact 1]
//        [--ring 16384] [--scale 50] [--sharpen 2] [--dd cmp|sign] [--dc cmp|sign] [--de eq|cmp] [--threads 16]
#include "qs_filter.h"
#include "sign_cmp.h"
#include "sign_stages.h"
#include "sign_eq.h"

#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>

using namespace lbcrypto;
using onehot::CT;

struct Opt {
    std::string data = "digits.csv", dd = "cmp", dc = "sign", de = "eq";
    uint32_t n = 32, queries = 3, T = 16, Kt = 8, kcap = 16, k = 5, ring = 16384, scale = 50, sharpen = 2,
             threads = 16, C = 10, compact = 0, seed = 1, esq = 2, debug = 0;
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
        auto u = [&]() { return (uint32_t)std::stoul(need()); };
        if (a == "--data") o.data = need();
        else if (a == "--dd") o.dd = need();
        else if (a == "--dc") o.dc = need();
        else if (a == "--de") o.de = need();
        else if (a == "--n") o.n = u();
        else if (a == "--queries") o.queries = u();
        else if (a == "--T") o.T = u();
        else if (a == "--Kt") o.Kt = u();
        else if (a == "--kcap") o.kcap = u();
        else if (a == "--k") o.k = u();
        else if (a == "--ring") o.ring = u();
        else if (a == "--scale") o.scale = u();
        else if (a == "--sharpen") o.sharpen = u();
        else if (a == "--threads") o.threads = u();
        else if (a == "--classes") o.C = u();
        else if (a == "--compact") o.compact = u();
        else if (a == "--esq") o.esq = u();
        else if (a == "--debug") o.debug = u();
        else if (a == "--seed") o.seed = u();
        else if (a == "--tol") o.tol = std::stod(need());
        else { std::cerr << "unknown arg " << a << std::endl; std::exit(2); }
    }
    return o;
}

static const qs::Stages& Pick(const std::string& n) {
    if (n == "cmp") return kCmpStages;
    if (n == "sign") return kSignStages;
    if (n == "eq") return kEqStages;
    std::cerr << "unknown design " << n << std::endl;
    std::exit(2);
}
static double GapOf(const std::string& n) { return n == "cmp" ? kCmpGap : n == "sign" ? kSignGap : kEqGap; }

int main(int argc, char** argv) {
    Opt o = Parse(argc, argv);
#ifdef _OPENMP
    omp_set_num_threads((int)o.threads);
#endif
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
    const uint32_t N = o.n, C = o.C;
    if (X.size() < N + o.queries) { std::cerr << "not enough rows" << std::endl; return 2; }

    const qs::Stages& sd = Pick(o.dd);
    const qs::Stages& sc = Pick(o.dc);
    const qs::Stages& se = Pick(o.de);
    const double gap_d = GapOf(o.dd), gap_c = GapOf(o.dc), gap_e = GapOf(o.de);
    qs::Params P;
    P.T = o.T; P.K_t = o.Kt; P.sharpen = o.sharpen; P.seed = o.seed; P.Ns = (double)N;
    P.sd = &sd; P.sc = &sc;
    const uint32_t lv_in = 1;                                    // normalisation of the raw score
    const uint32_t lv_mask = lv_in + qs::MaskLevels(P);
    const uint32_t lv_all = lv_mask + (o.compact ? qs::CompactLevels(se, o.esq) : 0);
    const uint32_t depth = lv_all + 2;

    CCParams<CryptoContextCKKSRNS> p;
    p.SetSecretKeyDist(UNIFORM_TERNARY);
    p.SetSecurityLevel(HEStd_NotSet);
    p.SetRingDim(o.ring);
    p.SetScalingModSize(o.scale);
    p.SetFirstModSize(60);
    p.SetScalingTechnique(FLEXIBLEAUTO);
    p.SetKeySwitchTechnique(HYBRID);
    p.SetMultiplicativeDepth(depth);
    auto cc = GenCryptoContext(p);
    cc->Enable(PKE); cc->Enable(KEYSWITCH); cc->Enable(LEVELEDSHE); cc->Enable(ADVANCEDSHE);
    auto kp = cc->KeyGen();
    cc->EvalMultKeyGen(kp.secretKey);
    const uint32_t S = 16;
    auto enc = [&](const std::vector<double>& v) {
        return cc->Encrypt(kp.publicKey, cc->MakeCKKSPackedPlaintext(v, 1, 0, nullptr, S));
    };
    auto dec = [&](const CT& c) {
        Plaintext r;
        cc->Decrypt(kp.secretKey, c, &r);
        r->SetLength(S);
        return r->GetRealPackedValue();
    };
    auto score = [&](uint32_t i, uint32_t q) {
        double nn = 0, ip = 0;
        for (size_t t = 0; t < X[i].size(); ++t) { nn += X[i][t] * X[i][t]; ip += X[i][t] * X[q][t]; }
        return nn - 2 * ip;
    };
    double lo = 1e18, hi_s = -1e18;
    for (uint32_t q = 0; q < o.queries; ++q)
        for (uint32_t i = 0; i < N; ++i) { double s = score(i, N + q); lo = std::min(lo, s); hi_s = std::max(hi_s, s); }
    const double range = 1.02 * (hi_s - lo);

    std::cout << "### qs_filter n=" << N << " T=" << o.T << " Kt=" << o.Kt << " kcap=" << o.kcap << " k=" << o.k
              << " ring=" << o.ring << " scale=" << o.scale << " depth=" << depth << " sharpen=" << o.sharpen
              << " dd=" << o.dd << " dc=" << o.dc << " de=" << o.de << " compact=" << o.compact
              << " levels_mask=" << lv_mask << " levels_total=" << lv_all << std::endl;
    if (o.compact && 1.0 / N < gap_e) std::cout << "WARNING: 1/N < equality gap, selectors may fail" << std::endl;

    double max_err_all = 0, sum_p1 = 0, sum_p2 = 0, sum_cmp = 0, max_mass = 0;
    uint32_t nq = 0, cont_ok = 0, cont_plain_ok = 0;
    for (uint32_t qi = 0; qi < o.queries; ++qi) {
        const uint32_t q = N + qi;
        std::vector<double> dn(N);
        std::vector<CT> d(N), y(N);
        for (uint32_t i = 0; i < N; ++i) {
            double s = score(i, q);
            dn[i] = (s - lo) / range;
            CT raw = enc(std::vector<double>(S, s));
            d[i] = cc->EvalAdd(cc->EvalMult(raw, 1.0 / range), -lo / range);
            std::vector<double> oh(S, 0.0);
            oh[lab[i]] = 1.0;
            y[i] = enc(oh);
        }
        qs::MaskResult M = qs::Mask(cc, d, P);

        // ---- plaintext reference (exact comparisons, same pivots) ----
        double hi = 1e18;
        std::vector<bool> cstar(P.T), unres(P.T);
        for (uint32_t t = 0; t < P.T; ++t) {
            const double v = dn[M.piv[t]];
            int B = 0;
            for (uint32_t j = 0; j < N; ++j) B += dn[j] < v;
            cstar[t] = B >= (int)o.Kt;
            unres[t] = std::abs(B - ((double)o.Kt - 0.5)) < gap_c * N;
            if (cstar[t]) hi = std::min(hi, v);
        }
        std::vector<double> mstar(N);
        std::vector<bool> amb(N, false);
        for (uint32_t j = 0; j < N; ++j) {
            mstar[j] = dn[j] < hi ? 1.0 : 0.0;
            for (uint32_t t = 0; t < P.T; ++t) {
                const double v = dn[M.piv[t]];
                if (cstar[t] && std::abs(dn[j] - v) < gap_d) amb[j] = true;
                if (unres[t] && dn[j] >= v - gap_d) amb[j] = true;
            }
        }
        double err = 0;
        uint32_t namb = 0, nkept = 0;
        for (uint32_t j = 0; j < N; ++j) {
            double mj = dec(M.m[j])[0];
            if (o.debug) std::cout << "dbg,j," << j << ",m," << mj << ",mstar," << mstar[j] << ",amb," << (int)amb[j] << ",dn," << dn[j] << std::endl;
            nkept += mstar[j] > 0.5;
            if (amb[j]) { ++namb; continue; }
            err = std::max(err, std::abs(mj - mstar[j]));
        }
        std::vector<uint32_t> ord(N);
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) { return dn[a] < dn[b]; });
        bool plain_ok = true;                       // true top-k inside {m* = 1} before truncation
        for (uint32_t pp = 0; pp < std::min(o.k, N); ++pp) plain_ok = plain_ok && mstar[ord[pp]] > 0.5;
        cont_plain_ok += plain_ok;
        max_err_all = std::max(max_err_all, err);
        sum_p1 += M.t_pass1; sum_p2 += M.t_pass2;

        std::cout << "query," << qi << ",pass1_s," << M.t_pass1 << ",pass2_s," << M.t_pass2 << ",level_m,"
                  << M.m[0]->GetLevel() << ",level_c," << M.c[0]->GetLevel() << ",kept_plain," << nkept
                  << ",ambiguous," << namb << ",max_mask_err_unamb," << err << ",plain_topk_in_mask," << plain_ok;

        if (o.compact) {
            qs::CompactResult R = qs::Compact(cc, d, y, o.esq, M.m, o.kcap, (double)N, se);
            std::vector<double> od(o.kcap);
            std::vector<std::vector<double>> oy(o.kcap);
            double mass = 0, placed = 0;
            for (uint32_t r = 0; r < o.kcap; ++r) {
                od[r] = dec(R.D[r])[0];
                oy[r] = dec(R.Y[r]);
                for (uint32_t c = 0; c < C; ++c) mass += oy[r][c];
                placed += (od[r] < 0.99);
            }
            bool contains = true;
            for (uint32_t pp = 0; pp < std::min(o.k, N); ++pp) {
                bool found = false;
                for (uint32_t r = 0; r < o.kcap; ++r)
                    if (std::abs(od[r] - dn[ord[pp]]) <= o.tol && oy[r][lab[ord[pp]]] > 0.5) { found = true; break; }
                contains = contains && found;
            }
            cont_ok += contains;
            const double mass_err = std::abs(mass - std::min<double>(nkept, o.kcap));
            max_mass = std::max(max_mass, mass_err);
            sum_cmp += R.t_compact;
            std::cout << ",compact_s," << R.t_compact << ",per_eq_s," << R.t_compact / ((double)N * o.kcap)
                      << ",level_idx," << R.level_idx << ",level_out," << R.D[0]->GetLevel() << ",placed," << placed
                      << ",kcap_contains," << contains << ",label_mass_err," << mass_err;
        }
        std::cout << std::endl;
        ++nq;
    }
    std::cout << "summary,queries," << nq << ",mean_pass1_s," << sum_p1 / nq << ",mean_pass2_s," << sum_p2 / nq
              << ",max_mask_err_unamb," << max_err_all << ",plain_topk_in_mask_pct," << 100.0 * cont_plain_ok / nq;
    if (o.compact)
        std::cout << ",mean_compact_s," << sum_cmp / nq << ",kcap_contains_pct," << 100.0 * cont_ok / nq
                  << ",max_label_mass_err," << max_mass;
    std::cout << std::endl;
    return 0;
}
