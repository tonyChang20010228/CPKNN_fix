// exp/repro_ch7.cpp
// Measurement harness for thesis Chapter 7, running the CP-kNN roles in src/.
// Modes (argv[1]):
//   unit   : unit costs (ip, ApproxLT, CompareSwap, ReEncrypt, ciphertext size) and level consumption
//   dist   : distance-level numerical error (decrypted slot 0 / slot 7 vs plaintext ||x||^2 - 2<x,q>)
//   e2e    : end-to-end pipeline for given N per cloud, M clouds, Q queries; decision agreement
// Common options: --data csv --n N --clouds M --queries Q --kout K --tau_inv X --ring R --scale S --depth L --trials T
// Encoding (documented assumption): records/queries are zero-padded to 1024 slots and tiled 8x over the
// 8192 slots (period 1024), norms are replicated in all slots, labels one-hot in slots 0..C-1.
// This is the layout under which HEAD's rotation keys (1..512) can give a scalar replicated in every slot.
#include "openfhe.h"
#include "ciphertext-ser.h"
#include "cryptocontext-ser.h"
#include "key/key-ser.h"
#include "scheme/ckksrns/ckksrns-ser.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

// CompareSwap/BitonicTopK are private. To measure them on their own, expose them
// for this translation unit only (all library/std headers are already included above).
#define private public
#define protected public
#include "../include/CloudEntities.h"
#include "../include/KeyManager.h"
#include "../include/Querist.h"
#undef private
#undef protected
#include "onehot_argmax.h"
#include "bitonic_fixed.h"
#include "sign_stages.h"
#include "sign_cmp.h"

using Clock = std::chrono::steady_clock;
static double secs(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

struct Opt {
    std::string mode = "unit", data = "digits.csv";
    int n = 20, clouds = 2, queries = 1, kout = 2048, trials = 100, k = 5, C = 10;
    double tau_inv = 1.0;
    int ring = 16384, scale = 50, depth = 21;
    std::string tag = "";
    double lo = 1e300, hi = -1e300;  // public score range used to normalise distances into [0,1] (auto if unset)
};

static Opt parse(int argc, char** argv) {
    Opt o;
    if (argc > 1) o.mode = argv[1];
    for (int i = 2; i + 1 < argc; i += 2) {
        std::string k = argv[i], v = argv[i + 1];
        if (k == "--data") o.data = v;
        else if (k == "--n") o.n = std::stoi(v);
        else if (k == "--clouds") o.clouds = std::stoi(v);
        else if (k == "--queries") o.queries = std::stoi(v);
        else if (k == "--kout") o.kout = std::stoi(v);
        else if (k == "--tau_inv") o.tau_inv = std::stod(v);
        else if (k == "--ring") o.ring = std::stoi(v);
        else if (k == "--scale") o.scale = std::stoi(v);
        else if (k == "--depth") o.depth = std::stoi(v);
        else if (k == "--trials") o.trials = std::stoi(v);
        else if (k == "--tag") o.tag = v;
        else if (k == "--lo") o.lo = std::stod(v);
        else if (k == "--hi") o.hi = std::stod(v);
        else if (k == "--k") o.k = std::stoi(v);
        else if (k == "--classes") o.C = std::stoi(v);
        else if (k.rfind("--", 0) == 0 && k != "--data") { std::cerr << "unknown option " << k << "\n"; std::exit(2); }
    }
    return o;
}

struct Data {
    std::vector<std::vector<double>> X;
    std::vector<int> y;
};

static Data load(const std::string& path) {
    Data d;
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::string line;
    while (std::getline(f, line)) {
        std::stringstream ss(line);
        std::string tok;
        std::getline(ss, tok, ',');
        d.y.push_back(std::stoi(tok));
        std::vector<double> x;
        while (std::getline(ss, tok, ',')) x.push_back(std::stod(tok));
        d.X.push_back(x);
    }
    return d;
}

static const int PERIOD = 1024;

static std::vector<double> tile(const std::vector<double>& v, int slots) {
    std::vector<double> out(slots, 0.0);
    for (int s = 0; s < slots; ++s) {
        int j = s % PERIOD;
        if (j < (int)v.size()) out[s] = v[j];
    }
    return out;
}

static double sqnorm(const std::vector<double>& x) {
    double s = 0;
    for (double v : x) s += v * v;
    return s;
}
static double dot(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

// Subclasses only to reach protected members; no logic is changed.
class TestCloud : public DataCloud {
public:
    using DataCloud::DataCloud;
    Ciphertext<DCRTPoly> ip(const Ciphertext<DCRTPoly>& x, const Ciphertext<DCRTPoly>& q) {
        std::vector<int> rot;
        for (usint i = 1; i < 1024; i *= 2) rot.push_back(i);  // same as HEAD performLocalkNN
        return InnerProduct(x, q, rot);
    }
    Ciphertext<DCRTPoly> lt(const Ciphertext<DCRTPoly>& a, const Ciphertext<DCRTPoly>& b) { return ApproxLT(a, b); }
    std::vector<EncryptedRecord> qs(const std::vector<EncryptedRecord>& r, int k) { return HomomorphicQuickSelect(r, k); }
    CryptoContext<DCRTPoly> ctx() { return cc; }
};

class TestCoord : public Coordinator {
public:
    using Coordinator::Coordinator;
    EncryptedRecord cswap(const EncryptedRecord& a, const EncryptedRecord& b) { return CompareSwap(a, b).first; }
    Ciphertext<DCRTPoly> lt2(const Ciphertext<DCRTPoly>& a, const Ciphertext<DCRTPoly>& b) { return ApproxLT(a, b); }
};

static size_t ctBytes(const Ciphertext<DCRTPoly>& ct) {
    std::stringstream ss;
    Serial::Serialize(ct, ss, SerType::BINARY);
    return ss.str().size();
}

struct World {
    FHEParams params;
    std::unique_ptr<KeyManager> km;
    CryptoContext<DCRTPoly> cc;
    std::vector<std::string> cloud_ids;
    std::string coord = "Coordinator", quer = "Querist";
    int slots = 0;
};

static std::vector<double> decrypt(World& w, const std::string& id, const Ciphertext<DCRTPoly>& ct) {
    Plaintext pt;
    w.cc->Decrypt(w.km->getEntityKeys(id).sk, ct, &pt);
    return pt->GetRealPackedValue();
}

int main(int argc, char** argv) {
    try {
        Opt o = parse(argc, argv);
        World w;
        w.params.ring_dim = o.ring;
        w.params.scale_bits = o.scale;
        w.params.mult_depth = o.depth;
        w.params.tau_inv = o.tau_inv;
        w.params.tau = 1.0 / o.tau_inv;
        w.params.k_nearest = o.k;
        w.params.k_out_local = o.kout;
        w.params.num_classes = o.C;
        for (int i = 0; i < o.clouds; ++i) w.cloud_ids.push_back("Cloud" + std::to_string(i));

        Data data = load(o.data);
        std::cerr << "loaded " << data.X.size() << " rows\n";
        if (o.lo > o.hi) {  // public score range: min/max of ||x||^2 - 2<x,q> over all (record, query) pairs, 1% margin
            double lo = 1e300, hi = -1e300;
            for (size_t a = 0; a < data.X.size(); a += 3)
                for (size_t b = 0; b < data.X.size(); b += 3) {
                    double s = sqnorm(data.X[a]) - 2 * dot(data.X[a], data.X[b]);
                    lo = std::min(lo, s);
                    hi = std::max(hi, s);
                }
            double m = 0.01 * (hi - lo);
            o.lo = lo - m;
            o.hi = hi + m;
            std::cerr << "score range [" << o.lo << "," << o.hi << "]\n";
        }

        w.params.score_lo = o.lo;
        w.params.score_hi = o.hi;

        auto t0 = Clock::now();
        w.km = std::make_unique<KeyManager>(w.params);
        w.cc = w.km->getContext();
        w.slots = w.cc->GetRingDimension() / 2;
        w.km->generateSingleKeyPair(w.quer, false);
        w.km->generateSingleKeyPair(w.coord, true);
        for (auto& id : w.cloud_ids) w.km->generateSingleKeyPair(id, true);
        ReEncryptionKey rk_final = w.km->generateReKey(w.coord, w.quer);
        std::cerr << "keygen s=" << secs(t0, Clock::now()) << "\n";

        Querist querist(w.cc, w.km->getEntityKeys(w.quer));
        TestCoord coordinator(w.cc, w.params, w.km->getPublicKey(w.coord), w.coord);
        coordinator.registerFinalReKey(w.quer, rk_final);
        w.km->generateArgMaxKeys(w.coord);

        // ---- build clouds: disjoint record ranges; queries taken from the tail ----
        int N = o.n;
        std::vector<TestCloud> clouds;
        std::vector<std::vector<int>> owned(o.clouds);
        auto enc = [&](const std::string& id, const std::vector<double>& v) {
            Plaintext p = w.cc->MakeCKKSPackedPlaintext(v);
            return w.cc->Encrypt(w.km->getPublicKey(id), p);
        };
        clouds.reserve(o.clouds);
        for (int c = 0; c < o.clouds; ++c) {
            const std::string& id = w.cloud_ids[c];
            clouds.emplace_back(w.cc, w.params, w.km->getPublicKey(id), id);
            ReEncryptionKey rk = w.km->generateReKey(id, w.coord);
            clouds.back().registerReKey(w.coord, rk);
            std::vector<EncryptedRecord> recs;
            std::vector<Ciphertext<DCRTPoly>> norms;
            for (int j = 0; j < N; ++j) {
                int r = c * N + j;
                owned[c].push_back(r);
                std::vector<double> onehot(w.slots, 0.0);
                onehot[data.y[r]] = 1.0;
                recs.push_back({enc(id, tile(data.X[r], w.slots)), enc(id, onehot)});
                norms.push_back(enc(id, std::vector<double>(w.slots, sqnorm(data.X[r]))));
            }
            clouds.back().loadEncryptedData(recs, norms);
        }
        std::cerr << "data encrypted, s=" << secs(t0, Clock::now()) << "\n";
        int qbase = data.X.size() - 1;  // queries from the tail of the (shuffled) table

        auto mkQuery = [&](int qi, const std::string& id) {
            return querist.encryptQuery(tile(data.X[qbase - qi], w.slots), w.km->getPublicKey(id));
        };

        std::string P = "mode,tag,ring,scale,depth,tau_inv,N,M,kout";
        std::string pre = o.mode + "," + o.tag + "," + std::to_string(o.ring) + "," + std::to_string(o.scale) + "," +
                          std::to_string(o.depth) + "," + std::to_string(o.tau_inv) + "," + std::to_string(N) + "," +
                          std::to_string(o.clouds) + "," + std::to_string(o.kout);
        std::cout << P << ",metric,value\n";
        auto emit = [&](const std::string& m, double v) { std::cout << pre << "," << m << "," << v << "\n" << std::flush; };

        if (o.mode == "pre") {
            // Encrypt -> PRE(cloud0 -> coordinator) -> Decrypt, `trials` times (thesis Sec. 7.1 claims 0 failures in 100)
            ReEncryptionKey rk = w.km->generateReKey(w.cloud_ids[0], w.coord);
            int fail = 0;
            double max_err = 0, control_err = 0;
            for (int t = 0; t < o.trials; ++t) {
                std::vector<double> v(w.slots);
                for (int s = 0; s < w.slots; ++s) v[s] = ((s * 37 + t * 11) % 1000) / 1000.0;
                auto ct = enc(w.cloud_ids[0], v);
                // tag "lrK": drop K levels (leave fewer RNS towers) before PRE, to test noise vs tower count
                size_t lr = o.tag.find("lr");
                if (lr != std::string::npos) ct = w.cc->LevelReduce(ct, nullptr, std::stoi(o.tag.substr(lr + 2)));
                try {
                    // tag containing "pk" => pass the destination public key (HRA-style re-randomisation)
                    auto re = (o.tag.find("pk") != std::string::npos)
                                  ? w.cc->ReEncrypt(ct, rk, w.km->getPublicKey(w.coord))
                                  : w.cc->ReEncrypt(ct, rk);
                    auto dv = decrypt(w, w.coord, re);
                    // control: plain decryption of the same ciphertext under the cloud's own key (no PRE)
                    auto dc = decrypt(w, w.cloud_ids[0], ct);
                    double ec = 0;
                    for (int s = 0; s < w.slots; ++s) ec = std::max(ec, std::abs(dc[s] - v[s]));
                    control_err = std::max(control_err, ec);
                    double e = 0;
                    bool nonfinite = false;
                    for (int s = 0; s < w.slots; ++s) {
                        double d = std::abs(dv[s] - v[s]);
                        if (!std::isfinite(d)) { nonfinite = true; break; }
                        e = std::max(e, d);
                    }
                    if (nonfinite || e > 1e-3) {
                        if (fail == 0) std::cout << "# first bad run: nonfinite=" << nonfinite << " max_err=" << e << "\n";
                        ++fail;
                    } else {
                        max_err = std::max(max_err, e);
                    }
                    if (t == 0)
                        std::cout << "# sample dec[0..3]=" << dv[0] << "," << dv[1] << "," << dv[2] << "," << dv[3]
                                  << " truth=" << v[0] << "," << v[1] << "," << v[2] << "," << v[3]
                                  << " size=" << dv.size() << " e=" << e << std::setprecision(10) << "\n";
                } catch (const std::exception& ex) {
                    if (fail == 0) std::cout << "# first failure: " << ex.what() << "\n";
                    ++fail;
                }
            }
            emit("pre_trials", o.trials);
            emit("pre_decode_failures", fail);
            emit("pre_max_abs_err_ok_runs", max_err);
            emit("control_no_pre_max_abs_err", control_err);
        } else if (o.mode == "unit") {
            auto& cl = clouds[0];
            auto q = mkQuery(0, w.cloud_ids[0]);
            const auto& x0 = cl.ctx();  (void)x0;
            // distance pipeline pieces, levels printed after each step
            auto ta = Clock::now();
            auto ip = cl.ip(cl.ctx()->Encrypt(w.km->getPublicKey(w.cloud_ids[0]), w.cc->MakeCKKSPackedPlaintext(tile(data.X[0], w.slots))), q);
            emit("t_inner_product_s", secs(ta, Clock::now()));
            emit("level_after_ip", ip->GetLevel());
            // ApproxLT on two distance-like ciphertexts
            auto a = enc(w.cloud_ids[0], std::vector<double>(w.slots, 0.10));
            auto b = enc(w.cloud_ids[0], std::vector<double>(w.slots, 0.05));
            ta = Clock::now();
            auto m = cl.lt(a, b);
            emit("t_approxlt_s", secs(ta, Clock::now()));
            emit("level_after_approxlt", m->GetLevel());
            auto mv = decrypt(w, w.cloud_ids[0], m);
            emit("approxlt_out_0.10_lt_0.05", mv[0]);
            auto m2 = cl.lt(b, a);
            emit("approxlt_out_0.05_lt_0.10", decrypt(w, w.cloud_ids[0], m2)[0]);
            // ReEncrypt
            ReEncryptionKey rk = w.km->generateReKey(w.cloud_ids[0], w.coord);
            ta = Clock::now();
            auto re = w.cc->ReEncrypt(a, rk);
            emit("t_reencrypt_s", secs(ta, Clock::now()));
            emit("ct_bytes_fresh", ctBytes(a));
            emit("ct_bytes_after_reenc", ctBytes(re));
            try {
                double dv0 = decrypt(w, w.coord, re)[0];
                emit("reenc_decrypt_err", std::isfinite(dv0) ? std::abs(dv0 - 0.10) : -1);
            } catch (const std::exception& ex) {
                std::cout << "# PRE decrypt failed: " << ex.what() << "\n";
                emit("reenc_decrypt_err", -1);
            }
            // CompareSwap in the coordinator domain, chained to see level growth
            EncryptedRecord ra{enc(w.coord, std::vector<double>(w.slots, 0.30)), enc(w.coord, std::vector<double>(w.slots, 1.0))};
            EncryptedRecord rb{enc(w.coord, std::vector<double>(w.slots, 0.20)), enc(w.coord, std::vector<double>(w.slots, 0.0))};
            ta = Clock::now();
            auto r1 = coordinator.cswap(ra, rb);
            emit("t_compareswap_s", secs(ta, Clock::now()));
            emit("level_after_cswap_1", r1.ct_d->GetLevel());
            auto cur = r1;
            for (int s = 2; s <= 6; ++s) {
                try {
                    cur = coordinator.cswap(cur, rb);
                    emit("level_after_cswap_" + std::to_string(s), cur.ct_d->GetLevel());
                    emit("d_value_after_cswap_" + std::to_string(s), decrypt(w, w.coord, cur.ct_d)[0]);
                } catch (const std::exception& e) {
                    std::cout << "# cswap chain failed at step " << s << ": " << e.what() << "\n";
                    break;
                }
            }
        } else if (o.mode == "dist") {
            // distance-level numerical fidelity on `trials` (record, query) pairs; mirrors HEAD performLocalkNN step 1
            auto& cl = clouds[0];
            double sum_abs = 0, max_abs = 0, max_rel = 0, sum_abs7 = 0;
            int done = 0;
            for (int t = 0; t < o.trials; ++t) {
                int j = t % N;
                auto q = mkQuery(t % 20, w.cloud_ids[0]);
                // reuse encrypted records stored in the cloud via a fresh encryption of the same plaintext
                auto cx = enc(w.cloud_ids[0], tile(data.X[owned[0][j]], w.slots));
                auto ip = cl.ip(cx, q);
                auto ct2 = w.cc->EvalMult(ip, 2.0);
                ct2 = w.cc->Rescale(ct2);
                auto norm = enc(w.cloud_ids[0], std::vector<double>(w.slots, sqnorm(data.X[owned[0][j]])));
                auto d = w.cc->EvalSub(norm, ct2);
                auto v = decrypt(w, w.cloud_ids[0], d);
                double truth = sqnorm(data.X[owned[0][j]]) - 2 * dot(data.X[owned[0][j]], data.X[qbase - (t % 20)]);
                double e = std::abs(v[0] - truth);
                sum_abs += e; max_abs = std::max(max_abs, e);
                max_rel = std::max(max_rel, e / std::max(1e-12, std::abs(truth)));
                sum_abs7 += std::abs(v[7] - truth);
                ++done;
                if (t == 0) emit("level_d", d->GetLevel());
                if (t < 3) {
                    std::cout << "# sample t=" << t << " truth=" << truth << " dec_slot0=" << v[0] << " dec_slot7=" << v[7] << "\n";
                }
            }
            emit("trials", done);
            emit("avg_abs_err_slot0", sum_abs / done);
            emit("max_abs_err_slot0", max_abs);
            emit("max_rel_err_slot0", max_rel);
            emit("avg_abs_err_slot7", sum_abs7 / done);
        } else if (o.mode == "local") {
            // Time the HEAD single-cloud routine (distance + local filter + PRE) for N records; no decryption involved.
            double tt = 0;
            size_t bytes = 0;
            size_t outn = 0;
            for (int qi = 0; qi < o.queries; ++qi) {
                auto q = mkQuery(qi, w.cloud_ids[0]);
                auto ta = Clock::now();
                auto cand = clouds[0].performLocalkNN(q, w.coord);
                tt += secs(ta, Clock::now());
                outn = cand.size();
                bytes = 0;
                for (auto& r : cand) bytes += ctBytes(r.ct_d) + ctBytes(r.ct_y);
            }
            emit("t_local_s_per_query", tt / o.queries);
            emit("t_local_s_per_record", tt / o.queries / N);
            emit("candidates_returned", outn);
            emit("candidate_bytes", (double)bytes);
        } else if (o.mode == "bitonic") {
            // Validate the corrected Bitonic sort alone on random normalised distances with one-hot labels.
            // n = o.n (power of two) records; labels one-hot in slots 0..C-1; everything under the coordinator key.
            std::mt19937 rng(777);
            std::uniform_real_distribution<double> U(0.0, 0.95);
            const int n = o.n;
            double max_dist_err = 0, tsum = 0;
            int pos_ok = 0, pos_tot = 0, exc = 0;
            long ncs = 0;
            uint32_t lvl = 0;
            for (int t = 0; t < o.trials; ++t) {
                std::vector<double> d(n);
                std::vector<int> lab(n);
                std::vector<bitonicfx::Rec> v;
                for (int i = 0; i < n; ++i) {
                    d[i] = U(rng);
                    lab[i] = rng() % o.C;
                    std::vector<double> oh(w.slots, 0.0);
                    oh[lab[i]] = 1.0;
                    v.push_back({enc(w.coord, std::vector<double>(w.slots, d[i])), enc(w.coord, oh)});
                }
                try {
                    auto ta = Clock::now();
                    auto s = bitonicfx::Sort(w.cc, v, kCmpStages, w.params.mult_depth, &ncs);
                    tsum += secs(ta, Clock::now());
                    std::vector<int> ord(n);
                    std::iota(ord.begin(), ord.end(), 0);
                    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return d[a] < d[b]; });
                    for (int i = 0; i < n; ++i) {
                        lvl = std::max<uint32_t>(lvl, (uint32_t)s[i].d->GetLevel());
                        double dv = decrypt(w, w.coord, s[i].d)[0];
                        max_dist_err = std::max(max_dist_err, std::abs(dv - d[ord[i]]));
                        // label check only where the neighbours in sorted order are separated by more than the comparator gap
                        double gap = 1e9;
                        if (i > 0) gap = std::min(gap, d[ord[i]] - d[ord[i - 1]]);
                        if (i + 1 < n) gap = std::min(gap, d[ord[i + 1]] - d[ord[i]]);
                        if (gap > 0.02) {
                            auto yv = decrypt(w, w.coord, s[i].y);
                            int got = std::max_element(yv.begin(), yv.begin() + o.C) - yv.begin();
                            pos_ok += (got == lab[ord[i]]);
                            ++pos_tot;
                        }
                    }
                } catch (const std::exception& e) {
                    if (exc == 0) std::cout << "# first failure: " << e.what() << "\n";
                    ++exc;
                }
            }
            emit("trials", o.trials);
            emit("exceptions", exc);
            emit("compare_swaps_per_sort", ncs);
            emit("levels_per_cswap", bitonicfx::CswapLevels(kCmpStages));
            emit("max_level_after_sort", lvl);
            emit("max_dist_err_vs_sorted_truth", max_dist_err);
            emit("label_position_ok_pct_when_gap_gt_0.02", pos_tot ? 100.0 * pos_ok / pos_tot : -1);
            emit("t_sort_s", o.trials - exc ? tsum / (o.trials - exc) : -1);
        } else if (o.mode == "argmax") {
            // Validate the one-hot ArgMax alone: k votes drawn at random over C classes (ties are frequent).
            std::mt19937 rng(12345);
            int ok = 0, fail = 0;
            double maxdev = 0, sumwin = 0, minwin = 1e9, tsum = 0;
            uint32_t lvl = 0;
            for (int t = 0; t < o.trials; ++t) {
                std::vector<double> v(w.slots, 0.0);
                for (int j = 0; j < o.k; ++j) v[rng() % o.C] += 1.0;
                int ref = std::max_element(v.begin(), v.begin() + o.C) - v.begin();   // first max = lowest index
                try {
                    auto ct = enc(w.coord, v);
                    auto ta = Clock::now();
                    auto y = onehot::OneHotArgMax(w.cc, ct, o.C, o.k, kSignStages, w.slots);
                    tsum += secs(ta, Clock::now());
                    lvl = y->GetLevel();
                    auto out = decrypt(w, w.coord, y);
                    double dev = 0;
                    for (int s = 0; s < w.slots; ++s) {
                        double target = (s == ref) ? 1.0 : 0.0;
                        dev = std::max(dev, std::abs(out[s] - target));
                    }
                    int got = std::max_element(out.begin(), out.begin() + o.C) - out.begin();
                    ok += (got == ref);
                    maxdev = std::max(maxdev, dev);
                    sumwin += out[ref];
                    minwin = std::min(minwin, out[ref]);
                } catch (const std::exception& e) {
                    if (fail == 0) std::cout << "# first failure: " << e.what() << "\n";
                    ++fail;
                }
            }
            int done = o.trials - fail;
            emit("trials", o.trials);
            emit("exceptions", fail);
            emit("class_correct_pct", done ? 100.0 * ok / done : -1);
            emit("max_abs_dev_from_onehot_all_slots", maxdev);
            emit("winner_value_mean", done ? sumwin / done : -1);
            emit("winner_value_min", minwin);
            emit("levels_consumed", lvl);
            emit("t_argmax_s", done ? tsum / done : -1);
        } else if (o.mode == "e2e") {
            int agree_label = 0, agree_set = 0, ok_runs = 0;
            double t_dist = 0, t_qs = 0, t_pre = 0, t_coord = 0, t_total = 0;
            size_t cand_bytes = 0;
            for (int qi = 0; qi < o.queries; ++qi) {
                try {
                    auto tq0 = Clock::now();
                    std::map<std::string, std::vector<EncryptedRecord>> cand;
                    for (int c = 0; c < o.clouds; ++c) {
                        auto& cl = clouds[c];
                        auto q = mkQuery(qi, w.cloud_ids[c]);
                        auto ta = Clock::now();
                        // The full HEAD routine (distance + filter + PRE) is timed as one unit...
                        cand[w.cloud_ids[c]] = cl.performLocalkNN(q, w.coord);
                        t_total += 0;  // placeholder to keep structure explicit
                        t_dist += secs(ta, Clock::now());
                        for (auto& r : cand[w.cloud_ids[c]]) cand_bytes += ctBytes(r.ct_d) + ctBytes(r.ct_y);
                    }
                    auto tb = Clock::now();
                    auto ct_final = coordinator.aggregateAndVote(cand, w.quer);
                    t_coord += secs(tb, Clock::now());
                    auto out = querist.decryptResult(ct_final);
                    // plaintext reference over the pooled records
                    std::vector<std::pair<double, int>> sc;
                    for (int c = 0; c < o.clouds; ++c)
                        for (int r : owned[c])
                            sc.push_back({sqnorm(data.X[r]) - 2 * dot(data.X[r], data.X[qbase - qi]), r});
                    std::sort(sc.begin(), sc.end());
                    std::vector<int> votes(o.C, 0);
                    for (int i = 0; i < o.k && i < (int)sc.size(); ++i) votes[data.y[sc[i].second]]++;
                    int ref = std::max_element(votes.begin(), votes.end()) - votes.begin();
                    int got = std::max_element(out.begin(), out.begin() + o.C) - out.begin();
                    agree_label += (got == ref);
                    std::cout << "# q" << qi << " ref_label=" << ref << " got_label=" << got << " out[0..11]=";
                    for (int i = 0; i < 12; ++i) std::cout << out[i] << " ";
                    std::cout << "\n";
                    ++ok_runs;
                    t_total += secs(tq0, Clock::now());
                } catch (const std::exception& e) {
                    std::cout << "# query " << qi << " FAILED: " << e.what() << "\n";
                }
            }
            (void)agree_set;
            emit("queries_ok", ok_runs);
            emit("queries_requested", o.queries);
            if (ok_runs) {
                emit("t_cloud_side_s_per_query", t_dist / ok_runs);
                emit("t_coordinator_s_per_query", t_coord / ok_runs);
                emit("t_total_s_per_query", t_total / ok_runs);
                emit("label_agreement_pct", 100.0 * agree_label / ok_runs);
                emit("cloud_to_coord_bytes_per_query", (double)cand_bytes / ok_runs);
            }
        } else {
            std::cerr << "unknown mode\n";
            return 2;
        }
    } catch (const std::exception& e) {
        std::cerr << "FATAL: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
