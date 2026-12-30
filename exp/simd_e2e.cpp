// exp/simd_e2e.cpp
// Runs the C++ protocol classes with the SIMD Bitonic top-K filter (include/simd_topk.h) on a data set written by
// exp/export_simd_case.py and checks every layer and every result against plaintext k-NN.
//   simd_e2e PREFIX --plain                             the network and the vote in plaintext, all queries, no encryption
//   simd_e2e PREFIX --queries 0 1 2 --out result.csv    all clouds + coordinator, ring 2^13, NOT 128-bit secure
//   simd_e2e PREFIX --queries 0 --only-cloud 0          distance + filter + PRE of one cloud, no coordinator
//   simd_e2e PREFIX --queries 0 --secure                HEStd_128_classic (about 32 GB, hours per query)
//   other options: --k 5 --kout 8 --logring 13 --prec P
// The parties run one after another and drop their evaluation keys when done, so only one set is in memory.
// Decryption between the steps is only used for checking and is never fed back.
#include "../include/CloudEntities.h"
#include "../include/KeyManager.h"
#include "../include/Querist.h"
#include "../include/simd_topk.h"

#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>

namespace {

struct Record {
    int              cloud;
    uint32_t         id;
    int              label;
    std::vector<int> x;
};
struct Case {
    std::map<std::string, std::string> meta;
    std::vector<std::vector<Record>>   clouds;
    std::vector<Record>                queries;  // cloud unused, id = query id
    double num(const std::string& key) const { return std::stod(meta.at(key)); }
};

std::vector<int> Ints(const std::string& line) {
    std::vector<int>  v;
    std::stringstream in(line);
    for (std::string s; std::getline(in, s, ',');) v.push_back(std::stoi(s));
    return v;
}

Case Load(const std::string& prefix) {
    Case          c;
    std::ifstream data(prefix + ".data.csv"), queries(prefix + ".queries.csv");
    std::string   line;
    if (!data || !queries || !std::getline(data, line) || line[0] != '#') throw std::runtime_error("cannot read " + prefix);
    std::stringstream head(line.substr(1));
    for (std::string s; head >> s;) c.meta[s.substr(0, s.find('='))] = s.substr(s.find('=') + 1);
    c.clouds.resize(static_cast<size_t>(c.num("clouds")));
    while (std::getline(data, line)) {
        auto v = Ints(line);
        c.clouds.at(v[0]).push_back({v[0], static_cast<uint32_t>(v[1]), v[2], {v.begin() + 3, v.end()}});
    }
    while (std::getline(queries, line)) {
        auto v = Ints(line);
        c.queries.push_back({-1, static_cast<uint32_t>(v[0]), v[1], {v.begin() + 2, v.end()}});
    }
    return c;
}

// The plaintext values that the slots of one party must hold.
struct Slots {
    std::vector<double> key;
    std::vector<int>    label;  // -1: no label
};

void PlainStep(Slots& s, const simdtopk::Layer& l) {
    for (size_t i = 0; i < l.lo.size(); ++i)
        if (l.lo[i] > 0 && (s.key[i] - s.key[i + l.h]) * l.dr[i] > 0) {
            std::swap(s.key[i], s.key[i + l.h]);
            std::swap(s.label[i], s.label[i + l.h]);
        }
}

long Distance(const std::vector<int>& x, const std::vector<int>& q) {
    long d = 0;
    for (size_t i = 0; i < x.size(); ++i) d += static_cast<long>(x[i] - q[i]) * (x[i] - q[i]);
    return d;
}

Slots CloudSlots(const std::vector<Record>& records, const std::vector<int>& q, const FHEParams& p, uint32_t total) {
    const double S = simdtopk::KeyScale(p);
    Slots        s;
    for (uint32_t j = 0; j < p.simd_slots; ++j) {
        const bool   real = j < records.size();
        const double key  = real ? static_cast<double>(Distance(records[j].x, q)) * p.key_space + records[j].id
                                 : p.distance_bound * p.key_space + total + (j - records.size());
        s.key.push_back(key / S);
        s.label.push_back(real ? records[j].label : -1);
    }
    return s;
}

Slots Merge(const std::vector<Slots>& clouds, const FHEParams& p) {
    const uint32_t K = p.k_out_local, used = clouds.size() * K, n = simdtopk::NextPow2(used);
    Slots          s{std::vector<double>(p.simd_slots, 0.0), std::vector<int>(p.simd_slots, -1)};
    for (size_t m = 0; m < clouds.size(); ++m)
        for (uint32_t i = 0; i < K; ++i) {
            s.key[m * K + i]   = clouds[m].key[i];
            s.label[m * K + i] = clouds[m].label[i];
        }
    const auto empty = simdtopk::EmptySlots(n - used);
    std::copy(empty.begin(), empty.end(), s.key.begin() + used);
    return s;
}

int Vote(const std::vector<int>& labels, int classes) {
    std::vector<int> v(classes, 0);
    for (int l : labels) v.at(l)++;
    return std::max_element(v.begin(), v.end()) - v.begin();
}

// exact k-NN over all clouds: the k smallest (distance, id), then the class with most votes (lowest on ties)
int ExactKnn(const Case& c, const std::vector<int>& q, int k, std::vector<uint32_t>* ids = nullptr) {
    std::vector<std::pair<std::pair<long, uint32_t>, int>> all;
    for (const auto& cloud : c.clouds)
        for (const auto& r : cloud) all.push_back({{Distance(r.x, q), r.id}, r.label});
    std::partial_sort(all.begin(), all.begin() + k, all.end());
    std::vector<int> labels;
    for (int i = 0; i < k; ++i) {
        labels.push_back(all[i].second);
        if (ids) ids->push_back(all[i].first.second);
    }
    return Vote(labels, static_cast<int>(c.num("classes")));
}

double PeakGB() {
    rusage r;
    getrusage(RUSAGE_SELF, &r);
    return r.ru_maxrss / 1e6;
}

// size of the ring elements, 8 bytes per coefficient; a file written by OpenFHE is only slightly larger
double SizeMB(const CiphertextVector& cts) {
    double bytes = 0;
    for (const auto& ct : cts)
        for (const auto& e : ct->GetElements()) bytes += 8.0 * e.GetNumOfElements() * e.GetRingDimension();
    return bytes / 1e6;
}

struct Check {
    double err_d = 0, err_y = 0;
    size_t first_wrong = 0;  // first layer with a wrong swap, 0 = none
};

}  // namespace

int main(int argc, char** argv) try {
    if (argc < 2) throw std::runtime_error("usage: see the top of exp/simd_e2e.cpp");
    std::vector<uint32_t> wanted;
    std::string           out;
    int                   k = 5, kout = 8, logring = 13, prec = 0, only = -1;
    bool                  secure = false, plain = false;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto              value = [&] {
            if (i + 1 >= argc) throw std::runtime_error("missing value after " + a);
            return std::string(argv[++i]);
        };
        if (a == "--queries")
            while (i + 1 < argc && argv[i + 1][0] != '-') wanted.push_back(std::stoul(argv[++i]));
        else if (a == "--k") k = std::stoi(value());
        else if (a == "--kout") kout = std::stoi(value());
        else if (a == "--logring") logring = std::stoi(value());
        else if (a == "--prec") prec = std::stoi(value());
        else if (a == "--only-cloud") only = std::stoi(value());
        else if (a == "--out") out = value();
        else if (a == "--secure") secure = true;
        else if (a == "--plain") plain = true;
        else throw std::runtime_error("unknown option " + a);
    }
    const Case     data  = Load(argv[1]);
    const uint32_t M     = data.clouds.size(), total = static_cast<uint32_t>(data.num("total"));
    const uint32_t F     = static_cast<uint32_t>(data.num("features"));
    size_t         most  = 0;
    for (const auto& c : data.clouds) most = std::max(most, c.size());

    FHEParams params;
    params.k_nearest   = k;
    params.k_out_local = kout;
    params.num_classes = static_cast<int>(data.num("classes"));
    params.useSimdTopK(simdtopk::NextPow2(most), static_cast<uint32_t>(data.num("key_space")), data.num("bound"), secure,
                       1u << logring);
    if (prec) params.boot_precision = prec;
    simdtopk::CheckParams(params);
    const uint32_t N = params.simd_slots;
    const double   S = simdtopk::KeyScale(params);
    const auto     filter = simdtopk::Schedule(N, kout);
    const auto     merge  = simdtopk::CoordinatorSchedule(simdtopk::NextPow2(M * kout), kout, N);
    std::printf("%s: %u clouds, N=%u, K_out=%d, k=%d, layers %zu + %zu, min gap %.2e, f3 x%d (needed %d)\n", argv[1], M, N, kout,
                k, filter.size(), merge.size(), 1 / S, params.simd_iterations, simdtopk::IterationsFor(1 / S));

    if (plain) {
        size_t kept = 0, votes = 0;
        for (const auto& q : data.queries) {
            std::vector<Slots> cloud;
            bool               ok = true;
            for (const auto& records : data.clouds) {
                Slots s = CloudSlots(records, q.x, params, total);
                auto  sorted = s.key;
                std::sort(sorted.begin(), sorted.end());
                for (const auto& l : filter) PlainStep(s, l);
                std::vector<double> got(s.key.begin(), s.key.begin() + kout);
                std::sort(got.begin(), got.end());
                ok = ok && std::equal(got.begin(), got.end(), sorted.begin());
                cloud.push_back(s);
            }
            Slots all = Merge(cloud, params);
            for (const auto& l : merge) PlainStep(all, l);
            std::vector<uint32_t> ids;
            const int             exact = ExactKnn(data, q.x, k, &ids);
            for (int i = 0; i < k; ++i) ok = ok && std::llround(all.key[i] * S) % params.key_space == ids[i];
            kept += ok;
            votes += Vote({all.label.begin(), all.label.begin() + k}, params.num_classes) == exact;
        }
        std::printf("plain: neighbours exact %zu/%zu, vote = exact k-NN %zu/%zu\n", kept, data.queries.size(), votes,
                    data.queries.size());
        return kept == data.queries.size() && votes == kept ? 0 : 1;
    }

    // --- keys of all parties; evaluation keys only while a party works ---
    const std::string       coord = "Coordinator", user = "Querist";
    KeyManager              km(params);
    CryptoContext<DCRTPoly> cc = km.getContext();
    std::printf("ring %u, %s, prec %u\n", cc->GetRingDimension(), secure ? "HEStd_128_classic" : "NOT 128-bit secure",
                params.boot_precision);
    km.generateSingleKeyPair(user, false);
    km.generateSingleKeyPair(coord, false);
    Querist querist(cc, km.getEntityKeys(user));

    auto decrypt = [&](const std::string& who, const Ciphertext<DCRTPoly>& ct) {
        Plaintext pt;
        cc->Decrypt(km.getEntityKeys(who).sk, ct, &pt);
        pt->SetLength(N);
        return pt->GetRealPackedValue();
    };
    auto compare = [&](const std::string& who, const Slots& want, const Ciphertext<DCRTPoly>& d, const CiphertextVector& y,
                       Check& c, size_t layer) {
        c.err_d = c.err_y = 0;
        const auto got = decrypt(who, d);
        for (uint32_t i = 0; i < N; ++i) c.err_d = std::max(c.err_d, std::abs(got[i] - want.key[i]));
        for (size_t cl = 0; cl < y.size(); ++cl) {
            const auto v = decrypt(who, y[cl]);
            for (uint32_t i = 0; i < N; ++i)
                c.err_y = std::max(c.err_y, std::abs(v[i] - (want.label[i] == static_cast<int>(cl) ? 1.0 : 0.0)));
        }
        if (!c.first_wrong && (c.err_d > 0.5 / S || c.err_y > 0.1)) c.first_wrong = layer;
    };
    auto observer = [&](const std::string& who, uint32_t query, Slots& want, Check& c,
                        const std::vector<simdtopk::Layer>& layers) {
        return [&, who, query](size_t i, size_t n, const Ciphertext<DCRTPoly>& d, const CiphertextVector& y) {
            PlainStep(want, layers[i - 1]);
            compare(who, want, d, y, c, i);
            std::printf("q%u %s layer %zu/%zu h=%u errD %.1e errY %.1e%s\n", query, who.c_str(), i, n, layers[i - 1].h, c.err_d,
                        c.err_y, c.first_wrong ? "  WRONG SWAP" : "");
            std::fflush(stdout);
        };
    };

    struct PerQuery {
        std::map<std::string, SimdCandidates> candidates;
        std::vector<Slots>                    plain;
        std::string                           filter_s, boots, distance_s;
        double                                query_mb = 0, cloud_mb = 0;
        bool                                  clouds_ok = true;
        Check                                 worst;
    };
    std::map<uint32_t, PerQuery> run;
    const double                 scale = simdtopk::FeatureScale(params);
    bool                         all_ok = true;

    for (uint32_t m = 0; m < M; ++m) {
        if (only >= 0 && static_cast<uint32_t>(only) != m) continue;
        char id[16];
        std::snprintf(id, sizeof id, "Cloud%03u", m);  // fixed width: the coordinator merges in the order of the names
        km.generateSimdCloudKeys(id);
        const auto  pk      = km.getPublicKey(id);
        const auto& records = data.clouds[m];
        auto        column  = [&, pk](auto value) {
            std::vector<double> v(N, 0.0);
            for (size_t j = 0; j < records.size(); ++j) v[j] = value(records[j]);
            return cc->Encrypt(pk, cc->MakeCKKSPackedPlaintext(v));
        };
        CiphertextVector      labels;
        std::vector<uint32_t> ids;
        for (int c = 0; c < params.num_classes; ++c)
            labels.push_back(column([&](const Record& r) { return r.label == c ? 1.0 : 0.0; }));
        for (const auto& r : records) ids.push_back(r.id);
        DataCloud cloud(cc, params, pk, id);
        cloud.registerReKey(coord, km.generateReKey(id, coord));
        cloud.loadSimdData(F, [&](uint32_t f) { return column([&](const Record& r) { return r.x.at(f) * scale; }); }, labels,
                           ids, total);
        for (uint32_t qi : wanted) {
            const auto& q = data.queries.at(qi);
            PerQuery&   r = run[qi];
            Check       check;
            r.plain.push_back(CloudSlots(records, q.x, params, total));
            cloud.setSimdLayerObserver(observer(id, q.id, r.plain.back(), check, filter));
            const auto query = querist.encryptSimdQuery(q.x, pk, params);
            auto       cand  = cloud.performSimdFilter(query, coord);
            CiphertextVector upload = cand.ct_y;
            upload.push_back(cand.ct_d);

            // what the coordinator receives: the K_out smallest keys with their labels, zeros elsewhere
            Slots sent = r.plain.back();
            for (uint32_t i = kout; i < N; ++i) {
                sent.key[i]   = 0;
                sent.label[i] = -1;
            }
            Check after;
            compare(coord, sent, cand.ct_d, cand.ct_y, after, filter.size() + 1);
            const bool  ok = !check.first_wrong && !after.first_wrong;
            const auto& st = cloud.lastFilterStats();
            std::printf("q%u %s: query %zu ct %.1f MB, expand %.1fs distance %.1fs filter %.1fs (%zu layers, %ld boots) "
                        "mask+PRE %.2fs, sent %.1f MB  errD %.1e errY %.1e after PRE %.1e/%.1e  %s  peak %.2f GB\n",
                        q.id, id, query.size(), SizeMB(query), st.expand_s, st.distance_s, st.filter_s, st.stages, st.bootstraps,
                        st.pre_s, SizeMB(upload), check.err_d, check.err_y, after.err_d, after.err_y, ok ? "ok" : "WRONG",
                        PeakGB());
            std::fflush(stdout);
            char text[32];
            std::snprintf(text, sizeof text, "%s%.1f", r.filter_s.empty() ? "" : ";", st.filter_s);
            r.filter_s += text;
            std::snprintf(text, sizeof text, "%s%.1f", r.distance_s.empty() ? "" : ";", st.expand_s + st.distance_s);
            r.distance_s += text;
            r.query_mb += SizeMB(query);
            r.cloud_mb += SizeMB(upload);
            r.boots += (r.boots.empty() ? "" : ";") + std::to_string(st.bootstraps);
            r.clouds_ok = r.clouds_ok && ok;
            r.worst.err_d = std::max(r.worst.err_d, check.err_d);
            r.worst.err_y = std::max(r.worst.err_y, check.err_y);
            all_ok        = all_ok && ok;
            if (only < 0) r.candidates[id] = std::move(cand);
        }
        km.releaseEvalKeys(id);
    }
    if (only >= 0) return all_ok ? 0 : 1;

    km.generateSimdCoordinatorKeys(coord, M);
    Coordinator coordinator(cc, params, km.getPublicKey(coord), coord);
    coordinator.registerFinalReKey(user, km.generateReKey(coord, user));
    for (uint32_t qi : wanted) {
        const auto& q = data.queries.at(qi);
        PerQuery&   r = run.at(qi);
        Slots       want = Merge(r.plain, params);
        Check       check;
        coordinator.setSimdLayerObserver(observer(coord, q.id, want, check, merge));
        const auto result = querist.decryptResult(coordinator.aggregateAndVoteSimd(r.candidates, user));
        r.candidates.clear();
        const int exact = ExactKnn(data, q.x, k);
        double    dev   = 0;
        for (int c = 0; c < params.num_classes; ++c) dev = std::max(dev, std::abs(result[c] - (c == exact ? 1.0 : 0.0)));
        const int   pred = std::max_element(result.begin(), result.begin() + params.num_classes) - result.begin();
        const bool  ok   = pred == exact && dev < 0.1 && !check.first_wrong && r.clouds_ok;
        const auto& st   = coordinator.lastMergeStats();
        all_ok           = all_ok && ok;
        std::printf("RESULT q%u predicted %d exact k-NN %d true %d onehot err %.1e  coordinator merge %.1fs (%zu layers) vote "
                    "%.1fs PRE %.2fs %ld boots errD %.1e errY %.1e  %s  peak %.2f GB\n",
                    q.id, pred, exact, q.label, dev, st.sort_s, st.stages, st.vote_s, st.pre_s, st.bootstraps, check.err_d, check.err_y,
                    ok ? "ok" : "WRONG", PeakGB());
        std::fflush(stdout);
        if (!out.empty()) {
            const bool    fresh = !std::ifstream(out).good();
            std::ofstream csv(out, std::ios::app);
            if (fresh)
                csv << "data,query,clouds,k,Kout,N,ring,secure,prec,clouds_ok,coord_first_wrong,pred,exact_knn,truth,vote_ok,"
                       "onehot_err,err_dist_cloud,err_label_cloud,err_dist_coord,cloud_filter_s,cloud_boots,coord_sort_s,"
                       "coord_vote_s,coord_boots,rss_gb,cloud_distance_s,query_mb,cloud_mb,coord_layers\n";
            csv << data.meta.at("data") << ',' << q.id << ',' << M << ',' << k << ',' << kout << ',' << N << ','
                << cc->GetRingDimension() << ',' << (secure ? "True" : "False") << ',' << params.boot_precision << ','
                << (r.clouds_ok ? "True" : "False") << ',' << check.first_wrong << ',' << pred << ',' << exact << ',' << q.label
                << ',' << (pred == exact ? "True" : "False") << ',' << dev << ',' << r.worst.err_d << ',' << r.worst.err_y << ','
                << check.err_d << ',' << r.filter_s << ',' << r.boots << ',' << st.sort_s << ',' << st.vote_s << ','
                << st.bootstraps << ',' << PeakGB() << ',' << r.distance_s << ',' << r.query_mb << ',' << r.cloud_mb << ','
                << st.stages << '\n';
        }
    }
    std::printf("%s\n", all_ok ? "ALL OK" : "FAILED");
    return all_ok ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << std::endl;
    return 2;
}
