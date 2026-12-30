// src/main.cpp
// Smallest end-to-end run of the protocol with the SIMD Bitonic top-K filter: 3 clouds, k = 3, 3 classes.
//   encrypted query -> per cloud: distances, oblivious top-K_out, PRE -> coordinator: merge, vote, ArgMax, PRE -> querist
// The result is checked against plaintext k-NN; exit code 1 on mismatch. The parameters are NOT 128-bit secure.
// Takes a few minutes on an idle 16-thread CPU; other OpenMP programs running at the same time slow it down a lot.
// For real data sets and 128-bit runs see exp/simd_e2e.cpp.
#include "../include/CloudEntities.h"
#include "../include/KeyManager.h"
#include "../include/Querist.h"
#include "../include/simd_topk.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

struct Record {
    std::vector<int> x;  // integer features in 0..15
    int              label;
    uint32_t         id;  // index over all clouds; also the public tie-break
};

int Distance(const std::vector<int>& x, const std::vector<int>& q) {
    int d = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        d += (x[i] - q[i]) * (x[i] - q[i]);
    }
    return d;
}

}  // namespace

int RunCPkNNSystem() {
    // --- 0. public parameters ---
    const uint32_t clouds = 3, per_cloud = 9, features = 4, total = clouds * per_cloud;
    FHEParams params;
    params.k_nearest   = 3;
    params.k_out_local = 4;
    params.num_classes = 3;
    params.useSimdTopK(/*slots*/ 16, /*key space*/ 32, /*distance bound*/ features * 15 * 15, /*128 bit*/ false,
                       /*test ring*/ 4096);

    // --- 1. data: random records; record 0 of every cloud is copied so that equal distances occur ---
    std::mt19937 rng(7);
    std::map<std::string, std::vector<Record>> data;
    uint32_t id = 0;
    for (uint32_t m = 0; m < clouds; ++m) {
        auto& records = data["Cloud" + std::to_string(m)];
        for (uint32_t j = 0; j < per_cloud; ++j, ++id) {
            Record r{std::vector<int>(features), static_cast<int>(rng() % params.num_classes), id};
            for (int& v : r.x) {
                v = rng() % 16;
            }
            if (j == per_cloud - 1) {
                r.x = records[0].x;
            }
            records.push_back(r);
        }
    }
    const std::vector<int> query = data["Cloud1"][0].x;  // two records at distance 0, so the tie-break matters

    auto progress = [](const std::string& who) {
        return [who](size_t layer, size_t layers, const Ciphertext<DCRTPoly>&, const CiphertextVector&) {
            std::cout << who << ": layer " << layer << "/" << layers << std::endl;
        };
    };

    // --- 2. keys, roles and encrypted data ---
    const std::string coord_id = "Coordinator", querist_id = "Querist";
    KeyManager km(params);
    CryptoContext<DCRTPoly> cc = km.getContext();
    km.generateSingleKeyPair(querist_id, false);
    km.generateSimdCoordinatorKeys(coord_id, clouds);

    Querist querist(cc, km.getEntityKeys(querist_id));
    Coordinator coordinator(cc, params, km.getPublicKey(coord_id), coord_id);
    coordinator.registerFinalReKey(querist_id, km.generateReKey(coord_id, querist_id));
    coordinator.setSimdLayerObserver(progress(coord_id));

    const double scale = simdtopk::FeatureScale(params);
    std::vector<DataCloud> parties;
    for (const auto& kv : data) {
        const auto& records = kv.second;
        km.generateSimdCloudKeys(kv.first);
        const auto pk = km.getPublicKey(kv.first);
        parties.emplace_back(cc, params, pk, kv.first);
        parties.back().registerReKey(coord_id, km.generateReKey(kv.first, coord_id));
        parties.back().setSimdLayerObserver(progress(kv.first));

        auto column = [&](auto value) {  // slot j = value(record j)
            std::vector<double> v(params.simd_slots, 0.0);
            for (size_t j = 0; j < records.size(); ++j) {
                v[j] = value(records[j]);
            }
            return cc->Encrypt(pk, cc->MakeCKKSPackedPlaintext(v));
        };
        CiphertextVector x, y;
        for (uint32_t f = 0; f < features; ++f) {
            x.push_back(column([&](const Record& r) { return r.x[f] * scale; }));
        }
        for (int c = 0; c < params.num_classes; ++c) {
            y.push_back(column([&](const Record& r) { return r.label == c ? 1.0 : 0.0; }));
        }
        std::vector<uint32_t> ids;
        for (const auto& r : records) {
            ids.push_back(r.id);
        }
        parties.back().loadSimdData(features, [x](uint32_t f) { return x.at(f); }, y, ids, total);
    }

    // --- 3. query ---
    std::map<std::string, SimdCandidates> candidates;
    for (auto& cloud : parties) {
        candidates[cloud.getCloudId()] =
            cloud.performSimdFilter(querist.encryptSimdQuery(query, cloud.getPublicKey(), params), coord_id);
    }
    const auto result = querist.decryptResult(coordinator.aggregateAndVoteSimd(candidates, querist_id));

    // --- 4. compare with plaintext k-NN: nearest first, equal distances by index, equal votes to the lower class ---
    std::vector<std::pair<std::pair<int, uint32_t>, int>> all;
    for (const auto& kv : data) {
        for (const auto& r : kv.second) {
            all.push_back({{Distance(r.x, query), r.id}, r.label});
        }
    }
    std::sort(all.begin(), all.end());
    std::vector<int> votes(params.num_classes, 0);
    for (int i = 0; i < params.k_nearest; ++i) {
        votes[all[i].second]++;
    }
    const int expected = std::max_element(votes.begin(), votes.end()) - votes.begin();

    double max_dev = 0;
    std::cout << "Final Classification Vector: [ ";
    for (int c = 0; c < params.num_classes; ++c) {
        std::cout << result[c] << " ";
        max_dev = std::max(max_dev, std::abs(result[c] - (c == expected ? 1.0 : 0.0)));
    }
    std::cout << "]  expected class " << expected << ", max deviation from one-hot " << max_dev << std::endl;
    const bool ok = max_dev < 0.1;
    std::cout << (ok ? "PASS" : "FAIL") << std::endl;
    return ok ? 0 : 1;
}

int main() {
    try {
        return RunCPkNNSystem();
    } catch (const std::exception& e) {
        std::cerr << "Runtime Error: " << e.what() << std::endl;
        return 1;
    }
}
