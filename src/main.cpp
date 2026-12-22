// src/main.cpp
// Smallest end-to-end run of the protocol roles: 2 clouds with 2 records each, k=3, 3 classes.
// The result is checked against plaintext k-NN; exit code 1 on mismatch.
// The local filter is still a placeholder: it keeps everything only because K_out equals the cloud size.
#include "../include/CloudEntities.h"
#include "../include/KeyManager.h"
#include "../include/Querist.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <stdexcept>
#include <vector>

namespace {

// DataCloud::performLocalkNN sums slots with rotations 1..512, so records and queries
// are repeated with period 1024: every slot then holds the full inner product.
std::vector<double> Tile(const std::vector<double>& v, size_t slots) {
    std::vector<double> out(slots, 0.0);
    for (size_t s = 0; s < slots; ++s) {
        if (s % 1024 < v.size()) {
            out[s] = v[s % 1024];
        }
    }
    return out;
}

Ciphertext<DCRTPoly> EncryptVector(const CryptoContext<DCRTPoly>& cc, const PublicKey<DCRTPoly>& pk,
                                   const std::vector<double>& v) {
    return cc->Encrypt(pk, cc->MakeCKKSPackedPlaintext(v));
}

struct Record {
    std::vector<double> x;  // features in [0,1]
    int                 label;
};

double Score(const std::vector<double>& x, const std::vector<double>& q) {
    double s = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        s += x[i] * x[i] - 2 * x[i] * q[i];
    }
    return s;
}

}  // namespace

int RunCPkNNSystem() {
    // --- 0. parameters (not 128-bit secure, see README) ---
    FHEParams params;
    params.ring_dim    = 32768;
    params.scale_bits  = 45;
    params.mult_depth  = 52;
    params.k_nearest   = 3;
    params.k_out_local = 2;
    params.num_classes = 3;

    const std::vector<double> query = {0.5, 0.2, 0.8, 0.1};
    const std::map<std::string, std::vector<Record>> data = {
        {"CloudA", {{{0.9, 0.9, 0.1, 0.9}, 0}, {{0.5, 0.2, 0.8, 0.1}, 1}}},
        {"CloudB", {{{0.1, 0.8, 0.2, 0.6}, 2}, {{0.2, 0.4, 0.6, 0.3}, 1}}},
    };
    // public bound for features and query in [0,1]^d: -d <= ||x||^2 - 2<x,q> <= d
    params.score_lo = -static_cast<double>(query.size());
    params.score_hi = static_cast<double>(query.size());

    const std::string coord_id   = "Coordinator";
    const std::string querist_id = "Querist";

    // --- 1. keys ---
    KeyManager km(params);
    CryptoContext<DCRTPoly> cc = km.getContext();
    const size_t slots = cc->GetRingDimension() / 2;

    km.generateSingleKeyPair(querist_id, false);
    km.generateSingleKeyPair(coord_id, true);
    km.generateArgMaxKeys(coord_id);
    for (const auto& kv : data) {
        km.generateSingleKeyPair(kv.first, true);
    }

    // --- 2. roles and data ---
    Querist querist(cc, km.getEntityKeys(querist_id));
    Coordinator coordinator(cc, params, km.getPublicKey(coord_id), coord_id);
    coordinator.registerFinalReKey(querist_id, km.generateReKey(coord_id, querist_id));

    std::vector<DataCloud> clouds;
    for (const auto& kv : data) {
        const std::string& id = kv.first;
        clouds.emplace_back(cc, params, km.getPublicKey(id), id);
        clouds.back().registerReKey(coord_id, km.generateReKey(id, coord_id));

        std::vector<EncryptedRecord> records;
        std::vector<Ciphertext<DCRTPoly>> norms;
        for (const auto& r : kv.second) {
            std::vector<double> onehot(slots, 0.0);
            onehot[r.label] = 1.0;
            records.push_back({EncryptVector(cc, km.getPublicKey(id), Tile(r.x, slots)),
                               EncryptVector(cc, km.getPublicKey(id), onehot)});
            double norm = 0;
            for (double v : r.x) {
                norm += v * v;
            }
            norms.push_back(EncryptVector(cc, km.getPublicKey(id), std::vector<double>(slots, norm)));
        }
        clouds.back().loadEncryptedData(records, norms);
    }

    // --- 3. query ---
    std::map<std::string, std::vector<EncryptedRecord>> candidates;
    for (auto& cloud : clouds) {
        auto ct_query = querist.encryptQuery(Tile(query, slots), cloud.getPublicKey());
        candidates[cloud.getCloudId()] = cloud.performLocalkNN(ct_query, coord_id);
    }
    auto ct_final = coordinator.aggregateAndVote(candidates, querist_id);
    std::vector<double> result = querist.decryptResult(ct_final);

    // --- 4. compare with plaintext k-NN ---
    std::vector<std::pair<double, int>> scored;
    for (const auto& kv : data) {
        for (const auto& r : kv.second) {
            scored.push_back({Score(r.x, query), r.label});
        }
    }
    std::sort(scored.begin(), scored.end());
    std::vector<int> votes(params.num_classes, 0);
    for (int i = 0; i < params.k_nearest; ++i) {
        votes[scored[i].second]++;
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
