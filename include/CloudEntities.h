// include/CPkNN/CloudEntities.h
#pragma once

#include "FHE_Params.h" // 包含所有 FHE/數據結構

// --------------------------------------------------------
// C. DataCloud 類別 (資料雲)
// --------------------------------------------------------

class DataCloud {
protected:
    CryptoContext<DCRTPoly> cc;
    FHEParams params;
    PublicKey<DCRTPoly> pk_cloud;
    std::string cloud_id;
    
    // 數據存儲 (模擬) - 應由 DataOwner 上傳後存儲
    std::vector<EncryptedRecord> ct_dataset;
    std::vector<Ciphertext<DCRTPoly>> ct_dataset_norms; // 加密範數
    
    std::map<std::string, ReEncryptionKey> rk_out_map; // rk_{cloud -> coordinator}

    std::function<void(size_t, size_t, const Ciphertext<DCRTPoly>&, const CiphertextVector&)> on_simd_layer;

    // --- 核心 FHE 輔助函數 (Single-Cloud) ---
    // Inner Product: ct_x * ct_q -> RotSum (Chapter 5.3.1)
    Ciphertext<DCRTPoly> InnerProduct(const Ciphertext<DCRTPoly>& ct_x, const Ciphertext<DCRTPoly>& ct_q, const std::vector<int>& rot_list);
    
    // ApproxLT: 近似小於比較器 (Chapter 5.3.2)
    //Ciphertext<DCRTPoly> ApproxLT(const Ciphertext<DCRTPoly>& ct_a, const Ciphertext<DCRTPoly>& ct_b);
    
    Ciphertext<Element> HomomorphicPivotSelect(const EncryptedRecordVector& current_set, int current_round);
    Ciphertext<Element> SecureSum(const CiphertextVector& ct_mask_vector);
    Ciphertext<Element> HomomorphicPrefixSum(const Ciphertext<Element>& ct_packed_mask);

    // Homomorphic Quick-Select (Algorithm 2)
    std::vector<EncryptedRecord> HomomorphicQuickSelect(const std::vector<EncryptedRecord>& all_records, int k_out);
    
    std::vector<Ciphertext<Element>> PackEncryptedRecords(const std::vector<Ciphertext<Element>>& ciphertexts_in);
    std::vector<EncryptedRecord> HomomorphicPartitionByMask(const EncryptedRecordVector& current_set, 
                                                            const CiphertextVector& ct_mask_vector, 
                                                            const Ciphertext<Element>& ct_dir, 
                                                            int k_out);
    std::vector<EncryptedRecord> ExecutePermutation(const EncryptedRecordVector& current_set, 
                                                    const Ciphertext<Element>& ct_index_map,       
                                                    int k_out);

    // 1. 通用的奇次多項式運算 (論文核心: Component Polynomial)
    Ciphertext<DCRTPoly> EvaluateOddPoly(
        const Ciphertext<DCRTPoly>& ct_x, 
        const std::vector<double>& coeffs);

    // 2. 改良版 ApproxLT (使用複合多項式迭代)
    Ciphertext<DCRTPoly> ApproxLT(
        const Ciphertext<DCRTPoly>& ct_a, 
        const Ciphertext<DCRTPoly>& ct_b);

public:
    DataCloud(const CryptoContext<DCRTPoly>& context, const FHEParams& p, const PublicKey<DCRTPoly>& pk, const std::string& id);

    void registerReKey(const std::string& dest_id, const ReEncryptionKey& rk);
    void loadEncryptedData(const std::vector<EncryptedRecord>& data, const std::vector<Ciphertext<DCRTPoly>>& norms);
    const PublicKey<Element>& getPublicKey() const { return pk_cloud; }
    const std::string& getCloudId() const { return cloud_id; }
    // 核心計算：SingleCloud_kNN (Algorithm 2)
    std::vector<EncryptedRecord> performLocalkNN(
        const Ciphertext<DCRTPoly>& ct_query, 
        const std::string& coordinator_id);

    // --- SIMD Bitonic top-K (FHEParams::simd_slots), the current local filter, see include/simd_topk.h ---
    // Prepared once by the data owner under this cloud's public key. Slot j belongs to record j of this cloud:
    //   features(f) : x_jf * simdtopk::FeatureScale(params), 0 in unused slots
    //   labels[c]   : 1 where record j has class c
    //   global_ids  : index of record j among the total_records of all clouds (public, breaks distance ties)
    void loadSimdData(uint32_t num_features, CiphertextSource features, const CiphertextVector& labels,
                      const std::vector<uint32_t>& global_ids, uint32_t total_records);

    // distances -> oblivious top-k_out_local -> all other slots zeroed -> PRE to the coordinator.
    // query comes from Querist::encryptSimdQuery.
    SimdCandidates performSimdFilter(const CiphertextVector& query, const std::string& coordinator_id);

    // Called after every layer of performSimdFilter / aggregateAndVoteSimd (progress reports, tests); its time is
    // not counted in the statistics.
    using SimdLayerObserver = std::function<void(size_t layer, size_t layers, const Ciphertext<DCRTPoly>& ct_d,
                                                 const CiphertextVector& ct_y)>;
    void setSimdLayerObserver(SimdLayerObserver f) { on_simd_layer = std::move(f); }

    struct FilterStats {
        double expand_s = 0;  // performSimdFilter only: splitting the query into one ciphertext per feature
        double distance_s = 0, filter_s = 0, pre_s = 0;
        long bootstraps = 0;
        size_t stages = 0;
    };
    const FilterStats& lastFilterStats() const { return filter_stats; }

private:
    FilterStats filter_stats;

    uint32_t simd_features = 0, simd_total = 0;
    CiphertextSource simd_source;
    CiphertextVector simd_labels;
    std::vector<uint32_t> simd_ids;
};


// --------------------------------------------------------
// D. Coordinator 類別 (協調者)
// --------------------------------------------------------

class Coordinator : public DataCloud {
private:
    std::map<std::string, ReEncryptionKey> rk_final_map; // rk_{coordinator -> querist}

    // --- 核心 FHE 輔助函數 (Multi-Cloud) ---
    // CompareSwap (Chapter 5.4.2)
    // returns {smaller, larger}; distances in [0,1]
    std::pair<EncryptedRecord, EncryptedRecord> CompareSwap(const EncryptedRecord& rec_i, const EncryptedRecord& rec_j);
    
    // Bitonic Sort (Algorithm 7) (Chapter 5.4.2)
    std::vector<EncryptedRecord> BitonicTopK(const std::vector<EncryptedRecord>& merged_candidates, int k);
    
    // Parallel Tree ArgMax (Algorithm 8) (Chapter 5.4.3)
    Ciphertext<DCRTPoly> ParallelTreeArgMax(const Ciphertext<DCRTPoly>& ct_votes, int num_classes);

public:
    Coordinator(const CryptoContext<DCRTPoly>& context, const FHEParams& p, const PublicKey<DCRTPoly>& pk, const std::string& id)
        : DataCloud(context, p, pk, id) {}

    void registerFinalReKey(const std::string& dest_id, const ReEncryptionKey& rk);

    // 核心聚合：MultiCloud_kNN_Aggregation (Algorithm 11)
    Ciphertext<DCRTPoly> aggregateAndVote(
        const std::map<std::string, std::vector<EncryptedRecord>>& multi_cloud_candidates,
        const std::string& querist_id);

    // The aggregation for DataCloud::performSimdFilter outputs: the clouds' blocks are merged pairwise, keeping
    // the k_out_local smallest keys (simdtopk::CoordinatorSchedule) -> vote of the first k_nearest -> one-hot ArgMax
    // (ties -> lowest class) -> PRE.
    // Needs the keys of KeyManager::generateSimdCoordinatorKeys.
    Ciphertext<DCRTPoly> aggregateAndVoteSimd(const std::map<std::string, SimdCandidates>& candidates,
                                              const std::string& querist_id);

    struct MergeStats {
        double sort_s = 0, vote_s = 0, pre_s = 0;
        long bootstraps = 0;
        size_t stages = 0;
    };
    const MergeStats& lastMergeStats() const { return merge_stats; }

private:
    MergeStats merge_stats;
};