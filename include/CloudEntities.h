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
};