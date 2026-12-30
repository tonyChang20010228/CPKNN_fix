// include/CPkNN/Querist.h
#pragma once

#include "FHE_Params.h" // 包含 FHEParams, EncryptedRecord, EntityKeys

// --------------------------------------------------------
// B. Querist 類別 (查詢者)
// --------------------------------------------------------

class Querist {
private:
    CryptoContext<DCRTPoly> cc;
    EntityKeys keys; // 儲存 Querist 的 pk/sk

public:
    Querist(const CryptoContext<DCRTPoly>& context, const EntityKeys& entity_keys) 
        : cc(context), keys(entity_keys) {}

    // 加密查詢向量 ct_q (使用 Cloud_i 的 pk) (Chapter 5.3)
    Ciphertext<DCRTPoly> encryptQuery(
        const std::vector<double>& query_vector, 
        const PublicKey<DCRTPoly>& dest_pk);

    // Query for DataCloud::performSimdFilter: all integer features in one ciphertext (one per simd_slots features),
    // laid out as described at simdtopk::QueryLevels.
    CiphertextVector encryptSimdQuery(const std::vector<int>& query, const PublicKey<DCRTPoly>& dest_pk,
                                      const FHEParams& params);

    // 解密最終結果 (使用 Querist 的 sk) (Chapter 5.4.3)
    std::vector<double> decryptResult(const Ciphertext<DCRTPoly>& ct_result);
    
    // 獲取 Querist 的公鑰 (用於讓 Coordinator 進行最終的 ReKeyGen)
    PublicKey<DCRTPoly> getPublicKey() const {
        return keys.pk;
    }
};