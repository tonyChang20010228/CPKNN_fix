// src/Querist.cpp
#include "../include/Querist.h" 
#include "../include/simd_topk.h"
#include <iostream>
#include <algorithm>
#include <cmath>

// --------------------------------------------------------
// Querist::encryptQuery - 查詢加密
// --------------------------------------------------------
Ciphertext<DCRTPoly> Querist::encryptQuery(
    const std::vector<double>& query_vector, 
    const PublicKey<DCRTPoly>& dest_pk) 
{
    // 1. 檢查目標公鑰是否有效
    if (!dest_pk) {
        throw std::runtime_error("Querist Error: Destination public key is null.");
    }

    // 2. 數據編碼 (Encoding)
    // 查詢向量必須被編碼到 FHE 槽位中。我們使用 Lattigo 的原生編碼器
    Plaintext plaintext = cc->MakeCKKSPackedPlaintext(query_vector);
    
    // 3. 加密 (Encryption)
    // 使用目標實體 (Cloud_i) 的公鑰進行 PKE 加密
    Ciphertext<DCRTPoly> ct_query = cc->Encrypt(dest_pk, plaintext);

    std::cout << "Querist: Query vector encrypted using destination public key." << std::endl;
    return ct_query;
}

// --------------------------------------------------------
// Querist::encryptSimdQuery
// --------------------------------------------------------
CiphertextVector Querist::encryptSimdQuery(const std::vector<int>& query, const PublicKey<DCRTPoly>& dest_pk,
                                           const FHEParams& params) {
    if (!dest_pk) {
        throw std::runtime_error("Querist Error: Destination public key is null.");
    }
    const double   scale = simdtopk::FeatureScale(params);
    const uint32_t slots = params.simd_slots;
    CiphertextVector out;
    for (uint32_t first = 0; first < query.size(); first += slots) {
        const uint32_t count  = std::min<uint32_t>(slots, query.size() - first);
        const uint32_t period = simdtopk::NextPow2(count);
        const int      level  = params.mult_depth - simdtopk::QueryLevels(count);
        if (level < 0) {
            throw std::runtime_error("Querist Error: mult_depth is too small for this number of features.");
        }
        std::vector<double> v(slots, 0.0);
        for (uint32_t s = 0; s < slots; ++s) {
            if (s % period < count) {
                v[s] = query[first + s % period] * scale;
            }
        }
        out.push_back(cc->Encrypt(dest_pk, cc->MakeCKKSPackedPlaintext(v, 1, level)));
    }
    return out;
}

// --------------------------------------------------------
// Querist::decryptResult - 結果解密
// --------------------------------------------------------
std::vector<double> Querist::decryptResult(const Ciphertext<DCRTPoly>& ct_result) 
{
    // 1. 檢查私鑰是否有效
    if (!keys.sk) {
        throw std::runtime_error("Querist Error: Private key is null. Cannot decrypt.");
    }
    
    // 2. 解密 (Decryption)
    Plaintext plaintext;
    // 使用 Querist 自己的私鑰進行解密
    cc->Decrypt(keys.sk, ct_result, &plaintext);
    
    // 3. 解碼 (Decoding)
    // 將解密後的 Plaintext 解碼回 double 向量
    // 修正：使用 OpenFHE 的 GetRealPackedValue() 函式獲取向量
    std::vector<double> result_vector = plaintext->GetRealPackedValue();
    
    // 由於最終結果是 One-Hot 向量，我們通常需要找出最大值對應的索引作為分類結果
    size_t result_class = 0;
    double max_vote = -1.0;
    
    if (!result_vector.empty()) {
        for (size_t i = 0; i < result_vector.size(); ++i) {
            // 由於是近似計算，結果可能會有微小誤差 (例如 0.9999 vs 1.0001)
            if (result_vector[i] > max_vote) {
                max_vote = result_vector[i];
                result_class = i;
            }
        }
    }
    
    std::cout << "Querist: Final result decrypted. Classified Index: " << result_class << " (Vote Count: " << max_vote << ")" << std::endl;
    return result_vector; // 返回原始向量，讓調用者決定如何處理
}