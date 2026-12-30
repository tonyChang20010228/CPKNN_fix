// include/CPkNN/KeyManager.h
#pragma once

#include "FHE_Params.h" 

using Element = DCRTPoly; 
using namespace lbcrypto;

// --------------------------------------------------------
// A. KeyManager 類別 (KM / HSM)
// --------------------------------------------------------

class KeyManager {
private:
    CryptoContext<DCRTPoly> cc;
    FHEParams params;
    std::map<std::string, EntityKeys> entity_keys; // 安全地儲存所有實體的金鑰對

    // 輔助函數
    //EntityKeys generateSingleKeyPair(const std::string& id);
    // include/CPkNN/KeyManager.h
    //EntityKeys generateSingleKeyPair(const std::string& id, bool genAuxKeys = true);

public:
    KeyManager(const FHEParams& p);

    // 獲取上下文
    CryptoContext<DCRTPoly> getContext() const { return cc; }
    
    // 生成所有實體金鑰，並將 pk/sk 存入 Map (Chapter 5.2.1)
    void generateAllEntityKeys(
        const std::vector<std::string>& cloud_ids, 
        const std::string& coordinator_id, 
        const std::string& querist_id);

    // 生成並註冊 PRE 重加密金鑰 (rk_{source -> dest}) (Chapter 5.2.1)
    ReEncryptionKey generateReKey(const std::string& source_id, const std::string& dest_id);
    
    // 生成 FHE 輔助金鑰 (Relinearization Key 和 Rotation Keys)
    void generateFHEAuxKeys(const std::string& source_id, const std::vector<int>& rot_list);

    // Rotation keys the one-hot ArgMax needs (1..C-1 and -C); call for the coordinator.
    void generateArgMaxKeys(const std::string& id);
    
    // SIMD Bitonic top-K (FHEParams::simd_slots > 0): exactly the evaluation keys the role needs, for the key pair
    // of generateSingleKeyPair(id, false), which is created here if it does not exist yet.
    void generateSimdCloudKeys(const std::string& id);
    void generateSimdCoordinatorKeys(const std::string& id, uint32_t num_clouds);

    // Frees the evaluation keys of one party; its key pair and re-encryption keys stay valid. At 128 bits the
    // evaluation keys of one party take about 30 GB, so parties sharing a machine must run one after another.
    void releaseEvalKeys(const std::string& id);

    // 獲取特定實體的金鑰組 (用於傳遞公鑰給其他實體，並在 KM 內部獲取 sk)
    EntityKeys getEntityKeys(const std::string& id) const {
        return entity_keys.at(id);
    }
    // 新增：獲取特定實體的公鑰 (用於分發給 DataCloud/Coordinator)
    PublicKey<Element> getPublicKey(const std::string& id) const {
        return entity_keys.at(id).pk;
    }
    // ★★★ 請將它貼上(Paste) 到 public 區域這裡 ★★★
    EntityKeys generateSingleKeyPair(const std::string& id, bool genAuxKeys = true);
};