// src/KeyManager.cpp
// 由於您在 FHE_Params.h 中修正了路徑，這裡使用相對路徑
#include "../include/KeyManager.h" 
#include "../include/onehot_argmax.h"
#include "../include/simd_topk.h"
#include <stdexcept>
#include <algorithm>
#include <set>

// --------------------------------------------------------
// KeyManager::Constructor - 初始化 FHE CryptoContext
// --------------------------------------------------------
KeyManager::KeyManager(const FHEParams& p) : params(p) {
    
    // 1. 定義 CKKS RNS 參數
    CCParams<CryptoContextCKKSRNS> parameters;
    
    // 修正：使用正確的 API 名稱
    parameters.SetScalingModSize(params.scale_bits); 
    parameters.SetMultiplicativeDepth(params.mult_depth);
    if (params.ring_dim) {  // 0: let OpenFHE choose the ring for the security level
        parameters.SetRingDim(params.ring_dim);
    }
    parameters.SetSecurityLevel(SecurityLevel::HEStd_128_classic); 

    // ★★★ 新增這一行：關閉安全檢查，允許使用 16384 ★★★
    if (!params.secure) {
        parameters.SetSecurityLevel(HEStd_NotSet);
    }

    // HYBRID is required for CKKS proxy re-encryption to decrypt correctly (BV failed 10/10, see README).
    parameters.SetKeySwitchTechnique(HYBRID);

    // ★★★ 新增這一行：加大首項模數 ★★★
    // 預設通常跟 scale_bits 一樣 (約 30)，但經過深層運算後噪音很大。
    // 我們把它設為 60，給解密預留足夠的「緩衝區」。
    parameters.SetFirstModSize(60);

    if (params.simd_slots) {
        simdtopk::CheckParams(params);
        parameters.SetBatchSize(params.simd_slots);
        parameters.SetPREMode(INDCPA);  // the only PRE mode OpenFHE offers for CKKS
        parameters.SetSecretKeyDist(UNIFORM_TERNARY);
        parameters.SetScalingTechnique(FLEXIBLEAUTO);
    }

    // 2. 建立並初始化上下文
     cc = GenCryptoContext(parameters);

    // OpenFHE 的 feature flag
    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    cc->Enable(PRE);
    if (params.simd_slots) {
        cc->Enable(FHE);
        cc->EvalBootstrapSetup(params.boot_level_budget, {0, 0}, params.simd_slots);
    }
    // 3. 執行 CKKS 參數生成 (OpenFHE 自動在 KeyGen 中生成，這裡可以移除或保留，但 KeyGen() 才是主要調用)
    // cc->GenerateKeys(); 
    
    std::cout << "\n--- KM: FHE CryptoContext Initialized ---" << std::endl;
}

// --------------------------------------------------------
// KeyManager::generateSingleKeyPair (輔助函數)
// --------------------------------------------------------
// KeyManager::generateSingleKeyPair (輔助函數)
// --------------------------------------------------------
EntityKeys KeyManager::generateSingleKeyPair(const std::string& id, bool genAuxKeys) {
    EntityKeys keys;
    
    // 1. 生成公私鑰對
    KeyPair<Element> kp = cc->KeyGen(); 
    keys.pk = kp.publicKey;
    keys.sk = kp.secretKey;
    
    // 2. 生成乘法金鑰 (Relinearization Key)
    // 這是解決 "Call EvalMultKeyGen()..." 錯誤的關鍵

    // ★★★ 瘦身關鍵：只在需要時生成輔助金鑰 ★★★
    if (genAuxKeys) {
        // 2. 生成乘法金鑰 (Relin Key)
        cc->EvalMultKeyGen(keys.sk);

        // 3. 生成旋轉金鑰 (Rotation Keys) - 瘦身版
        std::vector<int> rot_list;
        // 原本是用 slots (16384)，現在我們限制只生成到 1024
        // 這對於你的模擬數據量 (Bitonic Sort N=4~8) 綽綽有餘，且大幅省記憶體
        int max_rot = 1024; 
        for (int i = 1; i < max_rot; i *= 2) {
            rot_list.push_back(i);
        }
        
        // 額外加上負向旋轉 (如果有用到的話，Bitonic有時會用到，保險起見加 -1, -2)
        // 這裡先只加正向，通常夠用
        
        cc->EvalRotateKeyGen(keys.sk, rot_list);
        std::cout << "KM: Generated AuxKeys (Relin/Rot up to " << max_rot << ") for " << id << std::endl;
    } else {
        std::cout << "KM: Skipped AuxKeys for " << id << " (Save RAM)" << std::endl;
    }
    //★★★ 關鍵修正：將金鑰存入內部 Map ★★★
    // 你的 KeyManager 標頭檔裡應該有一個 map 變數，通常叫 entity_keys 或 keys
    // 請依照你的 KeyManager.h 裡的名稱（如果是 all_keys 就改 all_keys）
    
    entity_keys[id] = keys;  // <--- 加上這一行！

    return keys;
    
    // cc->EvalMultKeyGen(keys.sk);

    // // 3. 生成旋轉金鑰 (Rotation Keys)
    // // 這是為了支援 InnerProduct 中的 RotSum 運算
    // std::vector<int> rot_list;
    // usint slots = cc->GetRingDimension() / 2;
    // // 生成 1, 2, 4, 8... 直到 slots/2 的所有 2 的冪次
    // for (usint i = 1; i < slots; i *= 2) {
    //     rot_list.push_back(i);
    // }
    
    // // 為這把私鑰生成對應的旋轉金鑰
    // cc->EvalRotateKeyGen(keys.sk, rot_list);

    // std::cout << "KM: Generated KeyPair + AuxKeys (Relin/Rot) for " << id << std::endl;
    // return keys;
}

// --------------------------------------------------------
// KeyManager::generateAllEntityKeys (核心邏輯)
// --------------------------------------------------------
// 邏輯保持不變，因為變量名稱和類型已在 FHE_Params.h 和 generateSingleKeyPair 中修正
void KeyManager::generateAllEntityKeys(
    const std::vector<std::string>& cloud_ids, 
    const std::string& coordinator_id, 
    const std::string& querist_id) 
{
    std::cout << "\n--- KM: Generating All Entity Keys ---" << std::endl;

    // ... (省略邏輯) ...

    // 1. 生成 Querist 的金鑰
    entity_keys[querist_id] = generateSingleKeyPair(querist_id);

    // 2. 生成 Coordinator 的金鑰
    entity_keys[coordinator_id] = generateSingleKeyPair(coordinator_id);

    // 3. 生成所有 Data Clouds 的金鑰
    for (const auto& id : cloud_ids) {
        entity_keys[id] = generateSingleKeyPair(id);
    }
}

// --------------------------------------------------------
// KeyManager::generateReKey (PRE 核心邏輯)
// --------------------------------------------------------
// 修正：使用 Element 類型
ReEncryptionKey KeyManager::generateReKey(const std::string& source_id, const std::string& dest_id) {
    
    if (!entity_keys.count(source_id) || !entity_keys.count(dest_id)) {
        throw std::runtime_error("KeyManager Error: Source or Destination entity ID not found.");
    }
    
    // 修正：使用 Element 類型
    PrivateKey<Element> sk_source = entity_keys.at(source_id).sk;

    PublicKey<Element> pk_dest = entity_keys.at(dest_id).pk;
    
    // OpenFHE 實際 PRE 呼叫
    ReEncryptionKey rk = cc->ReKeyGen(sk_source, pk_dest);
    
    std::string rk_id = source_id + "->" + dest_id;
    std::cout << "KM: Generated PRE Key: " << rk_id << std::endl;
    
    return rk;
}

// --------------------------------------------------------
// KeyManager::generateFHEAuxKeys (Rotation/Relin Keys)
// --------------------------------------------------------
void KeyManager::generateFHEAuxKeys(const std::string& source_id, const std::vector<int>& rot_list) {
    
    if (!entity_keys.count(source_id)) {
        throw std::runtime_error("KeyManager Error: Source entity ID not found for Aux Keys.");
    }
    // 修正：使用 Element 類型
    PrivateKey<Element> sk_source = entity_keys.at(source_id).sk;


    // 1. Relinearization Key (用於每次乘法後的線性化)
    cc->EvalMultKeyGen(sk_source); 

    // 2. Rotation Keys (用於 RotSum, QuickSelect, Bitonic Sort 的 shuffle)
    cc->EvalRotateKeyGen(sk_source, rot_list); 

    std::cout << "KM: Generated FHE Aux Keys (Relin/Rot) using " << source_id << "'s SK." << std::endl;
    std::cout << "KM: Aux Keys injected into CryptoContext." << std::endl;
}

// --------------------------------------------------------
// SIMD Bitonic top-K (include/simd_topk.h)
// --------------------------------------------------------
void KeyManager::generateSimdCloudKeys(const std::string& id) {
    if (!params.simd_slots) {
        throw std::runtime_error("KeyManager Error: FHEParams::simd_slots is 0.");
    }
    if (!entity_keys.count(id)) {
        generateSingleKeyPair(id, false);
    }
    const PrivateKey<Element> sk = entity_keys.at(id).sk;
    std::set<int> rotations;
    for (const auto& layer : simdtopk::Schedule(params.simd_slots, params.k_out_local)) {
        rotations.insert(static_cast<int>(layer.h));
        rotations.insert(-static_cast<int>(layer.h));
    }
    cc->EvalMultKeyGen(sk);
    cc->EvalRotateKeyGen(sk, std::vector<int>(rotations.begin(), rotations.end()));
    cc->EvalBootstrapKeyGen(sk, params.simd_slots);
    std::cout << "KM: Generated SIMD top-K keys for " << id << std::endl;
}

void KeyManager::generateSimdCoordinatorKeys(const std::string& id, uint32_t num_clouds) {
    if (!params.simd_slots) {
        throw std::runtime_error("KeyManager Error: FHEParams::simd_slots is 0.");
    }
    if (!entity_keys.count(id)) {
        generateSingleKeyPair(id, false);
    }
    const PrivateKey<Element> sk = entity_keys.at(id).sk;
    const int      C = params.num_classes, K = params.k_out_local;
    const uint32_t n = simdtopk::NextPow2(num_clouds * K);
    std::set<int>  rotations;
    for (int h = 1; h < static_cast<int>(n); h *= 2) {  // sort, and collecting the votes
        rotations.insert(h);
        rotations.insert(-h);
    }
    for (uint32_t m = 1; m < num_clouds; ++m) {  // merging the clouds' blocks
        rotations.insert(-K * static_cast<int>(m));
    }
    for (int c = 1; c <= C; ++c) {  // votes into slots 0..C-1, ArgMax
        rotations.insert(-c);
        if (c < C) {
            rotations.insert(c);
        }
    }
    cc->EvalMultKeyGen(sk);
    cc->EvalRotateKeyGen(sk, std::vector<int>(rotations.begin(), rotations.end()));
    cc->EvalBootstrapKeyGen(sk, params.simd_slots);
    std::cout << "KM: Generated SIMD coordinator keys for " << id << std::endl;
}

void KeyManager::releaseEvalKeys(const std::string& id) {
    const std::string tag = entity_keys.at(id).sk->GetKeyTag();
    CryptoContextImpl<Element>::ClearEvalMultKeys(tag);
    CryptoContextImpl<Element>::ClearEvalAutomorphismKeys(tag);
}

// Rotation keys for Coordinator::ParallelTreeArgMax
void KeyManager::generateArgMaxKeys(const std::string& id) {
    cc->EvalRotateKeyGen(entity_keys.at(id).sk, onehot::RotationsNeeded(params.num_classes));
    std::cout << "KM: Generated ArgMax rotation keys for " << id << std::endl;
}
