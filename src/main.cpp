// src/main.cpp
#include "../include/CloudEntities.h"
#include "../include/KeyManager.h"
#include "../include/Querist.h"
#include <iostream>
#include <map>
#include <vector>
#include <stdexcept>
#include <algorithm>

// 輔助函數：處理明文數據的編碼、加密 (Data Owner's tool)
Ciphertext<DCRTPoly> EncryptVector(
    const CryptoContext<DCRTPoly>& cc, 
    const PublicKey<DCRTPoly>& pk, 
    const std::vector<double>& data_vector) 
{
    // 這裡應包含數據標準化和編碼邏輯
    Plaintext plaintext = cc->MakeCKKSPackedPlaintext(data_vector);
    
    // 使用目標 Cloud 的公鑰 pk 進行 PKE 加密
    Ciphertext<DCRTPoly> ct = cc->Encrypt(pk, plaintext);

    return ct;
}

void RunCPkNNSystem() {
    
    // --- 0. 參數設定 (終極方案: Ring 32768 + 金鑰瘦身) ---
    FHEParams params;

    // 1. 恢復標準高精度 (因為 Ring 變大了，我們有足夠空間)
    params.scale_bits = 40;      
    
    // 2. 深度設定 34 (確保 ArgMax 跑得完)
    params.mult_depth = 38;      
    
    // 3. ★關鍵★：開啟 32768 Ring Dimension
    // 這能容納 >1500 bits 的模數，解決 "approximation error" 解密失敗的問題
    params.ring_dim = 32768;     

    // 4. 正規化參數
    params.tau_inv = 1.0; // 0.125

    std::vector<std::string> cloud_ids = {"CloudA", "CloudB"}; 
    const std::string coord_id = "Coordinator";
    const std::string querist_id = "Querist";
    
    // 數據模擬
    std::vector<double> query_data = {0.5, -0.2, 1.0, 0.0}; 
    std::vector<double> dataset_x_mock = {0.1, 0.2, 0.3, 0.4}; 
    std::vector<double> dataset_y_mock = {0.0, 1.0, 0.0};      
    std::vector<double> dataset_norm_mock = {0.3};             
    
    // --------------------------------------------------------
    // 1. 系統初始化 (KeyManager)
    // --------------------------------------------------------
    KeyManager km(params);
    CryptoContext<DCRTPoly> cc = km.getContext();

    // ★★★ 限制旋轉金鑰數量 (省記憶體關鍵) ★★★
    // 原本 slots 是 16384，產生所有 2 的冪次金鑰會爆記憶體
    // 實際上我們只用到比較小的旋轉 (例如 Bitonic Sort 內)，1024 綽綽有餘
    // 注意：這個 rot_list 只是為了傳給 KeyManager (如果需要的話)，
    // 但我們現在透過 generateSingleKeyPair 內部邏輯控制比較安全。
    
    // --------------------------------------------------------
    // 2. 金鑰生成與分發 (改為手動控制，不使用 generateAllEntityKeys)
    // --------------------------------------------------------
    std::cout << "--- KM: Generating Keys (Optimized for RAM) ---" << std::endl;

    // 2.1 Querist: 不需要運算，設為 false (省下巨大的 Relin/Rot Key)
    km.generateSingleKeyPair(querist_id, false); 

    // 2.2 Coordinator: 需要運算 (Bitonic Sort, Aggregation)，設為 true
    km.generateSingleKeyPair(coord_id, true);

    // 2.3 Clouds: 需要運算 (Inner Product, Distance)，設為 true
    for (const auto& id : cloud_ids) {
        km.generateSingleKeyPair(id, true);
    }

    // 生成 PRE Key (Coord -> Querist)
    ReEncryptionKey rk_final = km.generateReKey(coord_id, querist_id); 
    
    // --------------------------------------------------------
    // 3. 實體建構與數據載入
    // --------------------------------------------------------
    
    // Querist
    Querist querist(cc, km.getEntityKeys(querist_id));
    
    // Coordinator
    Coordinator coordinator(cc, params, km.getPublicKey(coord_id), coord_id);
    coordinator.registerFinalReKey(querist_id, rk_final);
    
    // Data Clouds
    std::vector<DataCloud> clouds;
    for (const auto& id : cloud_ids) {
        clouds.emplace_back(cc, params, km.getPublicKey(id), id);
        
        // 3.1. PRE Key Distribution
        ReEncryptionKey rk_to_coord = km.generateReKey(id, coord_id);
        clouds.back().registerReKey(coord_id, rk_to_coord);
        
        // 3.2. Data Owner 模擬
        EncryptedRecord rec = {
            EncryptVector(cc, clouds.back().getPublicKey(), dataset_x_mock),
            EncryptVector(cc, clouds.back().getPublicKey(), dataset_y_mock)
        };
        Ciphertext<DCRTPoly> ct_norm = EncryptVector(cc, clouds.back().getPublicKey(), dataset_norm_mock);
        
        clouds.back().loadEncryptedData({rec}, {ct_norm}); 
    }

    // --------------------------------------------------------
    // 4. 運行查詢流程 (Stage 1 - 4)
    // --------------------------------------------------------
    std::map<std::string, std::vector<EncryptedRecord>> all_candidates;

    // Stage 1 & 2
    std::cout << "\n--- Starting Query Execution (Stage 1 & 2) ---" << std::endl;
    for (auto& cloud : clouds) {
        Ciphertext<DCRTPoly> ct_query = querist.encryptQuery(query_data, cloud.getPublicKey()); 
        all_candidates[cloud.getCloudId()] = cloud.performLocalkNN(ct_query, coord_id);
    }
    
    // Stage 3
    std::cout << "\n--- Starting Global Aggregation (Stage 3) ---" << std::endl;
    Ciphertext<DCRTPoly> ct_final = coordinator.aggregateAndVote(all_candidates, querist_id); 
    
    // Stage 4
    std::cout << "\n--- Final Decryption (Stage 4) ---" << std::endl;
    std::vector<double> final_result = querist.decryptResult(ct_final);
    
    std::cout << "CP-kNN System simulation finished." << std::endl;
    std::cout << "Final Classification Vector: [ ";
    for(auto v : final_result) std::cout << v << " ";
    std::cout << "]" << std::endl;
}

int main() {
    try {
        RunCPkNNSystem();
    } catch (const std::exception& e) {
        std::cerr << "Runtime Error: " << e.what() << std::endl;
        std::cerr << "--- Simulation Aborted ---" << std::endl;
    }
    return 0;
}