// include/CPkNN/FHE_Params.h
// include/FHE_Params.h
#pragma once

#include "openfhe.h"


#include <vector>
#include <map>
#include <string>
#include <iostream>

using namespace lbcrypto;
using Element = DCRTPoly; // 統一 Element 類型

// --------------------------------------------------------
// A. 參數結構：FHEParams
// --------------------------------------------------------

struct FHEParams {
    usint ring_dim=16384;
    int scale_bits=40;
    int mult_depth=20;

    // ApproxLT 校準參數 
    double tau = 1.0;
    double tau_inv = 1.0;
    double alpha1 = 0.999;
    double alpha3 = -0.330;
    
    // 演算法參數
    int k_nearest = 5;
    int k_out_local = 10;
    int num_classes = 3;

    // Public range of the score ||x||^2 - 2<x,q>; the coordinator maps it to [0,1] before sorting.
    // Must be set by the caller (score_hi > score_lo). Scores outside it give wrong results silently.
    double score_lo = 0.0;
    double score_hi = 0.0;
};


// --------------------------------------------------------
// B. 數據結構：加密記錄與金鑰
// --------------------------------------------------------

// 加密記錄結構 (Encrypted Record)
struct EncryptedRecord {
    Ciphertext<Element> ct_d; // 使用 Element
    Ciphertext<Element> ct_y; // 使用 Element
};

// 實體金鑰結構 (Entity Keys)
struct EntityKeys {
    // 修正：使用 Element 別名，並確保是正確的 OpenFHE 類型
    PublicKey<Element> pk;
    PrivateKey<Element> sk;   // ★ 改成 PrivateKey
    
    // Relinearization Keys 和 Rotation Keys 通常不直接儲存於此，但為了符合您原結構保留
    EvalKey<Element> relin_key; 
    std::map<usint, EvalKey<Element>> rot_keys;
    
    // 輔助函式，用於檢查金鑰是否有效 (修正 pk/sk 檢查)
    bool isValid() const {
        return pk != nullptr && sk != nullptr;
    }
};

// 類型別名，讓程式碼更簡潔
using CiphertextVector = std::vector<Ciphertext<Element>>;
using EncryptedRecordVector = std::vector<EncryptedRecord>;

// 修正：PRE 鍵的 OpenFHE 類型。使用 EvalKey 替換 LPEKey
// LPEKey 在某些 OpenFHE 版本中已被 EvalKey 取代，用於通用的評估金鑰（包含PRE）
using ReEncryptionKey = EvalKey<Element>;