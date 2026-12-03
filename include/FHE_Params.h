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
    usint ring_dim = 16384;
    int scale_bits = 50; 
    int mult_depth = 21; 

    // ApproxLT 校準參數 
    double tau = 1.0;
    double tau_inv = 1.0;
    double alpha1 = 0.999;
    double alpha3 = -0.330;
    
    // 演算法參數
    int k_nearest = 5;
    int k_out_local = 10;
    int num_classes = 10; 
};

// --------------------------------------------------------
// B. 數據結構：加密記錄與金鑰
// --------------------------------------------------------

struct EncryptedRecord {
    int id; // 明文 ID，方便 Debug 用
    
    // ★★★ 關鍵欄位 (配合 RealDataExp.cpp) ★★★
    Ciphertext<Element> ct_features; // 特徵向量 (對應 ct_x)
    Ciphertext<Element> ct_label;    // 類別標籤 (對應 ct_y)
    Ciphertext<Element> ct_distance; // 距離密文 (Batching 用)
};

// 實體金鑰結構 (Entity Keys)
struct EntityKeys {
    PublicKey<Element> pk;
    PrivateKey<Element> sk;   
    
    EvalKey<Element> relin_key; 
    std::map<usint, EvalKey<Element>> rot_keys;
    
    bool isValid() const {
        return pk != nullptr && sk != nullptr;
    }
};

// 類型別名
using CiphertextVector = std::vector<Ciphertext<Element>>;
using EncryptedRecordVector = std::vector<EncryptedRecord>;

// PRE 鍵
using ReEncryptionKey = EvalKey<Element>;