import numpy as np
from sklearn.datasets import load_digits
from sklearn.preprocessing import MinMaxScaler
import os

def export_real_data():
    # 1. 載入 Digits 資料集 (N=1797, d=64)
    print("📥 Loading 'Digits' dataset from sklearn...")
    digits = load_digits()
    X = digits.data
    y = digits.target
    
    print(f"   Original Shape: {X.shape}")
    print(f"   Classes: {np.unique(y)}")

    # 2. 資料正規化 (Normalization) -> 縮放到 [0, 1]
    # kNN 計算距離時，如果不正規化，數值大的特徵會主導結果
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    # 3. 確保輸出目錄存在
    output_dir = "src/data"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 4. 寫入檔案 (格式: Label Feature1 Feature2 ... Feature64)
    output_file = f"{output_dir}/digits.txt"
    print(f"💾 Saving to {output_file} ...")
    
    with open(output_file, 'w') as f:
        # 寫入檔頭資訊 (N, Dim)
        f.write(f"{X.shape[0]} {X.shape[1]}\n")
        
        for i in range(X.shape[0]):
            # 先寫 Label
            line = [str(y[i])]
            # 再寫 64 個特徵
            line.extend([f"{val:.6f}" for val in X_scaled[i]])
            f.write(" ".join(line) + "\n")
            
    print("✅ Done! Data is ready for C++.")

if __name__ == "__main__":
    try:
        import sklearn
    except ImportError:
        print("❌ 需要安裝 scikit-learn。請執行: pip install scikit-learn")
        exit(1)
        
    export_real_data()