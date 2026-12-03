import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 1. 輸入你剛剛跑出來的真實數據
# ==========================================
M = np.array([1, 2, 4, 6, 8, 10])

# Communication (MB) - Cloud to Coordinator
Comm_MB = np.array([1380.29, 2760.59, 5521.18, 8281.77, 11042.35, 13802.94])

# Latency (Seconds)
Lat_Serial   = np.array([125.15, 250.26, 500.47, 750.68, 1000.89, 1251.10])
Lat_Parallel = np.array([125.15, 125.20, 125.30, 125.40, 125.50,  125.60])

# ==========================================
# 2. 設定學術風格
# ==========================================
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({'font.size': 12, 'font.family': 'serif'})

# ==========================================
# 3. 繪製圖表 1: Computational Scalability (Latency)
# ==========================================
fig, ax1 = plt.subplots(figsize=(8, 6))

# 畫線
ax1.plot(M, Lat_Serial, 'r--o', label='Serial Emulation (Measured)', linewidth=2, markersize=8)
ax1.plot(M, Lat_Parallel, 'g-^', label='Parallel Execution (Projected)', linewidth=2, markersize=8)

# 設定標籤
ax1.set_xlabel('Number of Data Clouds ($M$)', fontsize=14)
ax1.set_ylabel('End-to-End Latency (seconds)', fontsize=14)
ax1.set_title('Computational Scalability: Serial vs. Parallel', fontsize=16, pad=15)
ax1.legend(fontsize=12)
ax1.grid(True, linestyle='--', alpha=0.7)

# 加入註解 (Highlight the advantage)
ax1.annotate('Linear increase due to\nsingle-machine resource contention', 
             xy=(6, 750), xytext=(2, 900),
             arrowprops=dict(facecolor='black', arrowstyle='->'), fontsize=10)

ax1.annotate('Constant time in distributed setting\n(Ideal Scalability)', 
             xy=(8, 130), xytext=(4, 300),
             arrowprops=dict(facecolor='green', arrowstyle='->'), fontsize=10, color='green')

plt.tight_layout()
plt.savefig('Fig_Scalability_Latency.png', dpi=300)
print("Generated: Fig_Scalability_Latency.png")

# ==========================================
# 4. 繪製圖表 2: Communication Cost
# ==========================================
fig, ax2 = plt.subplots(figsize=(8, 6))

# 轉換成 GB 比較好讀
Comm_GB = Comm_MB / 1024.0

bar_colors = ['#4c72b0'] * len(M)
bars = ax2.bar(M, Comm_GB, color=bar_colors, width=1.2, alpha=0.9, label='Total Uplink Traffic')

# 設定標籤
ax2.set_xlabel('Number of Data Clouds ($M$)', fontsize=14)
ax2.set_ylabel('Total Cloud-to-Coordinator Traffic (GB)', fontsize=14)
ax2.set_title('Communication Overhead (Cloud $\\rightarrow$ Coordinator)', fontsize=16, pad=15)
ax2.set_xticks(M)
ax2.grid(axis='y', linestyle='--', alpha=0.7)

# 在柱狀圖上標示數值
for bar in bars:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height + 0.2,
             f'{height:.1f} GB',
             ha='center', va='bottom', fontsize=10, fontweight='bold')

# 加入防禦性註解 (Data Center Bandwidth)
ax2.text(1, 12, "Note: Traffic occurs within high-bandwidth\nData Center Networks (10Gbps+)", 
         fontsize=11, bbox=dict(facecolor='lightyellow', alpha=0.8))

plt.tight_layout()
plt.savefig('Fig_Scalability_Communication.png', dpi=300)
print("Generated: Fig_Scalability_Communication.png")