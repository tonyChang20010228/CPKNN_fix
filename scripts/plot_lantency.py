import matplotlib.pyplot as plt
import matplotlib.patches as patches

# 設定數據
# 根據您的描述：
# 1. Cloud Compute: 95.1%
# 2. Coordinator Merge: 4.0%
# 3. Client Overhead (Enc Query + Dec Result): < 1% (剩餘約 0.9%)
# 我們將剩餘的 0.9% 平均分配給 Enc Query 和 Dec Result (各 0.45%) 以利繪圖
segments = {
    'Enc Query': 0.45,
    'Cloud Compute': 95.1,
    'Coord Merge': 4.0,
    'Dec Result': 0.45
}

colors = {
    'Enc Query': '#9467bd',      # 紫色 (tab:purple)
    'Cloud Compute': '#1f77b4',  # 藍色 (tab:blue)
    'Coord Merge': '#8c564b',    # 棕色 (tab:brown)
    'Dec Result': '#e377c2'      # 粉紅 (tab:pink)
}

fig, ax = plt.subplots(figsize=(10, 3))

# 起始位置
left = 0
bar_height = 0.5

# 繪製堆疊長條圖
for label, value in segments.items():
    ax.barh(0, value, left=left, height=bar_height, label=label, color=colors[label], edgecolor='white')
    
    # 標註數值
    center_x = left + value / 2
    
    # 1. Cloud Compute (95.1%) - 顯示在中間，白色大字
    if label == 'Cloud Compute':
        ax.text(center_x, 0, f'{value}%', ha='center', va='center', color='white', fontsize=14, fontweight='bold')
    
    # 2. Coord Merge (4.0%) - 顯示在區塊內或上方
    elif label == 'Coord Merge':
        # 因為 4% 有點窄，我們標註在稍微上面一點，或用箭頭，這裡嘗試直接寫在區塊中央(如果字夠小)或上方
        # 為了清晰，我們標註在長條圖的右側區塊中心
        ax.text(center_x, 0, f'{value}%', ha='center', va='center', color='white', fontsize=10, fontweight='bold')

    # 3. Client Parts (<1%) - 這些太小了，通常不標示數字，或者用註解指向
    # 這裡我們為了不讓圖面太亂，選擇不標示極小的 <1%，因為視覺上幾乎看不見
    # 但如果您希望標示 "<1%"，可以加一個箭頭指向最左邊或最右邊
    
    left += value

# 針對 Client Overhead (<1%) 添加一個註解 (指向最左邊的 Enc Query)
# ax.annotate('Client < 1%', xy=(0.2, 0.25), xytext=(2, 0.6),
#             arrowprops=dict(facecolor='black', arrowstyle='->'), fontsize=10)

# 設定軸的範圍與標籤
ax.set_xlim(0, 100)
ax.set_ylim(-0.5, 0.5)
ax.set_xlabel('Percentage of Total Execution Time (%)', fontsize=12, fontweight='bold')
ax.set_yticks([]) # 隱藏 Y 軸刻度

# 設定 Legend (圖例) 放在下方
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.25), ncol=4, frameon=False, fontsize=10)

# 移除邊框 (Spines)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_visible(False)
# ax.spines['bottom'].set_visible(False)

plt.tight_layout()
plt.savefig('Fig2_Breakdown_Final.png', dpi=300, bbox_inches='tight')
plt.show()