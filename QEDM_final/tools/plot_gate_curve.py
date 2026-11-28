import numpy as np
import matplotlib.pyplot as plt

# =========================
# 读取 gate 数据
# =========================
gate_path = r"D:\Quantum-Hybrid-Diffusion-Models-main\Quantum-Hybrid-Diffusion-Models-main\cifar10\gate_record_quantum.npy"

data = np.load(gate_path)

print("data shape:", data.shape)

# =========================
# 拆分数据
# =========================
t = data[:, 0]
g = data[:, 1]

# =========================
# timestep 聚合
# =========================
unique_t = sorted(np.unique(t))

g_mean = []
g_std = []

for step in unique_t:

    vals = g[t == step]

    g_mean.append(np.mean(vals))
    g_std.append(np.std(vals))

g_mean = np.array(g_mean)
g_std = np.array(g_std)

# =========================
# 平滑处理
# =========================
window = 7

kernel = np.ones(window) / window

g_mean_smooth = np.convolve(
    g_mean,
    kernel,
    mode='same'
)

g_std_smooth = np.convolve(
    g_std,
    kernel,
    mode='same'
)

# 边界修复
pad = window // 2

g_mean_smooth[:pad] = g_mean[:pad]
g_mean_smooth[-pad:] = g_mean[-pad:]

g_std_smooth[:pad] = g_std[:pad]
g_std_smooth[-pad:] = g_std[-pad:]

# =========================
# 绘图
# =========================
plt.figure(figsize=(8, 5))

# 主曲线
plt.plot(
    unique_t,
    g_mean_smooth,
    linewidth=2.5,
    label='Mean gate value'
)

# 标准差阴影
plt.fill_between(
    unique_t,
    g_mean_smooth - g_std_smooth,
    g_mean_smooth + g_std_smooth,
    alpha=0.2,
    label='Std'
)

# 坐标轴
plt.xlabel("Diffusion timestep", fontsize=13)
plt.ylabel("Gate value g", fontsize=13)

# 标题
plt.title(
    "Quantum Utilization Across Diffusion Process",
    fontsize=14
)

# 网格
plt.grid(alpha=0.3)

# 图例
plt.legend()

# 自动布局
plt.tight_layout()

# 保存
save_path = "gate_utilization_curve.png"

plt.savefig(
    save_path,
    dpi=300,
    bbox_inches='tight'
)

plt.show()

print("Saved to:", save_path)

# =========================
# 输出统计信息
# =========================
print("\n===== Gate Statistics =====")

print("Global mean:", np.mean(g))
print("Global std :", np.std(g))
print("Min value  :", np.min(g))
print("Max value  :", np.max(g))