import os
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

# =========================
# 读取数据
# =========================
data = np.load(
    os.path.join(
        BASE_DIR,
        "default",
        "gate_record_quantum.npy"
    )
)

# data:
# [sample_id, timestep, gate]

sample_ids = data[:, 0].astype(int)
timesteps = data[:, 1].astype(int)
gates = data[:, 2]

# =========================
# 构建 heatmap
# =========================
num_samples = sample_ids.max() + 1
num_timesteps = timesteps.max() + 1

heatmap = np.zeros((num_samples, num_timesteps))

for s, t, g in zip(sample_ids, timesteps, gates):
    heatmap[s, t] = g

# =========================
# timestep 方向翻转
# （让高噪声在左侧）
# =========================
heatmap = heatmap[:, ::-1]

# =========================
# 绘图
# =========================
plt.figure(figsize=(10, 5))

im = plt.imshow(
    heatmap,
    aspect='auto'
)

plt.colorbar(im, label='Gate value g')

plt.xlabel("Diffusion timestep")
plt.ylabel("Sample index")

plt.title(
    "Per-sample Quantum Gate Activation Heatmap"
)

plt.tight_layout()

save_path = os.path.join(
    BASE_DIR,
    "gate_heatmap.png"
)

plt.savefig(
    save_path,
    dpi=300,
    bbox_inches='tight'
)

plt.show()

print("Saved:", save_path)