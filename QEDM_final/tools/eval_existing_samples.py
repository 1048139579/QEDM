import os
import numpy as np
import torch
from torchvision.datasets import MNIST
import torchvision.transforms as transforms
from torch_fidelity import calculate_metrics
from PIL import Image

BASE_DIR = r"D:\Quantum-Hybrid-Diffusion-Models-main\Quantum-Hybrid-Diffusion-Models-main"

DATASET = "mnist"

REAL_SIZE = 500
MAX_FAKE = 500

# =====================
# 固定随机
# =====================
def set_seed(seed=1234):
    np.random.seed(seed)
    torch.manual_seed(seed)

# =====================
# real data
# =====================
def get_real():
    dataset = MNIST(
        root=os.path.join(BASE_DIR, "data"),
        train=False,
        download=True,
        transform=transforms.ToTensor()
    )

    idx = np.random.choice(len(dataset), REAL_SIZE, replace=False)

    real_dir = os.path.join(BASE_DIR, "eval_real")
    os.makedirs(real_dir, exist_ok=True)

    for i, j in enumerate(idx):
        img, _ = dataset[j]
        img = img.squeeze().numpy()
        img = (img * 255).astype(np.uint8)
        Image.fromarray(img).save(os.path.join(real_dir, f"{i}.png"))

    return real_dir

# =====================
# fake data
# =====================
def copy_fake(src, name):
    out = os.path.join(BASE_DIR, f"eval_{name}")
    os.makedirs(out, exist_ok=True)

    files = sorted(os.listdir(src))[:MAX_FAKE]

    for i, f in enumerate(files):
        try:
            img = Image.open(os.path.join(src, f)).convert("L")
            img.save(os.path.join(out, f"{i}.png"))
        except:
            pass

    return out

# =====================
# eval
# =====================
def eval_pair(real, fake, name):
    print(f"\n===== {name} =====")

    metrics = calculate_metrics(
        input1=real,
        input2=fake,
        fid=True,
        kid=True,
        isc=True,
        cuda=False,
        kid_subset_size=min(500, len(os.listdir(fake))),
        batch_size=32
    )

    return {
        "model": name,
        "FID": metrics["frechet_inception_distance"],
        "KID": metrics["kernel_inception_distance_mean"],
        "IS": metrics["inception_score_mean"]
    }

# =====================
# main
# =====================
if __name__ == "__main__":
    set_seed(1234)

    real = get_real()

    models = {
        "UNet": r"D:\Quantum-Hybrid-Diffusion-Models-main\Quantum-Hybrid-Diffusion-Models-main\mnist\samples",
        "Quantum": r"D:\Quantum-Hybrid-Diffusion-Models-main\Quantum-Hybrid-Diffusion-Models-main\mnist\samples_quantum",
        "Quantum_noGate": r"D:\Quantum-Hybrid-Diffusion-Models-main\Quantum-Hybrid-Diffusion-Models-main\mnist\samples_quantum_nogate"
    }

    results = []

    for name, path in models.items():
        fake = copy_fake(path, name)
        r = eval_pair(real, fake, name)
        results.append(r)

    print("\n===== FINAL =====")
    for r in results:
        print(r)