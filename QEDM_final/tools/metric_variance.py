import os
import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def compute_variance(folder):
    transform = transforms.ToTensor()
    variances = []

    for file in os.listdir(folder):
        if file.endswith(".png") and "x0_0" in file:  # ⭐只看最终结果
            img = Image.open(os.path.join(folder, file)).convert("L")
            tensor = transform(img)
            variances.append(torch.var(tensor).item())

    return np.mean(variances)


def main():
    base = os.path.join(BASE_DIR, "default")

    results = {
        "UNet": compute_variance(os.path.join(base, "samples_unet")),
        "FQConv": compute_variance(os.path.join(base, "samples_fqconv")),
        "HQConv": compute_variance(os.path.join(base, "samples_hqconv")),
    }

    print("\n📊 Variance Comparison:")
    for k, v in results.items():
        print(f"{k}: {v:.4f}")


if __name__ == "__main__":
    main()