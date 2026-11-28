import os
import torch
import torchvision.transforms as transforms
from torchvision.datasets import FashionMNIST
from PIL import Image
import numpy as np
from skimage.metrics import structural_similarity as ssim
import matplotlib.pyplot as plt

device = 'cpu'

# =====================
# 1. 读取真实数据
# =====================
transform = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor()
])

dataset = FashionMNIST(root='./data', train=False, download=True, transform=transform)

real_images = []
for i in range(100):  # 用100张就够
    img, _ = dataset[i]
    real_images.append(img.squeeze().numpy())


# =====================
# 2. 读取生成图像
# =====================
def load_generated_images(folder):
    images = []
    files = sorted(os.listdir(folder))[:100]
    for f in files:
        img = Image.open(os.path.join(folder, f)).convert('L')
        img = img.resize((28, 28))
        img = np.array(img) / 255.0
        images.append(img)
    return images


gen_unet = load_generated_images('samples_unet')
gen_fq = load_generated_images('samples_fqconv')
gen_hq = load_generated_images('samples_hqconv')


# =====================
# 3. 计算指标
# =====================
def compute_metrics(real, fake):
    mses = []
    ssims = []

    for r, f in zip(real, fake):
        mse = np.mean((r - f) ** 2)
        s = ssim(r, f, data_range=1.0)
        mses.append(mse)
        ssims.append(s)

    return np.mean(mses), np.mean(ssims)


mse_unet, ssim_unet = compute_metrics(real_images, gen_unet)
mse_fq, ssim_fq = compute_metrics(real_images, gen_fq)
mse_hq, ssim_hq = compute_metrics(real_images, gen_hq)

print("UNet     -> MSE:", mse_unet, " SSIM:", ssim_unet)
print("FQConv   -> MSE:", mse_fq, " SSIM:", ssim_fq)
print("HQConv   -> MSE:", mse_hq, " SSIM:", ssim_hq)

# =====================
# 4. 可视化（论文级）
# =====================
models = ['UNet', 'FQConv', 'HQConv']
mse_values = [mse_unet, mse_fq, mse_hq]
ssim_values = [ssim_unet, ssim_fq, ssim_hq]

plt.figure()
plt.bar(models, mse_values)
plt.title("MSE Comparison")
plt.ylabel("MSE")
plt.savefig("mse_compare.png")
plt.show()

plt.figure()
plt.bar(models, ssim_values)
plt.title("SSIM Comparison")
plt.ylabel("SSIM")
plt.savefig("ssim_compare.png")
plt.show()