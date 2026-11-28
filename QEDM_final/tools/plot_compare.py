import numpy as np
import matplotlib.pyplot as plt

data = np.load("compare_losses.npy", allow_pickle=True).item()

for model_name, losses in data.items():
    plt.plot(losses, label=model_name)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.title("Model Comparison")

plt.savefig("compare_loss.png")
plt.show()