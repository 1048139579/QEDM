import torch
import math

class CosineNoiseScheduler:
    def __init__(self, num_timesteps=500, s=0.008):
        self.num_timesteps = num_timesteps
        self.s = s

        steps = num_timesteps + 1
        x = torch.linspace(0, num_timesteps, steps)

        alphas_cumprod = torch.cos(
            ((x / num_timesteps) + s) / (1 + s) * math.pi * 0.5
        ) ** 2

        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]

        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        betas = torch.clip(betas, 1e-5, 0.999)

        self.betas = betas
        self.alphas = 1.0 - betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

    def add_noise(self, x0, noise, t):
        sqrt_alpha = self.alphas_cumprod[t].sqrt().view(-1, 1, 1, 1)
        sqrt_one_minus = (1 - self.alphas_cumprod[t]).sqrt().view(-1, 1, 1, 1)
        return sqrt_alpha * x0 + sqrt_one_minus * noise

    def sample_prev_timestep(self, xt, noise_pred, t):
        beta = self.betas[t].view(-1, 1, 1, 1)
        alpha = self.alphas[t].view(-1, 1, 1, 1)
        alpha_cum = self.alphas_cumprod[t].view(-1, 1, 1, 1)

        mean = (1 / alpha.sqrt()) * (
            xt - (beta / (1 - alpha_cum).sqrt()) * noise_pred
        )

        if t[0] == 0:
            return mean, mean

        noise = torch.randn_like(xt)
        return mean + beta.sqrt() * noise, mean