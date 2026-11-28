import torch


class LinearNoiseScheduler:
    r"""
    Class for the linear noise scheduler that is used in DDPM.
    """
    def __init__(self, num_timesteps, beta_start, beta_end):
        self.num_timesteps = num_timesteps
        self.beta_start = beta_start
        self.beta_end = beta_end
        
        self.betas = torch.linspace(beta_start, beta_end, num_timesteps)
        self.alphas = 1. - self.betas
        self.alpha_cum_prod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alpha_cum_prod = torch.sqrt(self.alpha_cum_prod)
        self.sqrt_one_minus_alpha_cum_prod = torch.sqrt(1 - self.alpha_cum_prod)
        
    def add_noise(self, original, noise, t):
        r"""
        Forward method for diffusion
        :param original: Image on which noise is to be applied
        :param noise: Random Noise Tensor (from normal dist)
        :param t: timestep of the forward process of shape -> (B,)
        :return:
        """
        original_shape = original.shape
        batch_size = original_shape[0]
        
        sqrt_alpha_cum_prod = self.sqrt_alpha_cum_prod.to(original.device)[t].reshape(batch_size)
        sqrt_one_minus_alpha_cum_prod = self.sqrt_one_minus_alpha_cum_prod.to(original.device)[t].reshape(batch_size)
        
        # Reshape till (B,) becomes (B,1,1,1) if image is (B,C,H,W)
        for _ in range(len(original_shape) - 1):
            sqrt_alpha_cum_prod = sqrt_alpha_cum_prod.unsqueeze(-1)
        for _ in range(len(original_shape) - 1):
            sqrt_one_minus_alpha_cum_prod = sqrt_one_minus_alpha_cum_prod.unsqueeze(-1)
        
        # Apply and Return Forward process equation
        return (sqrt_alpha_cum_prod.to(original.device) * original
                + sqrt_one_minus_alpha_cum_prod.to(original.device) * noise)

    def sample_prev_timestep(self, xt, noise_pred, t):
        batch_size = xt.shape[0]

        # === 取出参数 ===
        betas_t = self.betas.to(xt.device)[t]
        alpha_t = self.alphas.to(xt.device)[t]
        alpha_cum_prod_t = self.alpha_cum_prod.to(xt.device)[t]
        sqrt_one_minus_alpha_cum_prod_t = self.sqrt_one_minus_alpha_cum_prod.to(xt.device)[t]

        # === reshape → (B,1,1,1) ===
        for _ in range(len(xt.shape) - 1):
            betas_t = betas_t.unsqueeze(-1)
            alpha_t = alpha_t.unsqueeze(-1)
            alpha_cum_prod_t = alpha_cum_prod_t.unsqueeze(-1)
            sqrt_one_minus_alpha_cum_prod_t = sqrt_one_minus_alpha_cum_prod_t.unsqueeze(-1)

        # === 计算 x0 ===
        x0 = (xt - sqrt_one_minus_alpha_cum_prod_t * noise_pred) / torch.sqrt(alpha_cum_prod_t)
        x0 = torch.clamp(x0, -1., 1.)

        # === 计算 mean ===
        mean = xt - (betas_t * noise_pred) / sqrt_one_minus_alpha_cum_prod_t
        mean = mean / torch.sqrt(alpha_t)

        # === 最后一步 ===
        if t[0] == 0:
            return mean, x0
        else:
            alpha_cum_prod_t_prev = self.alpha_cum_prod.to(xt.device)[t - 1]

            for _ in range(len(xt.shape) - 1):
                alpha_cum_prod_t_prev = alpha_cum_prod_t_prev.unsqueeze(-1)

            variance = (1 - alpha_cum_prod_t_prev) / (1 - alpha_cum_prod_t)
            variance = variance * betas_t
            sigma = torch.sqrt(variance)

            z = torch.randn_like(xt)
            return mean + sigma * z, x0