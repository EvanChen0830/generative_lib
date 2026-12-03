import math

import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple
from ...core.base_method import BaseMethod

class GaussianDiffusion(BaseMethod):
    """Gaussian Diffusion (DDPM) method.

    Standard variance preserving (VP) diffusion process.
    """

    def __init__(
        self,
        schedule: str = "linear",
        timesteps: int = 1000,
        beta_start: Optional[float] = None,
        beta_end: Optional[float] = None,
        prediction_type: str = "epsilon", # 'epsilon' (noise) or 'sample' (x_0) or 'v_prediction'
    ):
        """beta_start / beta_end: the linear schedule's endpoints (default 1e-4, 0.02); for the cosine schedule the
        clip applied to its betas (default 1e-4, 0.9999). The cosine schedule ends at alpha_bar_T ~ 0, so with the
        default clip a sampler's first x0 estimate divides by ~sqrt(1e-8): pass a lower beta_end (e.g. 0.5) to keep
        alpha_bar_T away from 0."""
        super().__init__()
        self.schedule = schedule
        self.timesteps = timesteps
        self.prediction_type = prediction_type

        # Define betas and alphas
        if schedule == "linear":
            self.betas = torch.linspace(1e-4 if beta_start is None else beta_start,
                                        0.02 if beta_end is None else beta_end, timesteps)
        elif schedule == "cosine":
            self.betas = self._cosine_beta_schedule(timesteps).clamp(
                1e-4 if beta_start is None else beta_start, 0.9999 if beta_end is None else beta_end)
        else:
            raise NotImplementedError(f"Schedule {schedule} not implemented")

        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        
        # Helper variables (register as buffers to save with state_dict)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(self.alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - self.alphas_cumprod))

    @staticmethod
    def _cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
        """Cosine schedule from Nichol & Dhariwal, "Improved DDPM" (arXiv:2102.09672)."""
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)

    def split_prediction(self, output: torch.Tensor, x_t: torch.Tensor,
                         alpha_bar_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """The model's output at x_t -> (predicted x0, predicted noise), whatever `prediction_type` it was trained on
        (the targets in compute_loss). Samplers step with these two, so every prediction type samples correctly."""
        sqrt_a, sqrt_1ma = torch.sqrt(alpha_bar_t), torch.sqrt(1 - alpha_bar_t)
        if self.prediction_type == "epsilon":
            return (x_t - sqrt_1ma * output) / sqrt_a, output
        if self.prediction_type == "sample":
            return output, (x_t - sqrt_a * output) / sqrt_1ma
        if self.prediction_type == "v_prediction":       # v = sqrt(a) eps - sqrt(1-a) x0
            return sqrt_a * x_t - sqrt_1ma * output, sqrt_1ma * x_t + sqrt_a * output
        raise NotImplementedError(f"prediction_type {self.prediction_type} not implemented")

    def compute_loss(self, model: nn.Module, x: torch.Tensor, condition: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """Computes DDPM MSE loss."""
        batch_size = x.shape[0]
        device = x.device

        # 1. Sample Time t ~ Uniform(0, T)
        t_idx = torch.randint(0, self.timesteps, (batch_size,), device=device).long()
        
        # 2. Add Noise
        noise = torch.randn_like(x)
        
        sqrt_alpha_t = self.sqrt_alphas_cumprod[t_idx].view(-1, *([1] * (x.ndim - 1)))
        sqrt_one_minus_alpha_t = self.sqrt_one_minus_alphas_cumprod[t_idx].view(-1, *([1] * (x.ndim - 1)))
        
        x_t = sqrt_alpha_t * x + sqrt_one_minus_alpha_t * noise
        
        # 3. Predict Noise
        # User Model is expected to handle t.
        # If user model expects embeddings (indices), we should pass indices.
        # If user model expects continuous (0-1), we should pass float.
        # Standard DDPM passes indices [0, 999].
        # Our BaseMethod `predict` wrapper handles broadcasting t if it's scalar.
        # Here t_idx is [B].
        
        # We pass t_idx (batch of integers) to the model.
        # The User Model (two_moons_diffusion.py) handles conversion.
        pred_noise = self.predict(model, x_t, t_idx, condition)
        
        # 4. Compute Loss
        if self.prediction_type == "epsilon":
            # Target is noise
            target = noise
        elif self.prediction_type == "sample":
            # Target is x_0
            target = x
        elif self.prediction_type == "v_prediction":
            # Target is v
            # v = alpha * eps - sigma * x
            target = sqrt_alpha_t * noise - sqrt_one_minus_alpha_t * x
            
        loss = torch.nn.functional.mse_loss(pred_noise, target)
        return {"loss": loss}

    def get_snr(self, t: torch.Tensor) -> torch.Tensor:
        """SNR = alpha_bar / (1 - alpha_bar)."""
        # Ensure t is integer index
        if t.dtype == torch.float:
             t_idx = (t * self.timesteps).long().clamp(0, self.timesteps - 1)
        else:
             t_idx = t.long()
             
        alpha_bar = self.alphas_cumprod[t_idx]
        return alpha_bar / (1 - alpha_bar)
