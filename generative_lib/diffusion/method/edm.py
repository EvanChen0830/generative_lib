from typing import Dict, Optional

import torch
import torch.nn as nn

from generative_lib.core.base_method import BaseMethod


class EDMDiffusion(BaseMethod):
    """EDM diffusion (Karras et al., "Elucidating the Design Space of Diffusion-Based Generative Models", 2022).

    Variance-exploding process x_sigma = x_0 + sigma * eps with the paper's preconditioning: the network F sees
    c_in(sigma) * x and c_noise(sigma) = log(sigma) / 4, and the denoiser is D(x, sigma) = c_skip * x + c_out * F.
    Training draws ln(sigma) ~ N(P_mean, P_std^2); with the paper's loss weight lambda = 1 / c_out^2 the loss is
    a plain MSE between F and its effective target.

    When ``cond_drop_prob > 0`` the condition is replaced by ``unconditional_value`` with that probability, so one
    network learns both branches for classifier-free guidance.
    """

    def __init__(
        self,
        sigma_min: float = 0.002,
        sigma_max: float = 80.0,
        sigma_data: float = 0.5,
        rho: float = 7.0,
        p_mean: float = -1.2,
        p_std: float = 1.2,
        cond_drop_prob: float = 0.0,
        unconditional_value: float = -1.0,
    ):
        """Initializes the EDM method.

        Args:
            sigma_min: Smallest noise level of the sampling schedule.
            sigma_max: Largest noise level of the sampling schedule (the prior's std).
            sigma_data: Standard deviation of the (normalized) training data.
            rho: Curvature of the Karras sampling schedule.
            p_mean: Mean of ln(sigma) during training.
            p_std: Std of ln(sigma) during training.
            cond_drop_prob: Probability of replacing the condition with ``unconditional_value`` (CFG training).
            unconditional_value: Token for the unconditional branch; must lie outside real condition values.
        """
        super().__init__()
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.sigma_data = sigma_data
        self.rho = rho
        self.p_mean = p_mean
        self.p_std = p_std
        self.cond_drop_prob = cond_drop_prob
        self.unconditional_value = unconditional_value

    def preconditioning(self, sigma: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (c_skip, c_out, c_in, c_noise) for noise levels ``sigma`` (any shape)."""
        sd2 = self.sigma_data**2
        c_skip = sd2 / (sigma**2 + sd2)
        c_out = sigma * self.sigma_data / torch.sqrt(sigma**2 + sd2)
        c_in = 1.0 / torch.sqrt(sigma**2 + sd2)
        c_noise = torch.log(sigma) / 4.0
        return c_skip, c_out, c_in, c_noise

    def denoise(
        self, model: nn.Module, x: torch.Tensor, sigma: torch.Tensor, condition: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Preconditioned denoiser D(x, sigma).

        Args:
            model: Network F(x, c_noise, condition) taking a continuous float noise embedding.
            x: Noisy input [B, *D].
            sigma: Per-sample noise levels [B].
            condition: Optional condition [B, C].

        Returns:
            The estimate of x_0 [B, *D].
        """
        sigma_b = sigma.view(-1, *([1] * (x.ndim - 1)))
        c_skip, c_out, c_in, _ = self.preconditioning(sigma_b)
        c_noise = torch.log(sigma) / 4.0
        return c_skip * x + c_out * self.predict(model, c_in * x, c_noise, condition)

    def sample_sigmas(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Draws training noise levels with ln(sigma) ~ N(P_mean, P_std^2)."""
        return torch.exp(self.p_mean + self.p_std * torch.randn(batch_size, device=device))

    def sigma_schedule(self, steps: int, device: torch.device) -> torch.Tensor:
        """Karras sampling schedule sigma_0 = sigma_max > ... > sigma_{N-1} = sigma_min, followed by 0.

        Args:
            steps: Number of noise levels N (>= 2).
            device: Device for the schedule.

        Returns:
            Tensor [N + 1] of decreasing noise levels ending at 0.
        """
        ramp = torch.linspace(0, 1, steps, device=device)
        max_inv_rho = self.sigma_max ** (1 / self.rho)
        min_inv_rho = self.sigma_min ** (1 / self.rho)
        sigmas = (max_inv_rho + ramp * (min_inv_rho - max_inv_rho)) ** self.rho
        return torch.cat([sigmas, sigmas.new_zeros(1)])

    def _drop_condition(self, condition: torch.Tensor) -> torch.Tensor:
        """Replaces each row of the condition with the unconditional token with probability ``cond_drop_prob``."""
        drop = torch.rand(condition.shape[0], device=condition.device) < self.cond_drop_prob
        drop = drop.view(-1, *([1] * (condition.ndim - 1)))
        return torch.where(drop, torch.full_like(condition, self.unconditional_value), condition)

    def compute_loss(
        self, model: nn.Module, x: torch.Tensor, condition: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """Computes the EDM loss  E[ ||F(c_in x_sigma, c_noise) - (x_0 - c_skip x_sigma) / c_out||^2 ]."""
        if condition is not None and self.cond_drop_prob > 0:
            condition = self._drop_condition(condition)

        sigma = self.sample_sigmas(x.shape[0], x.device)
        sigma_b = sigma.view(-1, *([1] * (x.ndim - 1)))
        c_skip, c_out, c_in, c_noise = self.preconditioning(sigma_b)

        x_noisy = x + sigma_b * torch.randn_like(x)
        output = self.predict(model, c_in * x_noisy, c_noise.view(-1), condition)
        target = (x - c_skip * x_noisy) / c_out
        loss = torch.nn.functional.mse_loss(output, target)
        return {"loss": loss}

    def get_snr(self, t: torch.Tensor) -> torch.Tensor:
        """SNR = sigma_data^2 / sigma^2, with ``t`` the noise level sigma."""
        return (self.sigma_data / t) ** 2
