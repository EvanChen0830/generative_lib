import math
from typing import List, Optional, Union

import torch
from tqdm import tqdm

from generative_lib.diffusion.method.edm import EDMDiffusion
from generative_lib.diffusion.sampler.base import BaseDiffusionSampler


class EDMSampler(BaseDiffusionSampler):
    """EDM sampler (Karras et al. 2022, Algorithm 2) on the Karras sigma schedule.

    ``solver="heun"`` is the paper's 2nd-order sampler (2 * steps - 1 network evaluations), ``solver="euler"`` the
    1st-order one. ``s_churn = 0`` gives the deterministic probability-flow ODE; ``s_churn > 0`` adds Langevin-like
    noise for sigma in [s_tmin, s_tmax]. Classifier-free guidance is applied to the denoiser output.
    """

    def __init__(
        self,
        method: EDMDiffusion,
        model: torch.nn.Module,
        device: str,
        steps: int = 18,
        feature_keys: Optional[List[str]] = None,
        solver: str = "heun",
        guidance_scale: float = 1.0,
        s_churn: float = 0.0,
        s_tmin: float = 0.0,
        s_tmax: float = float("inf"),
        s_noise: float = 1.0,
    ):
        """Initializes the EDM sampler.

        Args:
            method: The EDM method (its ``unconditional_value`` is used for CFG).
            model: Network trained with ``method``.
            device: Inference device.
            steps: Number of noise levels N in the Karras schedule.
            feature_keys: Condition keys for ``batch_sample``.
            solver: ``"heun"`` or ``"euler"``.
            guidance_scale: CFG weight w; 1.0 disables guidance.
            s_churn: Total stochasticity budget (0 = deterministic).
            s_tmin: Lower sigma bound where churn is applied.
            s_tmax: Upper sigma bound where churn is applied.
            s_noise: Noise inflation for the churn step.
        """
        super().__init__(
            method, model, device, steps=steps, feature_keys=feature_keys, sampler_type=f"edm-{solver}",
            guidance_scale=guidance_scale, unconditional_value=method.unconditional_value,
        )
        self.solver = solver
        self.s_churn = s_churn
        self.s_tmin = s_tmin
        self.s_tmax = s_tmax
        self.s_noise = s_noise

    def _denoise(self, x: torch.Tensor, sigma: float, condition: Optional[torch.Tensor]) -> torch.Tensor:
        """D(x, sigma) with classifier-free guidance when enabled."""
        if self.guidance_scale == 1.0 or condition is None:
            sigma_b = torch.full((x.shape[0],), sigma, device=self.device)
            return self.method.denoise(self.model, x, sigma_b, condition)

        uncond = torch.full_like(condition, self.unconditional_value)
        x_in = torch.cat([x, x], dim=0)
        sigma_b = torch.full((x_in.shape[0],), sigma, device=self.device)
        d_cond, d_uncond = self.method.denoise(self.model, x_in, sigma_b, torch.cat([condition, uncond])).chunk(2)
        return d_uncond + self.guidance_scale * (d_cond - d_uncond)

    def _churn(self, x: torch.Tensor, sigma: float) -> tuple[torch.Tensor, float]:
        """Raises the noise level from sigma to sigma_hat = sigma * (1 + gamma) by adding fresh noise."""
        gamma = 0.0
        if self.s_tmin <= sigma <= self.s_tmax:
            gamma = min(self.s_churn / self.steps, math.sqrt(2) - 1)
        if gamma == 0.0:
            return x, sigma
        sigma_hat = sigma * (1 + gamma)
        x = x + math.sqrt(sigma_hat**2 - sigma**2) * self.s_noise * torch.randn_like(x)
        return x, sigma_hat

    def _sample_batch(
        self, current_batch_size: int, shape: Union[torch.Size, List[int]], condition: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Integrates the probability-flow ODE (optionally with churn) from sigma_max down to 0."""
        sigmas = self.method.sigma_schedule(self.steps, self.device).tolist()
        x = torch.randn((current_batch_size, *shape), device=self.device) * sigmas[0]

        for i in tqdm(range(self.steps), desc="EDM Steps", leave=False):
            sigma_next = sigmas[i + 1]
            x, sigma = self._churn(x, sigmas[i])

            d = (x - self._denoise(x, sigma, condition)) / sigma
            x_next = x + (sigma_next - sigma) * d

            if self.solver == "heun" and sigma_next > 0:
                d_next = (x_next - self._denoise(x_next, sigma_next, condition)) / sigma_next
                x_next = x + (sigma_next - sigma) * 0.5 * (d + d_next)
            x = x_next
        return x
