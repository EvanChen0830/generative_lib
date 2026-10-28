import math
from typing import Dict, Optional

import torch
import torch.nn as nn

from generative_lib.consistency_model.method.consistency_model import ConsistencyModel


class ImprovedConsistencyModel(ConsistencyModel):
    """Improved consistency training (iCT; Song & Dhariwal, "Improved Techniques for Training Consistency Models", 2023).

    Changes to CT:
    - The teacher is the online model under stop-gradient (target EMA rate 0).
    - Pseudo-Huber distance sqrt(||a - b||^2 + c^2) - c instead of MSE.
    - Loss weight lambda(sigma_i) = 1 / (sigma_{i+1} - sigma_i).
    - Adjacent noise-level pairs drawn from a discretized log-normal(P_mean, P_std) over the Karras grid.
    - Number of noise levels doubles in stages: N(k) = min(s0 * 2^floor(k / K'), s1) + 1.

    Use with ``ImprovedConsistencyModelTrainer``, which samples from the separate EMA model.
    """

    def __init__(
        self,
        sigma_min: float = 0.002,
        sigma_max: float = 80.0,
        sigma_data: float = 0.5,
        rho: float = 7.0,
        initial_scales: int = 10,
        final_scales: int = 1280,
        p_mean: float = -1.1,
        p_std: float = 2.0,
        huber_c: Optional[float] = None,
        use_log_noise_conditioning: bool = True,
    ):
        """Initializes iCT.

        Args:
            sigma_min: Smallest noise level (the boundary condition).
            sigma_max: Largest noise level; sampling starts from N(0, sigma_max^2).
            sigma_data: Standard deviation of the training data.
            rho: Curvature of the Karras grid.
            initial_scales: s0, the number of discretization intervals at the start of training.
            final_scales: s1, the cap on the number of intervals.
            p_mean: Mean of log(sigma) for noise-level sampling.
            p_std: Std of log(sigma) for noise-level sampling.
            huber_c: Pseudo-Huber constant; defaults to 0.00054 * sqrt(data dimension).
            use_log_noise_conditioning: Feed the network 0.25 * log(sigma) instead of sigma.
        """
        super().__init__(
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            sigma_data=sigma_data,
            rho=rho,
            num_scales=final_scales,
            min_scales=initial_scales,
            use_log_noise_conditioning=use_log_noise_conditioning,
        )
        self.initial_scales = initial_scales
        self.final_scales = final_scales
        self.p_mean = p_mean
        self.p_std = p_std
        self.huber_c = huber_c

    def current_num_scales(self) -> int:
        """Returns N(k), the number of Karras noise levels at the current training step."""
        stages = int(math.log2(self.final_scales // self.initial_scales)) + 1
        steps_per_stage = max(self.total_train_steps // stages, 1)
        intervals = self.initial_scales * 2 ** (self.current_train_step // steps_per_stage)
        return min(intervals, self.final_scales) + 1

    def compute_target_ema_rate(self) -> float:
        """iCT uses the online model as the teacher: theta^- = stopgrad(theta)."""
        return 0.0

    def _sample_level_pairs(self, sigmas: torch.Tensor, batch_size: int) -> torch.Tensor:
        """Draws indices i of adjacent pairs (sigma_i < sigma_{i+1}) of an ascending grid with
        p(i) ∝ erf((log sigma_{i+1} - P_mean) / (sqrt(2) P_std)) - erf((log sigma_i - P_mean) / (sqrt(2) P_std))."""
        cdf = torch.erf((torch.log(sigmas) - self.p_mean) / (math.sqrt(2) * self.p_std))
        return torch.multinomial(cdf[1:] - cdf[:-1], batch_size, replacement=True)

    def _pseudo_huber(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Per-sample sqrt(||a - b||^2 + c^2) - c."""
        diff = (a - b).flatten(1)
        c = self.huber_c if self.huber_c is not None else 0.00054 * math.sqrt(diff.shape[1])
        return torch.sqrt(diff.pow(2).sum(dim=1) + c**2) - c

    def _compute_consistency_loss(
        self,
        model: nn.Module,
        x: torch.Tensor,
        condition: Optional[torch.Tensor],
        teacher_model: Optional[nn.Module],
    ) -> Dict[str, torch.Tensor]:
        """Computes the weighted pseudo-Huber iCT loss on log-normally sampled adjacent noise levels."""
        teacher = teacher_model if teacher_model is not None else model
        sigmas = self._build_karras_sigmas(self.current_num_scales(), x.device).flip(0)
        idx = self._sample_level_pairs(sigmas, x.shape[0])
        sigma_teacher, sigma_student = sigmas[idx], sigmas[idx + 1]

        noise = torch.randn_like(x)
        pred_student = self.predict(model, x + noise * self._append_dims(sigma_student, x.ndim), sigma_student, condition)
        with torch.no_grad():
            pred_teacher = self.predict(teacher, x + noise * self._append_dims(sigma_teacher, x.ndim), sigma_teacher, condition)

        weight = 1.0 / (sigma_student - sigma_teacher)
        loss = (weight * self._pseudo_huber(pred_student, pred_teacher)).mean()
        return {"loss": loss, "consistency_loss": loss}
