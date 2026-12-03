import torch

from generative_lib.diffusion.method.edm import EDMDiffusion
from generative_lib.diffusion.sampler.edm import EDMSampler


class _GaussianOracle(torch.nn.Module):
    """Network F whose preconditioned denoiser is the exact posterior mean for data ~ N(mean, std^2):
    D(x, sigma) = mean + std^2 / (std^2 + sigma^2) * (x - mean). With a condition, ``mean`` is shifted by it."""

    def __init__(self, method, mean, std):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.method, self.mean, self.std = method, mean, std
        self.c_noises: list[torch.Tensor] = []

    def forward(self, x_in, c_noise, condition):
        self.c_noises.append(c_noise.detach().cpu())
        sigma = torch.exp(4 * c_noise).view(-1, *([1] * (x_in.ndim - 1)))
        c_skip, c_out, c_in, _ = self.method.preconditioning(sigma)
        x = x_in / c_in
        mean = self.mean if condition is None else self.mean + condition
        denoised = mean + self.std**2 / (self.std**2 + sigma**2) * (x - mean)
        return (denoised - c_skip * x) / c_out


def test_sigma_schedule_spans_sigma_range_and_ends_at_zero():
    method = EDMDiffusion(sigma_min=0.002, sigma_max=80.0)
    sigmas = method.sigma_schedule(18, torch.device("cpu"))
    assert sigmas.shape == (19,)
    assert torch.isclose(sigmas[0], torch.tensor(80.0)) and torch.isclose(sigmas[-2], torch.tensor(0.002))
    assert sigmas[-1] == 0 and bool((sigmas[:-1] > sigmas[1:]).all())


def test_loss_is_zero_for_exact_denoiser():
    method = EDMDiffusion(sigma_data=0.5)
    x = torch.full((256, 2), 1.5)
    loss = method.compute_loss(_GaussianOracle(method, 1.5, 0.0), x)["loss"]
    assert float(loss) < 1e-8


def test_samplers_recover_gaussian_data_distribution():
    torch.manual_seed(0)
    method = EDMDiffusion(sigma_data=1.0)
    for solver, s_churn in [("heun", 0.0), ("heun", 40.0), ("euler", 0.0)]:
        model = _GaussianOracle(method, 2.0, 0.5)
        # 18 Heun steps leave std ~0.53 for this narrow target (discretization error); 40 brings it to ~0.505.
        steps = 40 if solver == "heun" else 200
        out = EDMSampler(method, model, device="cpu", steps=steps, solver=solver, s_churn=s_churn).sample(
            num_samples=20000, shape=[1])
        assert abs(float(out.mean()) - 2.0) < 0.03, (solver, s_churn)
        assert abs(float(out.std()) - 0.5) < 0.03, (solver, s_churn)


def test_heun_uses_two_evaluations_per_step_except_last():
    method = EDMDiffusion()
    model = _GaussianOracle(method, 0.0, 1.0)
    EDMSampler(method, model, device="cpu", steps=5).sample(num_samples=4, shape=[1])
    assert len(model.c_noises) == 2 * 5 - 1
    assert all(c.dtype == torch.float32 for c in model.c_noises)


def test_guidance_extrapolates_conditional_denoiser():
    torch.manual_seed(0)
    method = EDMDiffusion(sigma_data=1.0, unconditional_value=0.0)
    model = _GaussianOracle(method, 0.0, 0.1)
    cond = torch.ones(1, 1)
    out = EDMSampler(method, model, device="cpu", steps=18, guidance_scale=2.0).sample(
        num_samples=4000, shape=[1], condition=cond)
    # uncond mean 0, cond mean 1, w = 2  ->  guided mean 2
    assert out.shape == (1, 4000, 1)
    assert abs(float(out.mean()) - 2.0) < 0.05


def test_condition_dropout_rate():
    torch.manual_seed(0)
    method = EDMDiffusion(cond_drop_prob=0.2, unconditional_value=-1.0)
    dropped = method._drop_condition(torch.ones(20000, 1))
    assert set(dropped.unique().tolist()) == {-1.0, 1.0}
    assert abs(float((dropped == -1.0).float().mean()) - 0.2) < 0.01
