import torch

from generative_lib.diffusion.method.gaussian_diffusion import GaussianDiffusion
from generative_lib.diffusion.sampler.base import BaseDiffusionSampler


class _RecordTimestepModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.timesteps: list[torch.Tensor] = []

    def forward(self, x, t, condition):
        self.timesteps.append(t.detach().cpu())
        return torch.zeros_like(x)


def test_sampler_uses_training_timestep_indices_and_terminal_step():
    model = _RecordTimestepModel()
    sampler = BaseDiffusionSampler(
        GaussianDiffusion(schedule="cosine", timesteps=10), model,
        device="cpu", steps=4, sampler_type="ddim",
    )

    sampler.sample(num_samples=2, shape=[1])

    assert [int(t[0]) for t in model.timesteps] == [9, 6, 3, 0]
    assert all(t.dtype == torch.long for t in model.timesteps)
    assert all(torch.equal(t, torch.full_like(t, t[0])) for t in model.timesteps)


def test_cosine_schedule_honours_beta_bounds():
    default = GaussianDiffusion(schedule="cosine", timesteps=100)
    clipped = GaussianDiffusion(schedule="cosine", timesteps=100, beta_start=1e-4, beta_end=0.5)
    assert float(default.betas.max()) > 0.99                        # the unclipped cosine: alpha_bar_T ~ 1e-8
    assert float(clipped.betas.max()) == 0.5
    assert float(clipped.alphas_cumprod[-1]) > 100 * float(default.alphas_cumprod[-1])
    linear = GaussianDiffusion(schedule="linear", timesteps=10)
    assert torch.allclose(linear.betas, torch.linspace(1e-4, 0.02, 10))


class _OracleModel(torch.nn.Module):
    """Returns the exact target of its method's prediction type for a fixed x0 (so a sampler that converts the
    output correctly lands on x0) and records the timesteps it is called with."""

    def __init__(self, method, x0):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.method, self.x0 = method, x0
        self.timesteps: list[torch.Tensor] = []

    def forward(self, x, t, condition):
        self.timesteps.append(t.detach().cpu())
        a = self.method.alphas_cumprod[t].view(-1, *([1] * (x.ndim - 1)))
        eps = (x - a.sqrt() * self.x0) / (1 - a).sqrt()
        return {"epsilon": eps, "sample": self.x0.expand_as(x),
                "v_prediction": a.sqrt() * eps - (1 - a).sqrt() * self.x0}[self.method.prediction_type]


def test_sampler_converts_every_prediction_type():
    x0 = torch.tensor([[1.5]])
    for prediction_type in ["epsilon", "sample", "v_prediction"]:
        for sampler_type in ["ddim", "ddpm"]:
            method = GaussianDiffusion(schedule="cosine", timesteps=50, beta_end=0.5, prediction_type=prediction_type)
            sampler = BaseDiffusionSampler(method, _OracleModel(method, x0), device="cpu", steps=10,
                                           sampler_type=sampler_type)
            out = sampler.sample(num_samples=64, shape=[1])
            assert torch.allclose(out, torch.full_like(out, 1.5), atol=1e-3), (prediction_type, sampler_type)


def test_inverse_samplers_use_training_timesteps_and_prediction_types():
    from generative_lib.diffusion.sampler.dps import DPSSampler
    from generative_lib.diffusion.sampler.repaint import RepaintSampler
    from generative_lib.diffusion.sampler.sdedit import SDEditSampler
    x0 = torch.tensor([[1.5]])
    for prediction_type in ["epsilon", "sample", "v_prediction"]:
        for cls, kwargs in [(SDEditSampler, {}), (DPSSampler, {}), (RepaintSampler, {"jump_n_sample": 2})]:
            method = GaussianDiffusion(schedule="cosine", timesteps=50, beta_end=0.5, prediction_type=prediction_type)
            model = _OracleModel(method, x0)
            out = cls(method, model, device="cpu", steps=10, **kwargs).sample(num_samples=16, shape=[1])
            assert torch.allclose(out, torch.full_like(out, 1.5), atol=1e-3), (prediction_type, cls.__name__)
            assert all(t.dtype == torch.long for t in model.timesteps)
            assert int(model.timesteps[0][0]) == 49 and int(model.timesteps[-1][0]) == 0
