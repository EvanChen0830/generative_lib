"""Tests for unconditional and conditional consistency models."""

import torch
import torch.nn as nn

from generative_lib.consistency_model.method.consistency_model import ConsistencyModel
from generative_lib.consistency_model.sampler.base import BaseConsistencyModelSampler
from generative_lib.consistency_model.trainer.base import BaseConsistencyModelTrainer
from generative_lib.utils.tracker import ModelTracker


class RecordingModel(nn.Module):
    """Small consistency network that records its conditioning inputs."""

    def __init__(self) -> None:
        """Initializes the recording model."""
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.1))
        self.conditions: list[torch.Tensor | None] = []

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Records the condition and returns a simple denoiser output.

        Args:
            x: Noisy inputs.
            t: Noise levels.
            condition: Optional class condition.

        Returns:
            Tensor with the same shape as ``x``.
        """
        del t
        self.conditions.append(None if condition is None else condition.detach().clone())
        return self.scale * x


class BatchNormModel(nn.Module):
    """Small model used to verify target normalization behavior."""

    def __init__(self) -> None:
        """Initializes the batch-normalized model."""
        super().__init__()
        self.norm = nn.BatchNorm1d(2)
        self.output = nn.Linear(2, 2)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Applies normalization and a learned projection."""
        del t, condition
        return self.output(self.norm(x))


def test_consistency_boundary_is_identity() -> None:
    """The consistency parameterization is exactly identity at sigma_min."""
    method = ConsistencyModel(sigma_min=0.05)
    model = RecordingModel()
    x = torch.randn(4, 2)

    prediction = method.predict(model, x, method.sigma_min)

    torch.testing.assert_close(prediction, x)


def test_conditional_training_never_creates_an_unconditional_branch() -> None:
    """Conditional CT uses the supplied condition for online and target models."""
    method = ConsistencyModel(num_scales=4, min_scales=4)
    online_model = RecordingModel()
    target_model = RecordingModel()
    condition = torch.tensor([[0.0], [1.0], [0.0], [1.0]])

    loss_dict = method.compute_loss(
        online_model,
        torch.randn(4, 2),
        condition,
        teacher_model=target_model,
    )

    assert set(loss_dict) == {"loss", "consistency_loss"}
    torch.testing.assert_close(online_model.conditions[0], condition)
    torch.testing.assert_close(target_model.conditions[0], condition)


def test_explicit_conditional_and_unconditional_losses_are_isolated() -> None:
    """The explicit objectives never cross-contaminate their conditioning mode."""
    method = ConsistencyModel(num_scales=4, min_scales=4)
    conditional_model = RecordingModel()
    unconditional_model = RecordingModel()
    condition = torch.tensor([[0.0], [1.0], [0.0], [1.0]])
    batch = torch.randn(4, 2)

    method.compute_conditional_loss(conditional_model, batch, condition)
    method.compute_unconditional_loss(unconditional_model, batch)

    torch.testing.assert_close(conditional_model.conditions[0], condition)
    assert unconditional_model.conditions[0] is None


def test_unconditional_sampling_does_not_supply_a_condition() -> None:
    """Unconditional sampling keeps every model call unconditional."""
    method = ConsistencyModel(num_scales=4, min_scales=4)
    model = RecordingModel()
    sampler = BaseConsistencyModelSampler(method, model, device="cpu", steps=4)

    samples = sampler.sample_unconditional(num_samples=6, shape=[2])

    assert samples.shape == (6, 2)
    assert torch.isfinite(samples).all()
    assert all(condition is None for condition in model.conditions)


def test_conditional_sampling_only_uses_supplied_condition() -> None:
    """Conditional sampling exposes a dedicated condition-preserving API."""
    method = ConsistencyModel(num_scales=4, min_scales=4)
    model = RecordingModel()
    sampler = BaseConsistencyModelSampler(method, model, device="cpu", steps=2)
    condition = torch.tensor([[1.0]])

    samples = sampler.sample_conditional(num_samples=3, shape=[2], condition=condition)

    assert samples.shape == (1, 3, 2)
    assert all(torch.equal(observed, torch.ones(3, 1)) for observed in model.conditions)


def test_consistency_sampling_uses_the_target_teacher() -> None:
    """The sampling model is the EMA target teacher, not the auxiliary EMA."""
    model = RecordingModel()
    trainer = BaseConsistencyModelTrainer(
        method=ConsistencyModel(),
        model=model,
        optimizer=torch.optim.Adam(model.parameters()),
        feature_keys=[],
        label_keys=["position"],
        device="cpu",
    )

    assert trainer.get_sampling_model() is trainer.target_model


def test_consistency_resume_restores_target_and_scheduler_state(tmp_path) -> None:
    """A resumed CT run restores its teacher and learning-rate schedule."""
    batch = [{"position": torch.randn(4, 2)}]
    model = RecordingModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=4)
    tracker = ModelTracker("test", "consistency", str(tmp_path))
    trainer = BaseConsistencyModelTrainer(
        method=ConsistencyModel(num_scales=4, min_scales=4),
        model=model,
        optimizer=optimizer,
        feature_keys=[],
        label_keys=["position"],
        device="cpu",
        tracker=tracker,
        scheduler=scheduler,
    )
    trainer.fit(batch, epochs=1)
    expected_scheduler_state = scheduler.state_dict()
    expected_target_state = {key: value.clone() for key, value in trainer.target_model.state_dict().items()}

    resumed_model = RecordingModel()
    resumed_optimizer = torch.optim.Adam(resumed_model.parameters(), lr=0.5)
    resumed_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(resumed_optimizer, T_max=4)
    resumed_trainer = BaseConsistencyModelTrainer(
        method=ConsistencyModel(num_scales=4, min_scales=4),
        model=resumed_model,
        optimizer=resumed_optimizer,
        feature_keys=[],
        label_keys=["position"],
        device="cpu",
        tracker=ModelTracker("test", "consistency", str(tmp_path)),
        scheduler=resumed_scheduler,
    )
    resumed_trainer.fit(batch, epochs=1, resume=True)

    assert resumed_scheduler.state_dict() == expected_scheduler_state
    for key, value in expected_target_state.items():
        torch.testing.assert_close(resumed_trainer.target_model.state_dict()[key], value)


def test_target_teacher_uses_its_own_batchnorm_statistics(tmp_path) -> None:
    """The EMA target stays in train mode during CT, matching the reference loop."""
    model = BatchNormModel()
    trainer = BaseConsistencyModelTrainer(
        method=ConsistencyModel(num_scales=4, min_scales=4),
        model=model,
        optimizer=torch.optim.Adam(model.parameters()),
        feature_keys=[],
        label_keys=["position"],
        device="cpu",
        tracker=ModelTracker("test", "consistency", str(tmp_path)),
    )

    trainer.fit([{"position": torch.randn(4, 2)}], epochs=1)

    assert trainer.target_model.training
    assert trainer.target_model.norm.num_batches_tracked.item() == 1


def test_fixed_ct_configuration_keeps_the_paper_warm_start_settings() -> None:
    """Warm-start CT can disable schedules and keep a fixed target EMA."""
    method = ConsistencyModel(
        num_scales=32,
        min_scales=2,
        target_ema_start=0.99,
        use_scale_schedule=False,
        use_ema_schedule=False,
    )
    method.set_training_progress(train_step=999, total_train_steps=1000)

    assert method.current_num_scales() == 32
    assert method.compute_target_ema_rate() == 0.99


class GaussianConsistencyOracle(nn.Module):
    """Network whose wrapped output is the exact consistency function for data ~ N(mean, std^2): the
    probability-flow ODE map x_sigma -> x_{sigma_min} = mean + sqrt(std^2 + sigma_min^2) / sqrt(std^2 + sigma^2) * (x - mean).
    """

    def __init__(self, method: ConsistencyModel, mean: float, std: float) -> None:
        """Initializes the oracle for ``method``'s preconditioning."""
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.method, self.mean, self.std = method, mean, std
        self.noise_levels: list[float] = []

    def forward(
        self,
        x_in: torch.Tensor,
        t: torch.Tensor,
        condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Returns F such that c_skip * x + c_out * F is the exact consistency function."""
        del condition
        m = self.method
        sigma = torch.exp(4 * t).view(-1, *([1] * (x_in.ndim - 1)))
        self.noise_levels.append(float(sigma.flatten()[0]))
        x = x_in * torch.sqrt(sigma**2 + m.sigma_data**2)
        target = self.mean + (self.std**2 + m.sigma_min**2) ** 0.5 / torch.sqrt(self.std**2 + sigma**2) * (x - self.mean)
        c_skip = m.sigma_data**2 / ((sigma - m.sigma_min) ** 2 + m.sigma_data**2)
        c_out = (sigma - m.sigma_min) * m.sigma_data / torch.sqrt(sigma**2 + m.sigma_data**2)
        return (target - c_skip * x) / c_out


def test_exact_consistency_function_recovers_gaussian_data() -> None:
    """With the exact consistency function, the default sigma_max gives the data distribution in one and few steps."""
    torch.manual_seed(0)
    method = ConsistencyModel(sigma_data=1.0)
    for steps in (1, 4):
        samples = BaseConsistencyModelSampler(
            method, GaussianConsistencyOracle(method, 2.0, 0.5), device="cpu", steps=steps,
        ).sample(num_samples=50000, shape=[1])
        assert abs(float(samples.mean()) - 2.0) < 0.02, steps
        assert abs(float(samples.std()) - (0.5**2 + 0.05**2) ** 0.5) < 0.01, steps


def test_multistep_sampler_never_steps_at_sigma_min() -> None:
    """``steps`` model calls, all above sigma_min: re-noising to sigma_min would be a no-op."""
    method = ConsistencyModel()
    model = GaussianConsistencyOracle(method, 0.0, 1.0)
    BaseConsistencyModelSampler(method, model, device="cpu", steps=3).sample(num_samples=4, shape=[1])

    assert len(model.noise_levels) == 3
    assert abs(model.noise_levels[0] - method.sigma_max) < 1e-3
    assert all(level > method.sigma_min * 1.01 for level in model.noise_levels)
    assert model.noise_levels == sorted(model.noise_levels, reverse=True)


def test_ict_curriculum_doubles_scales_and_uses_online_teacher() -> None:
    """N(k) doubles from s0 to s1 in equal stages, and the target EMA rate is 0."""
    from generative_lib.consistency_model.method.improved_consistency_model import ImprovedConsistencyModel

    method = ImprovedConsistencyModel(initial_scales=10, final_scales=80)
    observed = []
    for step in range(0, 1000, 250):
        method.set_training_progress(train_step=step, total_train_steps=1000)
        observed.append(method.current_num_scales())

    assert observed == [11, 21, 41, 81]
    assert method.compute_target_ema_rate() == 0.0


def test_ict_noise_pairs_follow_discretized_lognormal() -> None:
    """Pair indices are drawn with the log-normal mass of each interval of the ascending grid."""
    from generative_lib.consistency_model.method.improved_consistency_model import ImprovedConsistencyModel

    torch.manual_seed(0)
    method = ImprovedConsistencyModel(p_mean=-1.1, p_std=2.0)
    sigmas = method._build_karras_sigmas(41, torch.device("cpu")).flip(0)
    idx = method._sample_level_pairs(sigmas, 200000)

    log_sigma = torch.log(sigmas[idx])
    assert bool((idx >= 0).all()) and bool((idx < 40).all())
    assert abs(float(log_sigma.mean()) - -1.1) < 0.25
    assert abs(float(log_sigma.std()) - 2.0) < 0.25


def test_ict_loss_is_finite_and_trains_the_online_model() -> None:
    """The weighted pseudo-Huber loss is positive and finite and back-propagates into the online model only.

    (It does not vanish for the exact consistency function: CT pairs share one noise draw, which is not the
    ODE trajectory, so only the gradient is unbiased in the limit, not the loss value.)
    """
    from generative_lib.consistency_model.method.improved_consistency_model import ImprovedConsistencyModel

    torch.manual_seed(0)
    method = ImprovedConsistencyModel(sigma_data=1.0)
    method.set_training_progress(train_step=0, total_train_steps=10)
    model, teacher = RecordingModel(), RecordingModel()
    loss = method.compute_loss(model, torch.randn(512, 2), teacher_model=teacher)["loss"]
    loss.backward()

    assert torch.isfinite(loss) and float(loss.detach()) > 0
    assert model.scale.grad is not None and teacher.scale.grad is None


def test_ict_trainer_samples_from_online_ema() -> None:
    """iCT samples from the EMA of the online model, not from the (unaveraged) target."""
    from generative_lib.consistency_model.method.improved_consistency_model import ImprovedConsistencyModel
    from generative_lib.consistency_model.trainer.improved import ImprovedConsistencyModelTrainer

    model = RecordingModel()
    trainer = ImprovedConsistencyModelTrainer(
        method=ImprovedConsistencyModel(),
        model=model,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
        feature_keys=[],
        label_keys=["x"],
        device="cpu",
    )
    assert trainer.get_sampling_model() is trainer.ema_model
