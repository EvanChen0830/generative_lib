import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import make_moons
from torch.utils.data import DataLoader

from generative_lib.diffusion.method.edm import EDMDiffusion
from generative_lib.diffusion.sampler.edm import EDMSampler
from generative_lib.diffusion.trainer.base import BaseDiffusionTrainer
from generative_lib.metrics.distance import calculate_frechet_distance, compute_statistics
from generative_lib.utils.logger import Logger
from generative_lib.utils.tracker import ModelTracker


class FourierEmb(nn.Module):
    """Sinusoidal embedding of the continuous EDM noise input c_noise = log(sigma) / 4."""

    def __init__(self, dim: int, scale: float = 16.0):
        super().__init__()
        self.register_buffer("freqs", torch.exp(torch.linspace(0, math.log(scale), dim // 2)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = x[:, None] * self.freqs[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class EDMMLP(nn.Module):
    """MLP F(x, c_noise, class) for 2-D data; class ids {0, 1} plus the unconditional token -1 -> id 2."""

    def __init__(self, data_dim=2, cond_dim=64, time_dim=128, hidden_dim=256):
        super().__init__()
        self.cond_emb = nn.Embedding(3, cond_dim)
        self.time_mlp = nn.Sequential(FourierEmb(time_dim), nn.Linear(time_dim, hidden_dim), nn.SiLU())
        self.net = nn.Sequential(
            nn.Linear(data_dim + cond_dim + hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, data_dim),
        )

    def forward(self, x, c_noise, condition):
        cond_ids = condition.squeeze(-1).long()
        cond_ids = torch.where(cond_ids < 0, torch.full_like(cond_ids, 2), cond_ids)
        inp = torch.cat([x, self.cond_emb(cond_ids), self.time_mlp(c_noise.float())], dim=-1)
        return self.net(inp)


def sliced_wasserstein(a: np.ndarray, b: np.ndarray, num_projections: int = 256, seed: int = 0) -> float:
    """Mean 1-D Wasserstein-1 distance over random projections (equal-size samples)."""
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(num_projections, a.shape[1]))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    n = min(len(a), len(b))
    pa = np.sort((a[:n] @ dirs.T), axis=0)
    pb = np.sort((b[:n] @ dirs.T), axis=0)
    return float(np.abs(pa - pb).mean())


def frechet(a: np.ndarray, b: np.ndarray) -> float:
    mu_a, sig_a = compute_statistics(a)
    mu_b, sig_b = compute_statistics(b)
    return float(calculate_frechet_distance(mu_a, sig_a, mu_b, sig_b))


def evaluate(samples: np.ndarray, labels: np.ndarray, ref: np.ndarray, ref_labels: np.ndarray) -> dict[str, float]:
    """FD / sliced-W against the held-out set, overall and per class."""
    metrics = {"fd": frechet(samples, ref), "swd": sliced_wasserstein(samples, ref)}
    for c in (0, 1):
        metrics[f"fd_c{c}"] = frechet(samples[labels == c], ref[ref_labels == c])
        metrics[f"swd_c{c}"] = sliced_wasserstein(samples[labels == c], ref[ref_labels == c])
    return metrics


def build_parser():
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Two-moons EDM example")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--num-samples", type=int, default=2500, help="Samples per class.")
    parser.add_argument("--train-size", type=int, default=20000)
    parser.add_argument("--test-size", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--steps", type=int, default=18, help="Karras schedule length N (Heun NFE = 2N - 1).")
    parser.add_argument("--sigma-data", type=float, default=1.0, help="Data is standardized, so ~1.")
    parser.add_argument("--sigma-max", type=float, default=80.0)
    parser.add_argument("--cond-drop-prob", type=float, default=0.1)
    parser.add_argument("--guidance-scale", type=float, default=1.5)
    parser.add_argument("--s-churn", type=float, default=10.0)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--use-ema", action="store_true")
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=repo_root / "runs" / "examples" / "two_moons_edm")
    parser.add_argument("--wandb-mode", type=str, default=None)
    parser.add_argument("--run-name", type=str, default="EDM_Check")
    parser.add_argument("--project-name", type=str, default="TwoMoons")
    parser.add_argument("--save-every", type=int, default=25)
    return parser


def main():
    args = build_parser().parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = output_dir / "two_moons_edm_comparison.png"
    samples_path = output_dir / "two_moons_edm_samples.npz"
    summary_path = output_dir / "two_moons_edm_metrics.txt"

    X, y = make_moons(n_samples=args.train_size, noise=0.05, random_state=args.seed)
    X_mean, X_std = X.mean(axis=0), X.std(axis=0)
    X_norm = (X - X_mean) / X_std
    X_test, y_test = make_moons(n_samples=args.test_size, noise=0.05, random_state=args.seed + 1)
    X_test_norm = (X_test - X_mean) / X_std

    dataset_list = [
        {"position": torch.tensor(X_norm[i]).float(), "class": torch.tensor([y[i]]).float()}
        for i in range(len(X))
    ]
    train_loader = DataLoader(dataset_list, batch_size=args.batch_size, shuffle=True)

    model = EDMMLP(hidden_dim=args.hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    method = EDMDiffusion(
        sigma_data=args.sigma_data, sigma_max=args.sigma_max,
        cond_drop_prob=args.cond_drop_prob, unconditional_value=-1.0,
    )

    logger = Logger(project_name=args.project_name, run_name=args.run_name, use_wandb=True, wandb_mode=args.wandb_mode)
    logger.log_params({**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "device": device})
    logger.set_tags({"example": "two_moons_edm", "method": "edm"})
    tracker = ModelTracker(
        exp_name=args.project_name, model_name="EDM", save_dir=str(output_dir / "checkpoints"),
        logger=logger, save_every_n_epochs=args.save_every,
    )
    trainer = BaseDiffusionTrainer(
        method=method, model=model, optimizer=optimizer, scheduler=scheduler,
        feature_keys=["class"], label_keys=["position"], device=device, tracker=tracker,
        use_ema=args.use_ema, ema_decay=args.ema_decay,
    )
    print("Training EDM...")
    trainer.fit(train_loader, epochs=args.epochs, resume=args.resume)

    cond = torch.cat([torch.zeros(args.num_samples, 1), torch.ones(args.num_samples, 1)])
    labels = cond.squeeze(-1).numpy().astype(int)
    configs = {
        f"heun_{args.steps}": dict(solver="heun", steps=args.steps),
        f"euler_{2 * args.steps - 1}": dict(solver="euler", steps=2 * args.steps - 1),
        f"heun_{args.steps}_churn{args.s_churn:g}": dict(solver="heun", steps=args.steps, s_churn=args.s_churn),
        f"heun_{args.steps}_cfg{args.guidance_scale:g}": dict(
            solver="heun", steps=args.steps, guidance_scale=args.guidance_scale),
    }

    torch.manual_seed(args.seed)
    results, samples = {}, {}
    for name, kwargs in configs.items():
        sampler = EDMSampler(method, trainer.get_sampling_model(), device, feature_keys=["class"], **kwargs)
        with torch.no_grad():
            s = sampler.sample(num_samples=1, shape=[2], condition=cond).squeeze(1).cpu().numpy()
        samples[name] = s
        results[name] = evaluate(s, labels, X_test_norm, y_test)
    results["reference_train_vs_test"] = evaluate(X_norm[: len(labels)], y[: len(labels)], X_test_norm, y_test)

    header = f"{'config':<28}" + "".join(f"{k:>10}" for k in next(iter(results.values())))
    rows = [header] + [f"{n:<28}" + "".join(f"{v:>10.4f}" for v in m.values()) for n, m in results.items()]
    summary_text = "\n".join(rows + [f"Figure: {figure_path}", f"Samples: {samples_path}"])
    summary_path.write_text(summary_text)
    print(summary_text)

    fig, axes = plt.subplots(1, len(samples) + 1, figsize=(5 * (len(samples) + 1), 5), sharex=True, sharey=True)
    panels = [("held-out test set", X_test_norm, y_test)] + [(n, s, labels) for n, s in samples.items()]
    for ax, (title, data, lab) in zip(axes, panels):
        denorm = data * X_std + X_mean
        ax.scatter(*denorm[lab == 0].T, c="tab:cyan", s=4, alpha=0.5, label="Class 0")
        ax.scatter(*denorm[lab == 1].T, c="tab:orange", s=4, alpha=0.5, label="Class 1")
        subtitle = "" if title not in results else f"\nFD {results[title]['fd']:.4f}  SWD {results[title]['swd']:.4f}"
        ax.set_title(title + subtitle)
    axes[0].legend(loc="lower left")
    plt.tight_layout()
    fig.savefig(figure_path, dpi=120)
    plt.close(fig)
    np.savez(samples_path, x_mean=X_mean, x_std=X_std, labels=labels, **samples)

    logger.log_metrics({f"{n}/{k}": v for n, m in results.items() for k, v in m.items()}, step=args.epochs)
    logger.log_artifact(str(figure_path), artifact_path="figures")
    logger.log_artifact(str(samples_path), artifact_path="samples")
    logger.log_artifact(str(summary_path), artifact_path="reports")
    logger.finish()


if __name__ == "__main__":
    main()
