## Examples

This folder should contain source example scripts only.

Current examples:
- `two_moons_diffusion.py`: conditional diffusion / CFG sampling on two moons
- `two_moons_edm.py`: conditional EDM (Karras et al. 2022) on two moons; compares Heun, Euler,
  stochastic churn and CFG against a held-out test set (FD + sliced Wasserstein)
- `two_moons_consistency.py`: consistency training on two moons. Run conditional
  and unconditional models separately with ``--mode conditional`` and
  ``--mode unconditional``. ``--recipe ct`` (default: EDM warm start + EMA-teacher CT)
  is the quality-oriented configuration; ``--recipe ict`` trains improved CT
  (Song & Dhariwal 2023) from scratch.
- `two_moons_flow.py`: unconditional flow matching on two moons
- `two_moons_inverse.py`: inverse-problem samplers on top of diffusion
- `test_evaluator.py`: evaluator and metric smoke test

Generated outputs should not be written back into `examples/`.
Use `runs/examples/<example-name>/` for plots, checkpoints, Weights & Biases data, and sampled arrays.

Source-only policy:
- keep `.py` example scripts here
- keep short documentation here
- do not keep generated `.png`, `.npz`, checkpoints, `Weights & Biases run data, `logs/`, or nested output folders here
