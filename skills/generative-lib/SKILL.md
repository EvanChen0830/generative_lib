---
name: generative-lib
description: Develop, train, sample, evaluate, or extend this PyTorch generative-model library. Use for Gaussian/CFG diffusion, flow matching, consistency models, inverse solvers, experiment tracking, and repository-conformant changes.
license: Complete terms in LICENSE
---

# Generative Lib

Use this skill for work that imports or changes the `generative_lib` package.
It is a modular PyTorch research library for Gaussian and CFG diffusion, flow
matching, consistency models, diffusion inverse problems, evaluation, and
experiment tracking.

## Start with the repository contract

1. Read `TODO.md` before choosing an implementation target, then inspect the
   closest example in `examples/` and the concrete implementation being used.
2. Keep reusable abstractions in `generative_lib/core/`; put method-specific
   behavior in its family directory (`diffusion/`, `flow_matching/`, or
   `consistency_model/`). Extend the appropriate base class instead of adding
   method-name conditionals to shared code.
3. Follow the local `.agent/rules/`: Google-style docstrings, Python 3.10+
   annotations, standard-library/third-party/local import grouping, absolute
   local imports, focused functions, and vectorized Torch operations.
4. Keep dataset items as flat dictionaries and configure the mapping at the
   trainer/sampler boundary. Do not hard-code domain batch keys in library
   code.
5. Put generated plots, samples, checkpoints, and tracker output beneath
   `runs/examples/<example-name>/`; `examples/` is source and short docs only.

## Data, model, and shape contracts

Each dataset item must be a flat dictionary, for example:

```python
{"features": condition, "labels": target, "info": metadata}
```

- `feature_keys` selects conditioning tensors and concatenates multiple values
  along the final axis. Use `feature_keys=[]` for unconditional training.
- `label_keys` selects the target tensor(s) `x`, also concatenated on the
  final axis.
- Models used by the built-in methods must accept `model(x, t, condition)`;
  unconditional models must accept `condition=None`.
- Direct conditional sampling returns `[B, num_samples, *shape]`; direct
  unconditional sampling returns `[num_samples, *shape]`; `batch_sample`
  returns `[N, num_samples, *shape]`.

## Use the implemented APIs

| Family | Method | Trainer | Sampler |
| --- | --- | --- | --- |
| Diffusion | `GaussianDiffusion`, `CFGDiffusion` | `BaseDiffusionTrainer` | `BaseDiffusionSampler` (`ddpm` or `ddim`) |
| Flow matching | `FlowMatching` | `BaseFlowMatchingTrainer` | `BaseFlowMatchingSampler` |
| Consistency | `ConsistencyModel` | `BaseConsistencyModelTrainer` | `BaseConsistencyModelSampler` |

Imports use the concrete `method`, `trainer.base`, and `sampler.base` modules
within each family. For diffusion inverse problems, use `DPSSampler`,
`RepaintSampler`, or `SDEditSampler` with a diffusion method; RePaint requires
a `MaskingOperator` where mask value `1` means observed.

Adapt existing examples before creating a new experiment:

- `two_moons_diffusion.py` for Gaussian/CFG diffusion and DDPM/DDIM sampling.
- `two_moons_flow.py` for flow matching.
- `two_moons_consistency.py` for consistency-model training and target-teacher
  sampling.
- `two_moons_inverse.py` for DPS, RePaint, and SDEdit.
- `test_evaluator.py` for evaluation smoke tests.

## Tracking, checkpoints, and evaluation

`Logger` is a Weights & Biases wrapper, not an MLflow wrapper. Use
`Logger(project_name=..., run_name=..., use_wandb=True, wandb_mode=...)` and
call `logger.finish()` when the run is complete. `wandb_mode="offline"` keeps
an experiment local.

Use `ModelTracker` for checkpoint lifecycle. It saves `last.pt` every epoch,
updates `best.pt` when its configured metric improves, and preserves a W&B run
ID for resume. `tracker.load_best(model)` loads model weights in place and
returns the checkpoint dictionary; do not load its state a second time.

For held-out distribution comparisons, use `Evaluator(feature_key=...)` or
`compute_statistics` plus `calculate_frechet_distance`. Evaluate generated and
real tensors in the same normalization space. When there is more than one
generated path per item, explicitly choose how paths are reduced or flattened
before calculating a metric.

## Change and verification workflow

- Start general/shared work from `develop`; use a focused feature branch for a
  method family. Keep `main` releasable.
- Make focused conventional commits in the form
  `<type>(<lowercase-scope>): <imperative summary>`.
- Do not commit datasets, checkpoints, run directories, logs, or generated
  figures.
- Verify an implementation with the nearest toy example or focused smoke test,
  then run the relevant lint/type/test checks available in the repository.
- For stochastic or numerical changes, test a meaningful invariant or an
  independent reference rather than only accepting a visual result.

## Common integration mistakes

- A non-dictionary training batch fails in `BaseTrainer`.
- Missing feature or label keys mean the trainer configuration does not match
  the dataset dictionary.
- Diffusion models receive integer training indices, while samplers may supply
  normalized float time; model time embeddings must support both conventions
  used by the selected method/example.
- Use the consistency trainer's `get_sampling_model()` for consistency sampling
  so generation uses its target teacher rather than the actively optimized
  model.
