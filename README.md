# DICE-GTEP

Decision-focused learning prototype for generation-transmission expansion planning.

This first baseline implements a two-stage stochastic GTEP MILP:

- first-stage candidate generator and line investment decisions
- second-stage DC dispatch under multiple demand/renewable scenarios
- load shedding with a large penalty to keep the model feasible
- IEEE test-case topology and base load data from `pandapower.networks`

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python -m delta_gtep.solve_baseline
```

The baseline uses Pyomo with HiGHS through `highspy`.

Use `--case toy` to run the original small sanity-check instance.
Supported pandapower cases are `ieee14`, `ieee30`, `ieee39`, `ieee57`,
`ieee118`, and `ieee300`. Larger cases are useful for prediction experiments,
but probabilistic/autograd/ES methods solve many MILPs and should usually start
from `ieee30` or `ieee57`.

## Probabilistic CO Layer

The first implementation of the paper method treats candidate investment costs
as the objective vector `theta`, solves GTEP as a black-box oracle, and averages
solutions under stochastic perturbations:

```bash
python -m delta_gtep.run_probabilistic_layer --case ieee14 --samples 8 --noise-scale 0.2
```

The default perturbation is multiplicative, which preserves positive costs.

## Learning By Experience

The first training loop learns surrogate investment-cost parameters by minimizing
the true cost of decisions produced by the perturbed GTEP oracle:

```bash
python -m delta_gtep.train_experience --case ieee14 --iterations 8 --samples 6
```

This is an evolution-strategy style gradient estimator over the probabilistic
layer. It is intentionally small and solver-centric, so it can be replaced by a
PyTorch model once the decision-focused loop is stable.

## Feature Model + Autograd Layer

The PyTorch path generates synthetic feature-conditioned GTEP samples, trains
`theta = model(x)`, and backpropagates through an additive perturbed GTEP layer:

```bash
python -m delta_gtep.train_torch_model --case ieee14 --dataset-size 4 --epochs 3 --layer-samples 2
```

The custom autograd layer estimates the Jacobian of the expected first-stage
solution using additive perturbations and antithetic oracle calls.

## Experiment Comparison

Run a compact comparison over synthetic feature-conditioned samples:

```bash
python -m delta_gtep.compare_experiments --case ieee14 --train-size 4 --validation-size 1 --test-size 3 --epochs 3
```

Or load parameters from a JSON config:

```bash
python -m delta_gtep.compare_experiments --config configs/compare_ieee14.json
```

Command-line flags override values from the config file:

```bash
python -m delta_gtep.compare_experiments --config configs/compare_ieee30.json --seed 3 --json
```

Run several consecutive seeds and report aggregate mean/std metrics:

```bash
python -m delta_gtep.compare_experiments --config configs/compare_ieee14.json --seed-count 5
```

Write the final payload to a JSON file:

```bash
python -m delta_gtep.compare_experiments \
  --config configs/compare_ieee14.json \
  --json-out outputs/ieee14_summary.json
```

Write the terminal-style report table to a text file:

```bash
python -m delta_gtep.compare_experiments \
  --config configs/compare_ieee14.json \
  --table-out outputs/ieee14_report.txt
```

When multiple seeds are requested, seeds run in parallel and each completed seed
prints immediately. Use `--seed-workers N` to control parallelism; `0` chooses
an automatic worker count.

Methods reported by default:

- `oracle_true_theta`: solves with each sample's true investment costs
- `nominal_theta`: ignores features and uses the original case costs
- `train_mean_theta`: ignores features and uses the training-set mean costs
- `feature_probabilistic_layer`: regression-warm-started perturbed GTEP optimization layer

The project method is `feature_probabilistic_layer`: it predicts `theta`, solves
GTEP under additive perturbations `theta + epsilon * noise`, averages the
first-stage decisions, and backpropagates through the estimated expected
decision Jacobian. It uses regression pretraining only as an initialization
step; `feature_theta_regression` is no longer reported as a comparison method.
The probabilistic fine-tuning step uses a smaller
`--prob-layer-learning-rate` and only replaces the warm start when validation
cost improves by at least `--prob-layer-min-improvement`.

Add `--include-es` to also run the slower per-sample learning-by-experience
reference method.

Use `--no-skip-feature-es` to also run the optional shared experience-based ES
reference method.

`feature_experience_es` uses the optional validation split to keep the best
intermediate model by validation true cost, so increasing
`--feature-es-iterations` no longer forces the final iteration to be used.
Use `--feature-es-patience 0` to disable early stopping.
By default, it starts from the same internal regression-pretrained weights and
then fine-tunes by true decision cost. Use `--feature-es-init mean` to recover
the older train-mean initialization.

## Project Notes

- `docs/METHOD.md`: Chinese method description for the course project
