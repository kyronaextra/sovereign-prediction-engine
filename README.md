# Sovereign Probabilistic Prediction Engine

A local, experimental binary forecasting laboratory. Bayesian evidence, Markov dynamics, model hypotheses, entropy, convex optimization, held-out calibration, uncertainty propagation, and deterministic expected-value arithmetic form **one pipeline**.

Not a trading system: no venue connections, credentials, automated deployment, or order execution. The model is an open research input, not a privileged arbiter. Change the models, prompts, evidence, transitions, and mathematical hypotheses in separate experiments.

## Run on WSL / Linux

Python 3.10+, standard library only.

```bash
python3 engine.py demo
python3 -m unittest discover -s tests -v
```

The demo generates **synthetic** labeled data, a versioned fitted artifact, a chronological holdout report, example input and a reproducible example forecast under `demo-results/`.

```bash
python3 engine.py generate --out data.json --n 800 --seed 73
python3 engine.py train --data data.json --artifact artifact.json --report report.json
python3 engine.py predict --artifact artifact.json --input demo-results/example-input.json --seed 2026 --draws 512
```

Optional checked Rust arithmetic (requires Cargo):

```bash
cargo test --manifest-path rust-core/Cargo.toml
cargo build --manifest-path rust-core/Cargo.toml
python3 engine.py predict --artifact artifact.json --input demo-results/example-input.json \
  --rust-core rust-core/target/debug/sovereign-ev
```

The engine independently computes the fixed-point result in Python and requires exact equality when the Rust binary is requested.

## One mathematical flow

1. **Prior**: an externally supplied probability (e.g. a market-implied prior), not assumed to be correct.
2. **Bayesian evidence**: add log-likelihood ratios to prior log-odds. Average weighted signals within declared dependent groups; sum across groups. This tempering is a modeling heuristic, not exact inference under arbitrary dependence.
3. **Temporal forecast**: estimate a three-state transition matrix using smoothed transition counts on matured training trajectories. Given current state distribution, advance by the specified number of time steps; combine terminal-state probabilities with Beta-smoothed conditional outcome frequencies.
4. **Optimized fusion**: learn regularized logistic weights on prior, Bayesian, Markov and LLM logits plus Shannon entropy features. A convex objective learns the contribution of each signal, including correlated inputs.
5. **Calibration**: fit a monotone Platt mapping on a *separate later* chronological segment. The output is one calibrated probability, not four competing predictions.
6. **Uncertainty**: propagate bounded prior/model/evidence inputs by interval arithmetic with fitted Markov parameters fixed. Seeded posterior scenario simulations draw Dirichlet transition rows, Beta terminal rates and bounded uncertain inputs; each draw travels through the same fusion and calibration. Quantiles summarize scenario sensitivity. They are not validated confidence/credible intervals for the true event probability (blend/calibration coefficient uncertainty and dependency misspecification are not modeled).
7. **Expected value**: for an illustrative binary $1 settlement claim, convert the forecast to Q32.32 integer probability and compute `floor((p_q32*1_000_000 - (price_micros+cost_micros)*2^32)/2^32)`. All cost inputs are hypothetical research inputs, not venue quotes. Rust implementation can be cross-checked against Python.

## Input contract

Input is a JSON object for prediction, or an array of labeled objects for training. See generated example input. Required fields:

- `event_id`: unique event ID; v0.1 supports one observation per event.
- `as_of`, `resolution_at`: integer Unix seconds; horizon aligns exactly.
- `step_seconds`, `horizon_steps`: common fixed time-step length and forward step count, 1–100; require resolution_at = as_of + step_seconds × horizon_steps.
- `history`: ordered equally spaced states ending at the observation instant; state codes 0/1/2 must use one versioned feature definition (e.g., low/neutral/high). The engine does not infer states from raw text or prices.
- `prior`, `model_probability`: probabilities in [0,1]. Optional `prior_bounds`, `model_bounds` contain the points and describe research sensitivity.
- `evidence`: array of records with id, group, observed_at (not after as_of), natural-log likelihood ratio; optional weight (0–1) and log_lr_bounds. Use documented provenance and predeclared dependence groups. Do not treat an LLM-generated score as an empirical likelihood ratio unless separately validated.
- `estimator`: model_id plus SHA-256 prompt_hash and context_pipeline_hash. Fit artifacts only on one estimator identity at a time. Artifact digest protects against accidental mutation; a hash is not authentication.
- `context_hash`: SHA-256 of actual observation context. IDs/hashes are supplied by the local adapter and should be generated from real immutable inputs.
- Optional integer `price_micros` and `cost_micros`: hypothetical cost inputs for EV, expressed in millionths of payout currency per share.

Labeled training-only fields: `outcome` (0/1), `future_path` (exactly horizon_steps subsequent states). Prediction rejects future labels. Only resolved and verified events are appropriate training data. Void/missing outcomes should be excluded with separately recorded reasons.

## Evaluation protocol

Disjoint chronological partitions: 45% Markov estimation, next 20% fusion fit, next 17% calibration fit, final 18% holdout. Purge earlier labels maturing at or after the next segment begins. Require both classes and adequate data in each partition. Reject repeated event IDs to avoid obvious group leakage; real correlated events require additional temporal/group designs.

Report Brier, negative log-likelihood, reliability bins/counts and ECE versus raw prior, raw LLM, uncalibrated fusion and training base-rate forecast. The synthetic demo is a plumbing and statistical-method demonstration, not evidence of forecast skill, profit, or market calibration. Repeated use of holdout results for tuning invalidates their independence; use a new holdout for each later research cycle.

## Integration with Pi

First establish the observation contract with the local model's adapter. Store exact model/prompt/context versions and ground any evidence in original time-stamped observations. Fit a separate artifact for each pipeline identity. Invoke the engine with an observation JSON and consume its versioned output; use the scenario interval, final entropy, forecast ID and artifact ID in your research journal. The prior portable prediction-market skills can call this engine to supply a structured probability; its current APIs are not wired into the skills or JANA's Rust gate automatically.

## Limitations

Binary events only; three fixed states; first-order homogeneous transition model; conditional-independence heuristic between evidence groups; linear logistic fusion; no explicit cross-event covariance or distribution shift correction. There is no backing venue dataset or live LLM adapter in this prototype. Python floating-point replay is tested on the same runtime, not guaranteed bit-identical across every platform. The Rust EV arithmetic is exact for the integer inputs. Empirical calibration requires independently collected and correctly matured real observations.
