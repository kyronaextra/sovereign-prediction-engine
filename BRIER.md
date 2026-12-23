# brier

Small, offline binary-forecast logger and scorer. Python 3.10+, standard library
only. No model, network, GPU, order placement, or API key.

Use Git Bash from the repository root. These commands are synthetic examples:

```bash
python brier.py --file demo-forecasts.jsonl log demo-1 0.8 --estimator model-v1
python brier.py --file demo-forecasts.jsonl log demo-2 0.3 --estimator model-v1
python brier.py --file demo-forecasts.jsonl resolve demo-1 1 --source "synthetic fixture"
python brier.py --file demo-forecasts.jsonl resolve demo-2 0 --source "synthetic fixture"
python brier.py --file demo-forecasts.jsonl score --estimator model-v1
```

Use a **new** file for each demo; forecast IDs cannot be reused. Omit
`--file` to keep data at `~/.brier/forecasts.jsonl` outside the checkout.
Do not commit private forecast logs. Save a backup if they matter.

- `log ID P [--estimator NAME] [--question TEXT]`: record a binary probability
  from 0 to 1. Use the engine's forecast ID and explicitly version estimator
  names (including model/prompt revisions). Log before the outcome is known.
- `resolve ID 0|1 --source TEXT`: record an observed result and its evidence
  reference. The source is user-supplied, not fetched or independently verified.
- `score [--estimator NAME]`: report averages across resolved forecasts only,
  count pending forecasts separately, and compare with a constant 50% baseline.
  With no filter, the report pools all estimator identities.

The file is JSON Lines: each forecast or resolution is a new timestamped
record. Duplicate IDs, duplicate resolutions, invalid probabilities and
invalid ledger records fail instead of silently changing the scoring population.
The CLI locks the log while reading or writing and flushes writes to disk.
If a killed process leaves a `.lock` file, verify no CLI is running before
manually deleting the lock. A partial record fails closed; preserve a backup
before reviewing or repairing the file.

## Interpretation

For binary outcome y and forecast p, Brier = mean((p-y)^2) with range [0,1].
Log loss = negative mean of log(p) for y=1 and log(1-p) for y=0, using natural
logs. Lower is better for both. A confidently wrong 0% or 100% forecast has
infinite log loss; the report emits `null` plus `infinite_log_loss: true`
rather than silently clipping or emitting invalid JSON. No resolved events
also returns null scores but the infinite flag is false.

The two example forecasts yield Brier 0.065 and log loss about 0.289909,
compared with the 50% baseline of 0.25 and 0.693147. Floating-point results may
have extra digits. A mean probability versus event rate is a coarse diagnostic,
not a reliability curve. Proper scoring measures predictive quality, not
calibration alone; evaluate a large, representative, chronological sample
with reliability bins and uncertainty estimates before claiming calibration
or predictive edge. A local append-only interface is not a tamper-proof ledger,
and local timestamps cannot independently prove forecasts preceded outcomes.

## Verification

```bash
python -m unittest discover -s tests -p test_brier.py -v
```

This fixture suite verifies hand-derived scores, endpoint behavior, incomplete
forecasts, estimator isolation, rejection of invalid and duplicate records,
corrupted logs, serialization and write locking. It does not use market data.
