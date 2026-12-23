# Sovereign Prediction Engine

**I like my probabilities the way I like my money: independently verifiable.**

Everybody wants an AI that can predict the future. I'd settle for one that can prove it understood the past. :)

So I built an experimental forecasting engine in **Python, Rust & Go** that takes an AI's opinion, runs it through mathematics, and produces a probability you can actually test. It runs locally, on hardware you control, without making you rent an oracle from somebody else's cloud.

The model is allowed to have an opinion. It is not allowed to declare itself correct.

[![Research engine tests](https://github.com/kyronaextra/sovereign-prediction-engine/actions/workflows/tests.yml/badge.svg)](https://github.com/kyronaextra/sovereign-prediction-engine/actions/workflows/tests.yml)

> **Research status:** The engine works on synthetic experiments. The Python, Rust and Go pipeline passes CI. Real-world forecasting skill and profitability are unproven. No exchange account, API key, or order execution is required.

## For anyone who didn't spend their childhood doing calculus

Imagine a weather app tells you there's a 70% chance of rain.

What does that actually mean? If it makes that same prediction 100 times, you would expect rain on roughly 70 of those occasions. If it rains 20 times instead, the app doesn't just have bad luck. Its confidence probably needs some explaining.

That's **calibration**.

Now replace the weather app with an AI making predictions about uncertain events. I don't want to give it extra credit because it writes a particularly seductive explanation. I want to know what it believed, why it believed it, how uncertain it was, and what actually happened.

This engine turns those questions into measurable research.

## The math, translated into English

One forecast goes through the entire pipeline, rather than asking four different algorithms to argue with each other.

| Mathematics | What it does |
| --- | --- |
| Bayesian inference | Changes an existing belief when new evidence arrives. |
| Markov chains | Models how a situation might move between states over time. |
| Shannon entropy | Measures how uncertain the forecast is. |
| Convex optimization | Learns how much influence each forecasting signal should have. |
| Statistical calibration | Tests and adjusts confidence using separately observed outcomes. |
| Monte Carlo simulation | Explores many possible scenarios through the same fitted pipeline. |
| Interval arithmetic | Shows how changing bounded inputs changes the answer. |
| Expected value | Calculates the theoretical value of a hypothetical decision, after its stated costs. |

The computer returns a probability, an uncertainty interval, a reproducible forecast ID, and the mathematics behind it. The interval and simulation results describe uncertainty under the assumptions of the model; they're not a guarantee of what the world will do.

Basically, the model gets to think. The math gets to cross-examine it.

## Three languages. One engine.

```mermaid
flowchart LR
    A[Model opinions + observed evidence] --> B[Python: train and calibrate]
    B --> C[Versioned research artifact]
    C --> D[Go: parallel worker pool]
    D --> E[Rust: numerical computation]
    E --> F[Probabilities and uncertainty]
    F --> G[Reproducible research record]
```

- **Python** is the research department: statistical fitting, calibration and independent verification.
- **Rust** is the mathematics department: Bayesian odds, temporal state models, simulation, entropy, intervals and checked fixed-point arithmetic.
- **Go** is the operations department: distributes work to persistent, concurrent processes and returns results in the right order.

Why make an LLM spend thousands of tokens on calculations a few CPU cores can do mechanically? Save the intelligence for hypotheses. Save the GPU for inference. Let the numbers do their job.

## I'm particularly fond of receipts.

In the [verified GitHub CI experiment](https://github.com/kyronaextra/sovereign-prediction-engine/actions/runs/50106322664), the native pipeline processed 72 synthetic forecasts with 16 simulated scenarios per forecast:

| Measured on the same CI runner | Forecasts per second |
| --- | ---: |
| Python reference worker | 640 |
| Rust + Go, three persistent workers | 8,348 |

**13.1× worker-stage throughput.** Including preparation and independent verification, the same batch took approximately 107 ms using the native workers versus 241 ms using the Python reference. All 18 Python tests, eight Rust unit tests, Go worker tests and cross-language parity checks passed.

A little nuance before anyone starts making investor decks: process startup makes the native path slower on small point-only batches. These measurements use synthetic data on one CI runner, not real market forecasts, and do not establish profit, predictability or speed on your machine. There's an automated benchmark sweep so you can reproduce the experiment instead of trusting my screenshot.

## Why I'm interested in this

I'm not really interested in building another black box that confidently tells people what to do with their money.

I'm interested in **intellectual and computational independence**. The same mathematical infrastructure a large institution can use should also be inspectable by a curious person with a laptop. If intelligence is going to participate in economic systems, I want to understand what its confidence is actually worth before anybody assigns it financial authority.

For people building research systems, trading infrastructure, or genuinely curious about how machines reason under uncertainty, the interesting part is the architecture:

- A locally runnable, reproducible pipeline instead of opaque model confidence.
- Separate estimator identities so new models or prompts don't inherit unearned calibration history.
- Chronological evaluation on unseen outcomes, with earlier unresolved observations purged.
- A native CPU math path that can scale across workers without redundant inference.
- Measured performance and an inspectable probability trace, rather than promises of alpha.

I think that's a better starting point than an AI with a brokerage account and an attitude.

## Make it run

The quickest experiment needs **Python 3.10+** and nothing else.

```bash
git clone https://github.com/kyronaextra/sovereign-prediction-engine.git
cd sovereign-prediction-engine
python3 automation.py demo --n 800 --draws 128 --verify
```

You'll get a fitted model artifact, a calibration report, forecast records, and timing results in `automation-results/`. The demo uses synthetic data, so you can play with the math without funding anything.

For the faster, three-language version, install Rust/Cargo and Go, then run:

```bash
cargo build --release --manifest-path rust-core/Cargo.toml
(cd runner && go build -o ../math-runner .)

python3 automation.py demo --n 800 --draws 128 --verify \
  --runner ./math-runner --worker ./rust-core/target/release/math-worker \
  --workers 4
```

Want to see how fast it is on **your own hardware**?

```bash
python3 benchmark.py --runner ./math-runner \
  --worker ./rust-core/target/release/math-worker \
  --workers 1,2,4,6 --draws 0,128 --repeats 3
```

Everything you need to understand the input contract, mathematical assumptions, training process, uncertainty model and verification protocol is in [the engineering notes](docs/ENGINE.md).

## Score forecasts offline

The [brier CLI](BRIER.md) records binary forecasts before resolution, appends outcomes with evidence references, and reports Brier score and log loss against a fixed 50% baseline. No model calls or dependencies. The scorer measures observed forecasting quality; it does not establish calibration or profitability by itself.

## What I haven't solved yet

The engine currently forecasts binary events with three temporal states. There is no historical venue dataset or live LLM adapter included, no validated real-world forecasting edge, and not every source of uncertainty is modeled. The next meaningful experiment is to collect observations before their events resolve, evaluate them out of sample, and see whether the confidence deserves its name.

No, it doesn't predict the future. No, it doesn't print money.

But it makes a particular kind of nonsense much harder to get away with: sounding certain about something you haven't actually measured.

**Always learning. Always experimenting. Occasionally questioning the infrastructure of society. Then demo'ing something better.**

~ Ky
