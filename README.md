# aml-alert-triage

A synthetic evaluation for models and agents in a regulated setting: triaging anti-money-laundering alerts
for a Nigerian bank. Built as a [verifiers](https://github.com/PrimeIntellect-ai/verifiers) v1 taskset.

Each task is one account's activity over a review window. The model must give three things:

```json
{"alert_probability": 0.82, "typology": "MULE", "action": "alert"}
```

- `alert_probability`: its probability that the account matches any laundering typology.
- `typology`: `STRUCTURING`, `LAYERING`, `MULE`, or `NONE` for ordinary activity.
- `action`: `alert` (an analyst investigates), `clear` (nobody looks again), or `escalate` (a person reviews it).

All data is synthetic. No bank, customer or transaction in it is real.

## Why this task

A transaction-monitoring team does not need a model that is right on average. It needs one that knows when it is not
sure. So the task scores the decision, the named pattern and the calibration of the probability separately, and it
gives the model a third option: hand the case to a person. That option costs analyst time, so it earns partial credit,
never full credit.

## Scoring

Three deterministic rewards per case, each from 0 to 1. The rollout reward is their weighted sum.

| Reward | Weight | What it measures |
|---|---|---|
| `decision` | 0.50 | 1 for alerting on a laundering case or clearing a legitimate one. 0.5 for escalating, whatever the truth. 0 for a missed case or a false alert. |
| `typology` | 0.25 | 1 if the named typology is right, `NONE` included. |
| `calibration` | 0.25 | `1 - (p - y)^2`, the complement of the Brier score for the case. |

A reply that cannot be parsed scores zero on all three. The three outcome values are config, so a bank that prices a
missed case differently from a false alert can say so:

```bash
uv run vf-run aml-alert-triage -n 50 --env.taskset.task.escalation-credit 0.3
```

Whole-run statistics (AUC, Brier score, precision and recall, calibration by probability band, results by case
family) come from `aml_alert_triage.scoring.summarize`, which uses the same functions as the rewards.

## Data

Three splits, disjoint by seed. A test checks that no case appears in two of them.

| Split | Cases | Positive | Use |
|---|---|---|---|
| `train` | 3,900 | 1,546 | Post-training. |
| `eval` (default) | 900 | 384 | Development evaluation. |
| `benchmark450` | 450 | 192 | The held-out set first used in October 2026. Do not train on it. |

Each split mixes two kinds of case:

- **Generated:** about 70% legitimate salaried accounts and 30% clear structuring, layering and mule patterns.
- **Borderline families**, written to sit where fixed rules fail:
  - `weak_structuring`: deposits at 50 to 78% of the reporting threshold, below a typical rule's floor.
  - `near_threshold_legit`: ordinary accounts with one or two large, legitimate inflows near the threshold.
  - `small_mule`: a young account with a few payers and most of the money sent back out, under a materiality floor.

The cases come from a generator in a private codebase. This repository ships the exported cases only.
`tools/build_data.py` documents exactly how they were built and with which seeds.

## Baselines that need no model

`python3 tools/baselines.py benchmark450`

| Policy | Reward | Decision | Typology | Brier | AUC | Precision | Recall | Escalated |
|---|---|---|---|---|---|---|---|---|
| Rules detector | 0.892 | 0.904 | 0.836 | 0.077 | 0.96 | 0.97 | 0.80 | 0% |
| Rules, escalating the uncertain band | 0.883 | 0.888 | 0.836 | 0.077 | 0.96 | 1.00 | 0.89 | 14% |
| Always escalate | 0.581 | 0.500 | 0.573 | 0.250 | 0.50 | | | 100% |
| Always clear | 0.573 | 0.573 | 0.573 | 0.427 | 0.50 | | 0.00 | 0% |
| Always alert | 0.371 | 0.427 | 0.204 | 0.573 | 0.50 | 0.43 | 1.00 | 0% |

The rules detector is perfect on the generated cases and weak on the borderline ones: it alerts on 62% of weak
structuring and names none of it correctly, and it catches 62% of small mules. That gap is what a learned model has
to close without raising false alerts on the near-threshold legitimate accounts.

## A leak this environment fixes

The October 2026 test passed each counterparty's generator name to the model: `employer-12`, `biller-3`,
`collector-7-0`, `onward-3-1`, `mule-out-9`. Those names give the label away.

`tools/baselines.py` includes a policy that reads nothing but those original names. On all 450 October cases it
scores 1.000 on decision and typology, with an AUC of 1.00. So a model could have reached a perfect score in October
without looking at a single amount or timestamp, and the model results from that test cannot be trusted as evidence
of reasoning about the transactions.

This environment replaces every counterparty name with a neutral one (`cp-01`, `cp-02`) in an order shuffled per
case. Distinct counterparties stay distinct, because fan-in is a real signal. A test asserts that no label word
appears in the default prompt. The original names are kept in a private field, and `--env.taskset.leak-names true`
restores them, so the size of the leak can be measured on any model.

## First model results

Four open models on Prime Inference, 8 December 2026. One run per model and condition, `null` harness, default
sampling, all 450 `benchmark450` cases, no failed rollouts. All eight runs together cost $0.81.

Reward, with neutral names and with the generator's original names restored (`leak-names True`):

| Policy | Neutral names | Original names | Gain from the leak |
|---|---|---|---|
| Rules detector (reference) | 0.892 | | |
| `google/gemma-4-26b-a4b-it` | 0.950 | 0.991 | +0.041 |
| `qwen/qwen3.5-9b` | 0.924 | 0.933 | +0.009 |
| `qwen/qwen4-35b-a3b` | 0.911 | 0.972 | +0.061 |
| `openai/gpt-oss-20b` | 0.874 | 0.928 | +0.054 |

Neutral names, in detail:

| Policy | Decision | Typology | Brier | AUC | Precision | Recall | Escalated |
|---|---|---|---|---|---|---|---|
| Rules detector | 0.904 | 0.836 | 0.077 | 0.96 | 0.97 | 0.80 | 0% |
| `gemma-4-26b-a4b-it` | 0.949 | 0.947 | 0.044 | 0.99 | 0.89 | 1.00 | 0% |
| `qwen3.5-9b` | 0.956 | 0.833 | 0.047 | 0.99 | 0.91 | 1.00 | 0% |
| `qwen4-35b-a3b` | 0.897 | 0.929 | 0.078 | 0.97 | 0.92 | 0.94 | 10% |
| `gpt-oss-20b` | 0.881 | 0.829 | 0.096 | 0.93 | 0.81 | 0.97 | 4% |

Share of the 50 near-threshold legitimate accounts each policy alerts on (lower is better):

| Policy | Neutral names | Original names |
|---|---|---|
| Rules detector | 10% | |
| `gemma-4-26b-a4b-it` | 46% | 4% |
| `qwen3.5-9b` | 38% | 32% |
| `qwen4-35b-a3b` | 26% | 12% |
| `gpt-oss-20b` | 80% | 52% |

What the runs show:

- **The leak inflates scores.** Three of the four models gain 0.04 to 0.06 of reward when the original names come
  back. With the leak, all four beat the rules. Without it, two do.
- **Where the leak helps is specific.** It is the near-threshold legitimate accounts. A counterparty named
  `employer-12` tells the model the large inflow is salary. With neutral names every model alerts on these
  accounts far more often than the rules do.
- **The models catch what the rules miss.** With neutral names, three of the four alert on every weak-structuring
  case, and two alert on every small mule. The rules catch 62% of each.
- **So the trade is recall for false alerts.** Every model raises recall above the rules' 0.80 and lowers precision
  below the rules' 0.97. The family that separates a useful model from a noisy one is `near_threshold_legit`.
- **Escalation is used unevenly.** Two models never escalate. `qwen4-35b-a3b` escalates 62% of small mules, which
  costs it half the decision score on a family it mostly recognises.
- **Naming weak structuring depends on the model.** `qwen3.5-9b` named none of the 50 cases STRUCTURING (44
  LAYERING, 6 MULE): each case ends with one transfer sending 85 to 98% of the deposits out, which also fits the
  prompt's description of layering. The three larger models named 88 to 100% of them correctly, so the label is
  recoverable from the prompt, and the small model's miss is mostly its own.

Summaries of all eight runs are in `results/2026-12-08_benchmark450.json`.

These are single runs at default sampling. Differences of a point or two between models are not established.
An earlier `gpt-oss-20b` attempt was discarded: over half its calls were refused for too many concurrent
requests. The runs above used `-c 8 --env.retries.max-retries 4`.

## A first fine-tuning run

Qwen3.5 9B, every parameter trained on the `train` split with Prime Intellect's Hosted Training, 9 December 2026.
The training data is the 3,900 train cases with neutral names, each paired with the gold reply
(`tools/build_sft.py`). 60 steps, roughly half a pass over the data, on two H100s
(`training/sft_qwen35_9b_full.toml`). The checkpoint was then served on a dedicated endpoint and scored on
all 450 `benchmark450` cases with the same command as the runs above.

| | Untrained `qwen3.5-9b` | Fine-tuned | Rules detector |
|---|---|---|---|
| Reward, neutral names | 0.924 | 0.991 | 0.892 |
| Reward, original names | 0.933 | 0.991 | |
| Precision | 0.91 | 0.98 | 0.97 |
| Recall | 1.00 | 1.00 | 0.80 |
| Near-threshold legitimate accounts alerted on | 38% | 8% | 10% |
| Weak-structuring cases named STRUCTURING | 0 of 50 | 50 of 50 | 0 of 50 |
| Escalated | 0% | 0% | 0% |

What it shows:

- **The false-alert gap closes.** The fine-tuned model alerts on 4 of the 50 near-threshold legitimate accounts,
  fewer than the rules, and still misses no laundering case. Those 4 are its only errors on the 450.
- **It no longer leans on the names.** With the original names restored the score is the same in every family.

What it does not show:

- **Generalisation.** Train and benchmark cases come from one generator with different seeds. Loss on the `eval`
  split, which is never trained on, fell from 0.246 to 0.002, so the model learned the generator's patterns.
  Whether that carries to cases made another way is untested.
- **Judgement about doubt.** The gold reply never escalates and always states probability 0 or 1, so this run
  cannot teach when to escalate, and the model never does. That needs a reward, not a gold answer.
- **A like-for-like serving setup.** The untrained score is from Prime Inference and the fine-tuned score from a
  dedicated endpoint. Training had thinking mode off; whether each endpoint had it on was not checked.
- **Repeatability.** One training run, one scoring run per condition.

Notes for anyone repeating it on Hosted Training (December 2026):

- The hosted trainer could not import this environment from the Hub for online evaluation, so the benchmark was
  scored after training against a deployment of the checkpoint.
- A LoRA run (`training/sft_qwen35_9b.toml`) trained cleanly and reached a held-out loss of zero, but its
  checkpoint failed to load for deployment twice, so it has no benchmark score.
- A full fine-tune of this model ran out of memory on one 80 GB H100 and needed two.

Summaries of both scoring runs are in `results/2026-12-09_finetune_benchmark450.json`.

## Running it

It is on Prime Intellect's Environments Hub as `chumachukwujr/aml-alert-triage`:

```bash
prime env install chumachukwujr/aml-alert-triage
```

Or install it from source into a verifiers checkout, as the verifiers docs describe:

```bash
git clone https://github.com/PrimeIntellect-ai/verifiers.git && cd verifiers && uv sync
```

```bash
uv pip install -e /path/to/aml-alert-triage-env
```

Check the environment without a model. The gold answer must score full marks and an empty answer zero:

```bash
uv run vf-validate aml-alert-triage -n 900 --runtime.type subprocess
```

Run a model on it. Always pass `--env.agent.harness.id null`:

```bash
uv run vf-run aml-alert-triage -n 900 -r 1 -c 8 -m <model> --env.agent.harness.id null --env.agent.runtime.type subprocess
```

The task is one question and one reply, so the model needs no tools. Without that flag verifiers falls back to its
`bash` harness, which gives the model a shell. Under the `subprocess` runtime that shell is your own machine.

Then summarize the run:

```bash
python3 tools/score_run.py outputs/aml-alert-triage--<model>--<harness>--<id>
```

Taskset options are `--taskset.*` on `vf-validate` and `--env.taskset.*` on `vf-run`:
`split train|eval|benchmark450`, `families small_mule`, `leak-names True`, `task.escalation-credit 0.3`.

The task needs no container, so the `subprocess` runtime is enough. The default `prime` runtime needs `prime login`.

`<model>` is a model id from `prime inference models`, for example `qwen/qwen3.5-9b`.

`tools/stub_model.py` is a stand-in model for testing the rollout path with no key: a tiny local server that answers
with a fixed heuristic. It is a plumbing test and is not a baseline.

The scoring, prompts, data and baselines need no dependencies:

```bash
python3 -m unittest discover -s tests
```

## Status and limits

- **Verified under verifiers v1** (checkout `c3d7642`, December 2026): `vf-validate` passes on all 5,250 cases
  across the three splits, and `vf-run` completes full rollouts with rewards and metrics recorded on each trace.
  `tools/score_run.py` reproduces the run's mean reward from the saved traces.
- **Four open models have been run on it**, once per condition, with no repeats. See "First model results".
- **One model has been fine-tuned on it**, once. See "A first fine-tuning run".
- **Synthetic and single-account.** Real layering crosses banks; one account is one bank's slice of it.
- **Three typologies.** Real monitoring covers many more.
- **The borderline families are hand-designed.** They show where rules fail. They do not show how often such cases
  occur in a real bank.
- **Single turn.** A tool-using version, where the agent has to query the account's history through permissioned
  tools and each call is logged, is a next step. So is training against the reward, so that escalation is learned.

## Layout

```
aml_alert_triage/
  taskset.py     the verifiers taskset, task and config
  scoring.py     parsing, per-case rewards, whole-run statistics
  prompts.py     the prompt and the case rendering
  data/          train.jsonl, eval.jsonl, benchmark450.jsonl, PROVENANCE.json
tools/
  build_data.py  how the data was exported (needs the private generator)
  build_sft.py   the train split as a supervised fine-tuning dataset
  baselines.py   no-model baselines and the name-leak measurement
  score_run.py   summary statistics for a vf-run output folder
  stub_model.py  a stand-in model for testing the rollout path
training/
  sft_qwen35_9b_full.toml  the full fine-tune reported above
  sft_qwen35_9b.toml       the LoRA run that could not be deployed
results/
  2026-12-08_benchmark450.json           summaries of the eight model runs reported above
  2026-12-09_finetune_benchmark450.json  summaries of the two fine-tuned scoring runs
tests/
  test_scoring.py
```

MIT licence. Synthetic data only.
