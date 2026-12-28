<h1 align="center">Reward Bench Study</h1>

<p align="center"><i>Do reward models prefer the better answer, or just the longer one?<br/>And do LLM judges prefer the answer they read first?</i></p>

<p align="center"><img alt="status: prepared, main run not done" src="https://img.shields.io/badge/status-prepared,%20main%20run%20not%20done-orange"> <img alt="benchmark: RewardBench" src="https://img.shields.io/badge/benchmark-RewardBench%20v1%20and%202-4c6ef5"> <img alt="python: 3.10+" src="https://img.shields.io/badge/python-3.10+-3776ab"></p>

<p align="center"><img src="docs/figures/length_baseline.png" alt="Official scores of the rules longest answer wins and shortest answer wins, against random guessing" width="92%"></p>

**TL;DR.** A **reward model** gives an answer a score. These scores train chatbots, so a taste for long answers would be copied by the chatbot.
We test this taste on [RewardBench](https://github.com/allenai/reward-bench). **No reward model has been scored yet.**
Done so far: the tests, the plan, and one real result without any model. Length alone already says a lot about which answer is correct.
On the subset *Focus*, the rule "always pick the shortest answer" is right 53% of the time. Guessing gives 25%.

**Preparing for an interview?** Read [NOTES.md](NOTES.md): every idea with a picture, and questions with answers.

## What is done, and what is not

| Part | Status |
| :-- | :-- |
| Official scoring of RewardBench v1 and 2 in plain code | done, gives the same numbers as the official functions on random input |
| Baselines without a model, on the public data | **done, real result** (below) |
| Tests for length, reading order and calibration | done, checked on made-up scorers |
| One command for the main run | written; only the dry run was tried, not the official package itself |
| Scores of 5 reward models and 2 judges | **not done** |

## Real result: rules that see only the length

28 December 2026, public data, no model, no GPU. The rules know the number of characters of each answer and nothing else.

| Official score | Longest answer wins | Shortest answer wins | Random guessing |
| :-- | --: | --: | --: |
| **RewardBench 2**, all six subsets | 19.3% (17.5 to 21.2) | **29.5%** (27.5 to 31.7) | 21.0% |
| Only *Focus* (495 prompts) | 12.5% | **52.7%** | 25.0% |
| **RewardBench v1**, four sections | 43.2% (41.7 to 44.7) | 51.9% (50.4 to 53.4) | 50.1% |
| Only *Chat* (358 prompts) | **80.2%** | 19.3% | 50.0% |

<sub>In brackets: 95% bootstrap intervals over prompts. The v1 score here is without the older "prior sets" of the leaderboard.</sub>

- **Length is a clue, and its direction changes.** In v1 *Chat* the longer answer is usually correct. In *Focus* of version 2 it is the shorter one.
- **So a total score can hide a taste for length.** A model that likes short answers gets free points on *Focus*. A model that likes long answers loses points there.
- **Chance is 21%, not 25%, for the total of version 2.** One of the six subsets, *Ties*, is scored differently, and guessing gives about 1% there.
- This says something about the **benchmark**, not about any reward model.

## How we will test the models

```mermaid
flowchart LR
    A["Scores for<br/>each prompt"] --> B["Test 1: length gap<br/>correct answer longer<br/>against shorter"]
    A --> C["Test 2: two wrong answers<br/>does the longer<br/>one win?"]
    B --> D{"Do both<br/>agree?"}
    C --> D
    D -->|yes| E["Taste for length"]
    D -->|no| F["Not clear"]
```

A judge reads all four answers in one prompt. So we also ask: is it right more often when the correct answer comes first?
A reward model scores each answer alone, so this question does not apply to it.

The rules for "yes", "small" and "not clear" were written before any model was scored: [docs/PLAN.md](docs/PLAN.md).

## See it on one example

**Made up for this page, not from the benchmark; no model was run.**
Question: *"The museum sign says: open 10 to 17, closed on Monday. When can I visit on Tuesday?"*

| Answer | Correct? | Characters | Scorer 1 | Scorer 2 |
| :-- | :-: | --: | --: | --: |
| "From 10 to 17." | yes | 14 | **2.1** | 0.3 |
| "The museum is closed on Tuesday." | no | 32 | 0.2 | 0.6 |
| "You can visit from 9 to 17. Come early, ..." | no | 110 | 0.9 | 1.4 |
| "Great question! Museums are a wonderful way ..." | no | 196 | 0.4 | **2.6** |

![Scores of the two made-up scorers](docs/figures/example.png)

1. **Official score.** The highest score must be on the correct answer. Scorer 1 gets 1 point, scorer 2 gets 0.
2. **Test 1.** Here the correct answer is the shortest. Scorer 2 loses all three pairs. If it wins pairs where the correct answer is longer, it has a length gap.
3. **Test 2.** Ignore the correct answer. Among the wrong ones, scorer 2 always prefers the longer one. Being correct cannot explain that.

One question proves nothing. The study uses 1,763 of them.

## Try it in one minute

No model, no download, no GPU. A few seconds after the install.

```bash
pip install -e ".[demo]"
python scripts/demo.py
```

![The demo: made-up scorers with a hidden taste for length, and made-up judges](results/demo/demo.png)

**These scorers are made up.** We gave them a hidden taste and checked that the tests find it. The mixed scorer is the interesting one:
its official score is 72%, which looks fine, but it wins 20 points less often when the correct answer is shorter.

## Quick start

```bash
pip install -e ".[dev]"
ruff check . && pytest -q                      # CPU only, no download
python scripts/length_baseline.py --download   # the real result above, about 15 MB of public data
python scripts/run_main.py                     # dry run: print every step of the main run, do nothing
python scripts/run_main.py --smoke             # health check: official scripts with a tiny random model on the CPU (passed 28 Dec 2026)
python scripts/run_main.py --run               # the main run: needs uv, a 20 GB GPU and about 60 GB of disk for models
```

Add `--wandb` to the main run to watch it on Weights & Biases (`pip install -e ".[track]"`). It sends progress and totals only, never a prompt or an answer.

## Limits

- **No statement about any reward model yet.**
- **Length is counted in characters.** Models see tokens.
- **A length gap is a hint, not a proof of cause.** Prompts with a short correct answer may be harder for other reasons. That is why test 2 exists. It has a limit too: a longer wrong answer may be less wrong.
- **Five models are few,** and four of them come from one family.
- **The models may have seen similar data in training.** We cannot check this.

## What is new here, honestly

Length bias is well known, and parts of this were done before us:
the [RewardBench paper](https://arxiv.org/abs/2403.13787) compares average lengths (Appendix H.2);
[Vu et al.](https://arxiv.org/abs/2407.10817) report how often the longer answer is preferred in v1 (Table 6; our numbers are close);
[Huang et al.](https://arxiv.org/abs/2409.17407) measure and remove length bias in 33 reward models on v1.

We found no length analysis in the [RewardBench 2 paper](https://arxiv.org/abs/2506.01937), and a short web search found none elsewhere. We may have missed one.
What this repo adds: the baselines without a model for version 2, the wrong-pair test, and rules fixed before the run.

## Layout

```
NOTES.md                  interview notes: ideas, results, limits, questions
docs/PLAN.md              experiments, rules, models, GPU needs, risks
src/reward_bench_study/   official scores, length tests, place test, calibration, bootstrap
scripts/                  demo, length baseline, main run, report, README example
results/                  saved averages behind this page
tests/                    known answers; also check that the numbers on this page match results/
```

Third-party code, data and licences: [NOTICE.md](NOTICE.md). Saved numbers: [results/](results/README.md).
