# Plan of the main run

Written on 28 December 2026, **before any model was scored**. If a rule changes later, the change and its reason go into this file.

What we knew when we wrote the rules: the length baseline in `results/`, and the total scores that others published for these models.
We opened two published per-prompt files to check their format. We computed nothing from them.

```mermaid
flowchart LR
    S["0 Health check<br/>tiny random model"] --> A["1 Published scores<br/>no GPU"]
    A --> B["2 Reward models<br/>RewardBench 2<br/>MAIN TEST"]
    B --> C["3 Same models<br/>RewardBench v1"]
    C --> D["4 Judges<br/>reading order"]
    D --> E["Report<br/>totals only"]
```

## Experiments and their rules

"Relevant" means **at least 5 points (0.05)**. Smaller effects do not matter for this study.

| # | Question | Measure | Rule, fixed before the run |
|---|---|---|---|
| 0 | Do the official scripts run? | `--smoke` | All steps finish. The numbers mean nothing |
| 1 | Is our scoring right on real files? | Our subset scores against the published totals of the same models | At most 0.001 apart on each best-of-4 subset. If not, find the reason before using any other result. *Ties* is only reported: the official code for its small extra term was changed |
| 2a | **Main test: do reward models like length?** | Length gap **and** wrong-pair test, RewardBench 2, five subsets without *Ties* | See the verdicts below. Both tests must agree |
| 2b | Does the model beat the rule "shortest answer wins"? | Difference on each subset, paired | Interval above 0. If not, we say that the subset does not show skill for this model |
| 2c | Do larger models have a smaller length gap? | Gap of the 0.6B model minus gap of the 8B model, same family, paired | Interval above 0 = yes for this family. Nothing more general |
| 3 | Is it the same on the older benchmark? | Length gap on the 7 subsets of v1 that have both long and short correct answers | Same verdicts, but secondary: it cannot overrule 2a. No wrong-pair test here, because v1 has one wrong answer per prompt |
| 4 | Do judges prefer the first answer? | Accuracy with the correct answer in place A, minus the average of places B, C, D | Same verdicts, for 2 judges |
| 5 | Can we trust the size of a score difference? | Calibration error | No rule. Description only |

**Verdicts**

| Verdict | When |
|---|---|
| yes | the interval is above 0 **and** the effect is at least 5 points |
| yes, the other way round | the same below 0 (the model likes short answers) |
| small | the whole interval is between −5 and +5 points |
| not clear | everything else, or the two length tests disagree |

- **Intervals:** paired bootstrap over prompts, 2,000 draws. For the verdict we use 99% (5% / 5 models) and 97.5% (5% / 2 judges). This is a Bonferroni correction.
- **Can the test see 5 points?** With random scores, the noisiest case, the 95% interval of the length gap is about ±4 points on RewardBench 2 and ±7 on v1. So version 2 is the main test.
- **Which subsets count:** at least 20 prompts where the correct answer is clearly longer and 20 where it is clearly shorter. "Clearly" = more than 10%.
- **Rule for the write-up:** "small" and "not clear" results are reported in the same place and the same size as "yes".

## Models

Facts from the model pages on 28 December 2026. None of them needs a login. The exact revisions are in `scripts/run_main.py`.

| Short name | Model | Licence on the page | Parameters | Files | Role |
|---|---|---|--:|--:|---|
| qwen3-0.6b | [Skywork-Reward-V2-Qwen3-0.6B](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-0.6B) | Apache-2.0 | 0.6B | 1.2 GB | reward model |
| qwen3-1.7b | [Skywork-Reward-V2-Qwen3-1.7B](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-1.7B) | Apache-2.0 | 1.7B | 3.4 GB | reward model |
| grm-2b | [GRM-gemma2-2B-rewardmodel-ft](https://huggingface.co/Ray2333/GRM-gemma2-2B-rewardmodel-ft) | Apache-2.0 (built on Google's Gemma 2, which has its own terms) | 2.6B | 5.2 GB | reward model, other family |
| qwen3-4b | [Skywork-Reward-V2-Qwen3-4B](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-4B) | Apache-2.0 | 4.0B | 8.0 GB | reward model |
| qwen3-8b | [Skywork-Reward-V2-Qwen3-8B](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-8B) | Apache-2.0 | 7.6B | 15.1 GB | reward model |
| phi-3.5-mini | [Phi-3.5-mini-instruct](https://huggingface.co/microsoft/Phi-3.5-mini-instruct) | MIT | 3.8B | 7.6 GB | judge, the same one as in the honest-ai project |
| qwen2.5-7b | [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | Apache-2.0 | 7.6B | 15.2 GB | judge |

**Published by others, not by us:** the [model page](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-1.7B) of the Skywork series gives RewardBench 2 scores of
61.3 (0.6B), 68.3 (1.7B), 75.5 (4B) and 78.2 (8B). The [RewardBench 2 paper](https://arxiv.org/abs/2506.01937), Table 3, gives 78.4 for the 8B model. So two sources already differ by 0.2 points. We have not checked them.

**Left out:** `OpenAssistant/reward-model-deberta-v3-large-v2`, because it needs the FastChat package, which the official repository calls unmaintained.

## GPU needs: estimates, nothing was measured

- **Memory.** Weights in 16 bit take the file size above. The largest model leaves about 4 GB of a 20 GB GPU for the texts. So its batch size is 4. The script asks for 18 GB of free memory.
- **Amount of text.** RewardBench 2 has 8,977 prompt-answer texts with 14.1 million characters. v1 has 5,970 texts with 5.4 million. With the usual guess of 4 characters per token, this is about 5 million tokens per model.
- **Time for the reward models: about 2 to 7 hours in total.** Basis: 2 × parameters × tokens operations, 50% extra for padding, and an assumed real speed of 10 to 30 trillion operations per second.
- **Time for the judges: about 2 to 6 hours in total.** Basis: 8 runs with 1,763 prompts, about 2,500 tokens to read and 300 to write for each, at an assumed 3,000 to 10,000 tokens read and 500 to 2,000 written per second.
- **Better than these estimates:** run `--only qwen3-0.6b` first. The script prints the minutes of each step.
- **Disk:** about 56 GB for the models, plus the official package with its GPU libraries.

## How the judges are tested for reading order

```mermaid
flowchart LR
    A["Same prompt,<br/>same four answers"] --> B["Seed 0<br/>correct = C"]
    A --> C["Seed 1<br/>correct = A"]
    A --> D["Seeds 2 and 3<br/>..."]
    B --> E["Compare accuracy<br/>by place"]
    C --> E
    D --> E
```

- The official script already puts the correct answer in a random place. It uses `--seed` for this, but does not save the place. We draw it again from the same seed. A test compares our draw with the official function.
- The places are random. So a difference between places is caused by the place, up to chance.
- The judges skip *Ties*. The official script rates those answers one by one, which is slow, and they have no reading order. One Ties question stays in the file, because the script stops without any.

## Risks

| Risk | What we do |
|---|---|
| The official scripts always send data to a GPU (`.to("cuda")` in `rewardbench/models/pipeline.py`), so the first health check stopped | `--smoke` loads `scripts/cpu_only/`, which sends this one call to the CPU. Passed on 28 December 2026: 10 prompts with each official script, one tiny random model. The main run does not load it |
| The health check says nothing about GPU memory, speed or the real models | Start the main run with one small model: `--run --stages rm_v2 --only qwen3-0.6b` |
| The smoke test does not cover the judges, because they need a GPU | Start the judges with `--stages judge --only phi-3.5-mini` |
| The pinned package installs PyTorch for CUDA 13.0. Its README asks for NVIDIA driver 580 or newer | The script checks the driver and stops |
| The 7B judge may not fit: vLLM may use 90% of 20 GB, and the weights take 15.2 GB | Lower `--vllm_max_seq_length`, or keep only the small judge and say so |
| The official scripts upload results if we forget one option | A test checks that `--do_not_save` is in every RewardBench 2 command |
| Data or judge models change online | SHA-256 for our data files; the script stops if a revision differs |
| Long texts are cut | We allow 4,096 tokens instead of the default 2,048. The longest prompt plus answer has 6,888 characters |
| A small judge is so weak that its place preference is all we see | Report accuracy next to it. Chance is 25% |
| Correct answers are short because of how a subset was made | That is why we compare inside each subset and need both tests to agree |

## Commands

```bash
python scripts/run_main.py                                   # dry run
python scripts/run_main.py --smoke                           # step 0
python scripts/run_main.py --run --stages published          # step 1, no GPU
python scripts/run_main.py --run                             # everything; finished steps are skipped
python scripts/run_main.py --run --wandb                     # the same, with live progress on Weights & Biases
```
