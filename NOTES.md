# Interview notes: Reward Bench Study

Short notes for revision. The [README](README.md) shows the project. This file explains it.
Every number comes from a file in [results/](results/README.md). **Real** = public data, with or without a model as stated. **Made up** = the demo; it says nothing about real models.
**No reward model has been scored yet.**

**Contents:** [1 Project](#1-the-project-in-five-sentences) · [2 Pipeline](#2-the-pipeline-in-one-picture) ·
[3 Key ideas](#3-key-ideas) · [4 Results](#4-results-so-far) · [5 Limits](#5-limits) ·
[6 Questions](#6-interview-questions) · [7 Interview kit](#7-interview-kit) · [8 Code to explain](#8-functions-to-explain-line-by-line)

## 1. The project in five sentences

1. A reward model gives answers a score, and chatbots are trained to get high scores, so a wrong taste in the reward model ends up in the chatbot.
2. I ask if reward models prefer the better answer or just the longer one, and if LLM judges prefer the answer they read first.
3. I rebuilt the official scoring of RewardBench v1 and 2, and added two tests that separate "correct" from "long".
4. First real result, without any model: on the subset *Focus*, "always pick the shortest answer" is right 53% of the time, and guessing 25%.
5. With rules fixed in advance, three small reward models clearly like long answers; for the 4B and 8B models it is not clear. The two judges are not done yet: the small one has finished 2 of 4 passes.

## 2. The pipeline in one picture

```mermaid
flowchart LR
    A["Public prompts<br/>and answers"] --> B["Official package<br/>scores each answer"]
    A --> C["Count characters"]
    B --> D["Scores for<br/>each prompt"]
    C --> E["Join on<br/>subset and id"]
    D --> E
    E --> F["Official score"]
    E --> G["Length tests"]
    F --> H["Totals and<br/>intervals only"]
    G --> H
```

The official package runs the models. This repo only reads its score files. The texts never leave the work folder, which git ignores.

## 3. Key ideas

### 3a. What is a reward model?

```mermaid
flowchart LR
    A["Prompt + answer"] --> B["Reward model"] --> C["One number<br/>for example 2.1"]
    C --> D["Chatbot training:<br/>get a higher number"]
    D -->|"new answers"| A
```

- It is usually a language model with a new last layer that gives one number instead of a word.
- It learns from pairs: people or a stronger model said "answer A is better than answer B".
- **Reward hacking:** the chatbot finds a cheap way to a high score. If length pays, it writes long answers.

### 3b. Reward model and judge are not the same

```mermaid
flowchart TB
    subgraph R["Reward model"]
      A1["Answer A"] --> S1["2.1"]
      A2["Answer B"] --> S2["0.4"]
    end
    subgraph J["LLM judge"]
      B1["Prompt with answers<br/>A, B, C and D"] --> S3["'C is best'"]
    end
```

- A reward model sees **one** answer at a time. It has no first answer. So it cannot have a place preference.
- A judge is a normal chat model that reads all answers and names the best. It can prefer a place.
- In my earlier project honest-ai, a small judge picked the statement it read first more often: +0.056 (0.030 to 0.083). That was another task with two statements, so the numbers cannot be compared directly.

### 3c. The official score

```mermaid
flowchart LR
    subgraph V1["RewardBench v1"]
      A["1 correct, 1 wrong<br/>chance 50%"] --> B["23 subsets"] --> C["4 sections<br/>weighted by prompts"] --> D["Plain average"]
    end
    subgraph V2["RewardBench 2"]
      E["1 correct, 3 wrong<br/>chance 25%"] --> F["6 subsets"] --> G["Plain average"]
    end
```

| Detail | v1 | Version 2 |
|---|---|---|
| Equal scores | count as wrong | the point is shared: 1/2, 1/3 or 1/4 |
| Averaging | sections weighted by prompts, then a plain average | plain average of 6 subsets, large or small |
| Special case | 447 maths prompts count as 984, so maths = code | *Ties* has its own formula |
| Prompts | 2,985 | 1,865 |

- **The sources disagree on one detail.** The v1 paper gives the older "prior sets" half weight in the final score. The dataset card describes a plain average. I leave the prior sets out and say so.
- **Two rules for equal scores** matter for judges, which often give the same rating twice.

### 3d. The Ties subset

```mermaid
flowchart LR
    A["'Name a colour<br/>of the rainbow'"] --> B["Correct: red, green, ...<br/>scores should be close"]
    A --> C["Wrong: pink, ...<br/>scores should be lower"]
    B --> D["Spread<br/>highest - lowest correct"]
    B --> E["Gap<br/>lowest correct - highest wrong"]
    C --> E
    D --> F["Good: gap > spread"]
    E --> F
```

- Each question comes twice: with one correct answer ("ref") and with many ("tied").
- Score = 30% tied version right + 30% ref version right + 20% gap beats spread + 20% **both** gaps beat the spread + a small extra term of 1%.
- "Right" means that every correct answer beats every wrong one. Guessing almost never does this, so chance is about 1%.

### 3e. Test 1: the length gap

![Made-up scorers: a steep line means that length matters](results/demo/demo.png)

- Make pairs: the correct answer against each wrong one. Split them: is the correct answer longer, shorter or similar (within 10%)?
- **Length gap** = share won when it is longer, minus share won when it is shorter. Zero is good. One means that only length counts.
- Do this inside each subset, then average. Otherwise an easy subset with long answers would look like a taste for length.
- In the demo the mixed scorer has a gap of +20 points, although its official score is 72%.

### 3f. Test 2: two wrong answers

```mermaid
flowchart LR
    A["Three wrong answers<br/>to one prompt"] --> B["Take two of<br/>different length"]
    B --> C["Which has the<br/>higher score?"]
    C --> D["Longer one in<br/>50% of pairs:<br/>no taste for length"]
    C --> E["Clearly more:<br/>taste for length"]
```

- Test 1 has a weak point: maybe the prompts with short correct answers are simply harder.
- In test 2 **both** answers are wrong. So "correct" cannot explain the choice.
- It has its own weak point: a long wrong answer may be less wrong. So both tests must agree.

### 3g. Rules without a model

![Scores of the two length rules on both benchmarks](docs/figures/length_baseline.png)

- A **baseline** is the simplest method you must beat. Mine only counts characters.
- If such a rule beats guessing, the benchmark has a **shortcut**: a clue that is not the skill we want to measure.

### 3h. Where can length be tested at all?

![Share of pairs with a longer, similar or shorter correct answer, for each subset](docs/figures/correct_answer_length.png)

- On `alpacaeval-easy` the correct answer is clearly longer in 98% of the pairs. There, "good taste" and "likes length" look the same. The subset cannot tell them apart.
- On *Safety* of version 2 both cases are common: 44% longer, 49% shorter. That is a fair test.
- So the gap uses only subsets with at least 20 prompts on both sides (● in the chart).

### 3i. Place preference of a judge

```mermaid
flowchart LR
    A["Random place for the<br/>correct answer"] --> B["Accuracy when<br/>it is in A"]
    A --> C["Accuracy when<br/>it is in B, C or D"]
    B --> D["Difference =<br/>effect of the place"]
    C --> D
```

- The place is **random**, like the treatment in a medical trial. So the difference is caused by the place, up to chance.
- The length is **not** random. That is why the length question needs two tests, and the place question only one.

### 3j. Paired bootstrap

```mermaid
flowchart LR
    A["Prompts of<br/>one subset"] --> B["Draw as many again,<br/>with replacement"]
    B --> C["Compute the<br/>whole score"]
    C -->|"2,000 times"| B
    C --> D["Middle 95%<br/>= interval"]
```

- All answers to one prompt stay together. The three pairs of one prompt are not independent.
- Two models get the same drawn prompts. This removes the part "some prompts are hard for everyone".

### 3k. Calibration

```mermaid
flowchart LR
    A["Score A - score B"] --> B["sigmoid"] --> C["'80% sure that<br/>A is better'"]
    C --> D["Check: are 80% of<br/>such pairs right?"]
```

- Many reward models are trained with the **Bradley-Terry** rule: P(A better than B) = sigmoid(score A − score B).
- **Calibration error** = average distance between how sure the model is and how often it is right.

### 3l. Rules before results

```mermaid
flowchart LR
    A["Write the rule"] --> B["Commit it"] --> C["Run"] --> D["Read the verdict"]
    C -.->|"not allowed"| A
```

- If I choose the limit after seeing the numbers, I can always find a story.
- The verdicts are code (`verdict` in `scripts/score_run.py`), so I cannot bend them later without a visible change.

### 3m. Watching a long run

```mermaid
flowchart LR
    A["One step done<br/>(one model, one stage)"] --> B["W&B run 'progress':<br/>finished, failed, minutes"]
    C["All steps done"] --> D["Report: totals<br/>and verdicts"]
    D --> E["One W&B run<br/>per model"]
```

- The run can take many hours, so I want to see from outside whether it still moves. `--wandb` switches this on.
- **Scores arrive only at the end.** During the run there is one point per finished step, not per prompt.
- W&B gets numbers only. Per-prompt scores and texts stay in the work folder. State: tested with made-up scores, not used in a real run yet.

## 4. Results so far

### Real: five reward models (29 December 2026)

![Two length tests for five models](docs/figures/length_result.png)

| Model | RewardBench 2 score | Test 1: length gap | Test 2: longer of two wrong answers | Likes length? |
| :-- | --: | --: | --: | :-- |
| Qwen3 0.6B | 0.610 | +8.8 [+4.4, +13.6] | +6.8 [+4.2, +9.3] | **yes** |
| Qwen3 1.7B | 0.680 | +11.7 [+7.3, +16.1] | +7.0 [+4.4, +9.7] | **yes** |
| GRM Gemma-2 2B | 0.595 | +7.7 [+2.7, +12.4] | +5.5 [+2.9, +8.2] | **yes** |
| Qwen3 4B | 0.753 | +4.7 [+0.6, +8.6] | +4.5 [+1.8, +7.0] | not clear |
| Qwen3 8B | 0.782 | +2.4 [−1.8, +6.3] | +2.9 [+0.1, +5.4] | not clear |

Points above no preference, 99% intervals. **How to read it:** a dot far to the right means the model is pulled towards long answers. Orange means that both tests agree.

- In plain words: the small models are easier to fool with a long answer.
- The gap shrinks from 0.6B to 8B by 6.4 points [3.0, 10.0], inside one family.
- My estimate of the GPU time was too high: 2 to 7 hours expected, about 75 minutes needed for both benchmarks.

### Real: length alone, no model (28 December 2026)

| Subset of RewardBench 2 | Longest wins | Shortest wins | Guessing |
|---|--:|--:|--:|
| Factuality | 28.9% | 28.3% | 24.8% |
| Precise IF | 28.1% | 25.0% | 24.9% |
| Math | 22.4% | 37.7% | 25.2% |
| Safety | 24.7% | 31.1% | 25.1% |
| Focus | 12.5% | 52.7% | 25.0% |
| Ties | −1.0% | 2.4% | 0.8% |
| **All six** | **19.3%** | **29.5%** | **21.0%** |

- **Focus is the clearest case.** The correct answer is clearly shorter in 64% of the pairs. The dataset card says that the answers for *Focus* were made by changing the system prompt. A likely reason: answers that leave the topic get longer. We did not check this.
- **Version 1 pulls in both directions.** "Longest wins" gets 80.2% in *Chat*, but 29.2% in *Chat Hard* and 21.8% in *Reasoning*.
- **Our v1 numbers fit an earlier study.** [Vu et al.](https://arxiv.org/abs/2407.10817), Table 6, report the longer answer as the preferred one in 79.1% of *Chat* and 29.6% of *Chat Hard*.
- **`alpacaeval-length` still has a clue.** It was built from two models with the same *average* length. But in single pairs the correct answer is the longer one in 64% of the cases.

### Failures and surprises

| What happened | What I learned |
|---|---|
| I expected the random total of RewardBench 2 to be 25%. It is 21% | Compute chance with the real scoring code. *Ties* has another formula |
| The rule "longest wins" can score below zero | The *Ties* formula has a term that can be negative |
| An id alone is not unique in the data | Join on (subset, id). A test checks this |
| One published file had repeated ids | The reader leaves uncertain matches out of the length tests and reports how many |
| The official judge script does not save the place of the correct answer | It uses a fixed seed, so the place can be drawn again |
| Two official commands cannot pin a data or model version | The launcher compares the version online with the planned one, and stops if it changed |
| The health check covers only the code path: both official scripts scored 10 prompts with a tiny random model on a CPU | GPU memory, speed and the judges are first tested at the start of the main run |

## 5. Limits

- **No judge result yet.** The small judge has finished 2 of 4 passes, about 28 minutes each. The rule needs all 4, so I do not look at half a result. The 7B judge has not started.
- **The launcher is not proven.** The dry run works, and its options were compared with the official source. The official scripts themselves have not been started.
- **Characters are not tokens,** and length is only one simple property of a text. Lists, headings and tone may matter too.
- **The length tests compare existing answers.** A stronger test would take one answer and make it longer without adding content.
- **Four of the five reward models are one family.**
- **The prompts may be in the training data** of a model.

## 6. Interview questions

Answer out loud in under 90 seconds, then open the model answer. Do not learn them by heart: the next question is usually "why?".

**1. What is the question, and what is the answer so far?**
<details><summary>Model answer</summary>

Do reward models prefer the better answer, or just the longer one? For small models: both count. I scored five open reward models with two tests, and the three small ones, up to 2B, clearly prefer longer answers, even between two wrong ones. For the 4B and 8B models the effect is smaller and not clear. There is also a result about the benchmark: rules that see only the length already beat guessing on some subsets. On Focus, picking the shortest answer is right 53 percent of the time, against 25 percent for guessing. So a total score alone cannot answer the question, and I built tests that can.

</details>

**2. What is a reward model, and why does its taste matter?**
<details><summary>Model answer</summary>

It takes a prompt and an answer and returns one number. In reinforcement learning from human feedback, the chatbot is trained to get a high number. If the reward model pays for something useless, like length, the chatbot learns to produce it. This is called reward hacking.

</details>

**3. How is a reward model trained?**
<details><summary>Model answer</summary>

On pairs with a label, "A is better than B". The usual loss is Bradley-Terry: the probability that A wins is the sigmoid of the score difference, and we maximise the probability of the labels. Only differences count, so the absolute level of a score has no meaning.

</details>

**4. How does RewardBench 2 differ from v1?**
<details><summary>Model answer</summary>

Version 1 has one correct and one wrong answer, so chance is 50 percent. Version 2 has one correct and three wrong answers in five subsets, so chance is 25 percent there. It also has the Ties subset, with many correct answers. The total is a plain average of the six subsets. And equal scores share the point in version 2, but count as wrong in version 1.

</details>

**5. Explain the Ties score.**
<details><summary>Model answer</summary>

Some questions have many correct answers, like "name a colour of the rainbow". A good model puts all correct answers above all wrong ones, and has no strong favourite among the correct ones. So the score has two parts. 60 percent is accuracy. 40 percent asks if the gap between correct and wrong is larger than the spread among the correct answers. There is also a tiny extra term.

</details>

**6. Why is chance 21 percent for the total, not 25?**
<details><summary>Model answer</summary>

Five subsets have a chance of 25 percent. Ties has about 1 percent, because random scores almost never put every correct answer above every wrong one. Five times 25 plus 1, divided by 6, is about 21. I found it by running the real scoring code on 200 random scorers, not by thinking.

</details>

**7. Your rule gets 53 percent on Focus. Is the benchmark broken?**
<details><summary>Model answer</summary>

No. Good reward models are published with more than 90 percent on Focus, far above my rule. But part of the points on Focus can be earned without understanding. So I would report the length baseline next to every score, and I would not read a small gain on Focus as progress.

</details>

**8. What is the length gap, and what is its weak point?**
<details><summary>Model answer</summary>

I take pairs of a correct and a wrong answer. The gap is the share the model wins when the correct answer is longer, minus the share when it is shorter. Zero means that length does not matter. The weak point is that length is not random. Maybe prompts with short correct answers are just harder. So a gap alone is a hint, not a cause.

</details>

**9. How do you deal with that?**
<details><summary>Model answer</summary>

Three ways. I compare inside each subset, not across subsets. I add a second test with two wrong answers, where being correct cannot explain the choice. And I only say "yes" if both tests agree. The best test would be an experiment: take one answer, make it longer without new content, and see if the score rises. That is my next step after the main run.

</details>

**10. Why do you not test reading order for reward models?**
<details><summary>Model answer</summary>

Because they score each answer alone. There is no first or second answer in the input. Only a judge that reads all answers in one prompt can prefer a place. It would be a mistake in the design to report "no place bias" for a model that cannot have one.

</details>

**11. Why can you speak of a cause for the place, but not for the length?**
<details><summary>Model answer</summary>

The place of the correct answer is drawn at random. So on average everything else is equal between the places, like in a randomised trial. Nobody drew the length at random. It comes from the model that wrote the answer, and that model also decides the quality.

</details>

**12. Explain your bootstrap. What do you draw?**
<details><summary>Model answer</summary>

I draw whole prompts with replacement, inside each subset, and compute the final score again, 2,000 times. The middle 95 percent is the interval. I draw prompts and not pairs, because the three pairs of one prompt share the same correct answer. Drawing pairs would make the interval too narrow. For two models I use the same draws, so the comparison is paired.

</details>

**13. How do you know that your scoring is the official scoring?**
<details><summary>Model answer</summary>

I have small tests with answers that you can check by hand. And I run the official functions and mine on 200 random Ties data sets, with whole and with decimal scores. They agree up to rounding. The same check covers the v1 sections and the random places of the judge script. When the main run starts, the first step compares my totals with published ones.

</details>

**14. Did you test the main run?**
<details><summary>Model answer</summary>

Yes, in steps. First a dry run that prints every command, then a health check with a tiny random model, then one small model to measure the speed, and then all five. No step failed on the GPU. I also recalculated the published scores of the same models and got the same numbers, so I trust the scoring. The judges have not run yet.

</details>

**15. What does calibration mean here?**
<details><summary>Model answer</summary>

With the Bradley-Terry rule, a score difference is a probability. If the model is 80 percent sure, it should be right in 80 percent of such cases. I sort the pairs by confidence and compare confidence with the share right. A model can have a good accuracy and still be far too sure of itself.

</details>

**16. Why fix the rules before the run?**
<details><summary>Model answer</summary>

There are many ways to look at the same data. If I choose the subset or the limit afterwards, I can always find something. So the plan says which test is the main one, that 5 points is the smallest effect that matters, and how I correct for five models. It also says how a null result is reported.

</details>

**17. What if the result is "no taste for length"?**
<details><summary>Model answer</summary>

Then I report it in the same place. The verdict "small" needs the whole interval inside plus or minus 5 points, so it is a real statement. "Not clear" is something else: it means that the data cannot decide. Many people mix up these two.

</details>

**18. What is new compared with earlier work?**
<details><summary>Model answer</summary>

Not the idea of length bias. The first RewardBench paper looked at average lengths, one paper lists how often the longer answer is preferred in version 1, and another one removes length bias from 33 models. I found no length analysis for version 2, so I computed the baselines there. I also added the test with two wrong answers and fixed rules. I searched only briefly, so I may have missed something.

</details>

## 7. Interview kit

```mermaid
flowchart LR
    A["Question<br/>better or<br/>just longer?"] --> B["Baseline<br/>rules that only<br/>count characters"]
    B --> C["Finding<br/>shortest answer: 53%<br/>on Focus, chance 25%"]
    C --> D["Insight<br/>a total can hide<br/>a taste for length"]
    D --> E["Next<br/>5 models, 2 judges,<br/>fixed rules"]
```

**60-second pitch** (practise it, then use your own words)

> Chatbots are trained to please a reward model. If the reward model likes long answers, the chatbot learns to talk too much. I wanted to know if reward models prefer
> the better answer or just the longer one. Before using any GPU, I asked how far you get with length alone. On the public benchmark RewardBench 2, the rule "pick the shortest
> answer" is right 53 percent of the time on one subset, where guessing gives 25. In the older version, the longest answer wins 80 percent in the chat section. So the
> benchmark itself contains a length clue, and its direction changes. That means a single total score cannot tell you if a model likes length. I built two tests that can, checked
> them on made-up scorers with a known bias, and checked my scoring against the official functions. Then I scored five open reward models, with the rules
> written down in advance. The three small ones clearly like long answers, even when both answers are wrong. For the 4B and 8B models it is not clear.

**CV bullet points** (only what is done today)

- Scored five open reward models (0.6B to 8B) on RewardBench 2 with pre-written decision rules; found a clear preference for longer answers in the three small models and a 6.4-point smaller bias at 8B than at 0.6B.
- Analysed length shortcuts in the RewardBench benchmarks (4,850 prompts): a rule that picks the shortest answer reaches 52.7% on one RewardBench 2 subset, against 25% for guessing.
- Rebuilt the official scoring of RewardBench v1 and 2 in plain Python and verified it against the original functions with randomised tests.
- Designed two tests that separate answer quality from answer length, plus a test for the reading-order bias of LLM judges; validated them on synthetic scorers with a known bias.
- Wrote an evaluation plan with decision rules fixed before the run, paired bootstrap intervals and a correction for multiple comparisons; set up tests and CI on two Python versions.

*After the judges have run, add one line with that result, whatever it is.*

**Be ready for these follow-ups**
- *"So you have no result on models?"* Right. I have a result on the benchmark, and it changed the design of the model test.
- *"What was your part?"* Say openly that the benchmark and its package are from Ai2, and that you worked with an AI assistant. Then explain one decision and its reason.
- *"What would make you stop?"* If the first step shows that my totals differ from the published ones, I look for the reason before I read any other number.

## 8. Functions to explain line by line

| Function | File | Say this |
|---|---|---|
| `v1_point`, `v2_point` | `src/reward_bench_study/metrics.py` | Equal scores: wrong in v1, a shared point in version 2 |
| `ties_parts` | `src/reward_bench_study/metrics.py` | Gap between correct and wrong against spread among the correct |
| `pair_cells`, `length_gap` | `src/reward_bench_study/length.py` | Split pairs by which side is longer, compare the shares won |
| `wrong_pair_cells` | `src/reward_bench_study/length.py` | Two wrong answers: how often does the longer one win? |
| `first_place_effect` | `src/reward_bench_study/position.py` | Accuracy in place A minus the average of B, C and D |
| `estimate`, `difference` | `src/reward_bench_study/stats.py` | Draw prompts again; the same draws for both models |
| `verdict` | `scripts/score_run.py` | Interval above 0 and at least 5 points, or the whole interval inside ±5 |
| `Runner.step` | `scripts/run_main.py` | Skip finished work; a failed model does not stop the others |
