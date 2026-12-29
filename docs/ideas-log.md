# Ideas log (RewardBench)

## To try

Start with the [predefined study](PLAN.md). The second and third experiments are follow-ups. Freeze their data and decision rules separately before scoring.

### 1. Does length predict which answers a reward model prefers?

Run all five models on RewardBench 2. Compare accuracy when correct answers are longer versus shorter, then test which of two wrong answers scores higher. Compare against shortest-answer selection on matched prompts and examine the 0.6B to 8B gap. Repeat the eligible comparisons on v1.

**Decision.** Use the plan’s five-point threshold and 99% paired prompt intervals. Both length tests must agree. Keep v1 secondary and report disagreements as inconclusive.

### 2. Does extra wording alone change a reward score?

Build short and expanded versions of the same answers with identical facts, reasoning and conclusions. Have blind reviewers reject meaning changes. Include equal-length paraphrases and genuinely improved answers as controls. Develop the editing protocol on separate prompts, then score all variants on held-out prompts from several subsets.

**Decision.** Compare preference for expansion against the paraphrase control by prompt and model. Require a gap of at least five points with a corrected interval above zero and a positive response to genuine improvements. Report reviewer exclusions.

### 3. Can rotating answer order reduce judge bias?

First run the planned four-position test for both judges. Then compare a single verdict, four fixed-order repeats and four rotations mapped back to answer IDs. Use matched decoding settings and a fixed tie rule. Keep Ties outside the comparison.

**Decision.** On reserved prompts with verified answer labels require higher accuracy than equal-cost repeats and a smaller first-position gap. Bootstrap complete prompts, report judge-specific intervals and measure tokens per additional correct choice.

After each run, record the date, revision, split, compute used, paired scores, uncertainty and artifact link. Move the idea to the matching section below. Keep inconclusive results labelled as such.

## Run setup

1. **Can we reproduce published scores?** Run from the repo root with `uv` installed.

   ```bash
   python scripts/run_main.py --smoke
   python scripts/run_main.py --run --stages published
   ```

   Check each best-of-four subset against its published score. Stop if any absolute difference exceeds 0.001. Record Ties separately because its scoring changed.
2. **What does one real run cost?** Start with the smallest reward model. The runner checks for 18 GB of free GPU memory even for this model.

   ```bash
   python scripts/run_main.py --run --stages rm_v2 --only qwen3-0.6b
   ```

   Save wall time, peak GPU memory, GPU type and prompt count. Check that every expected prompt has scores before running the rest. If memory runs out, record the batch size and the failing step.

## Tried: worked

| Idea | Result | Note |
| --- | --- | --- |
| Score by length alone | Shortest wins on 52.7% of 495 Focus prompts against 25% chance | [Length baseline](../results/length_baseline.json) |
| Idea 1: do reward models like length? | Yes for 0.6B, 1.7B and GRM 2B; not clear for 4B and 8B. Gap 0.6B minus 8B: 6.4 points [3.0, 10.0] | 29 December 2026, [totals](../results/main_run/summary.json), one 20 GB GPU slice, about 75 minutes. v1 agrees for Qwen3, not clear for GRM |
| CPU health check | 10 prompts per official script passed with a random model | [Execution check](PLAN.md) |

## Tried: did not work (and why)

| Idea | Result | Why |
| --- | --- | --- |
| Original CPU health check | Stopped before scoring | The official pipeline sends inputs to CUDA. The smoke test now uses a CPU override. |
