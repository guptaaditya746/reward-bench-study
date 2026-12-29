# Ideas log (RewardBench)

Start with the published scores before booking a GPU. Follow the [run plan](PLAN.md) for the fixed tests and thresholds.

## To try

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
3. **Does length influence the choice?** Run `python scripts/run_main.py --run --stages rm_v2`. For each model, compare accuracy when the correct answer is longer versus shorter. Then check which of two wrong answers scores higher. Use the five subsets outside Ties. Require both tests to agree on direction and meet the plan's five-point and interval rules.
4. **Can the model beat a simple shortcut?** Compare each model with picking the shortest answer on the same prompts, especially Focus. Record the paired difference by subset. Compare the 0.6B and 8B length gaps within the same model family.
5. **Does the pattern repeat on v1?** Run `python scripts/run_main.py --run --stages rm_v1`. Record the length gap on the seven eligible subsets. Keep the RewardBench 2 verdict as the main result.
6. **Does reading order change the judge's decision?** Start with `python scripts/run_main.py --run --stages judge --only phi-3.5-mini`. Compare accuracy in position A with the mean across B, C and D on matched prompts. Report overall accuracy alongside the gap. Try the second judge once the first run fits.

Move each finished idea below with the date, model revision, result path, effect, interval and GPU time. Use the [planned verdicts](PLAN.md) for uncertain outcomes.

## Tried: worked

| Idea | Result | Note |
| --- | --- | --- |
| Score by length alone | Shortest wins on 52.7% of 495 Focus prompts. Chance is 25%. | [Length baseline](../results/length_baseline.json). This measures the dataset. |
| Run both official scripts on CPU with a tiny random model | 10 prompts per script passed on 28 December 2026 | Checks execution only. Real model scores are pending. |

## Tried: did not work (and why)

| Idea | Result | Why |
| --- | --- | --- |
| Run the original health check on CPU | Stopped before scoring | The official pipeline sends inputs to CUDA. The smoke test now uses the CPU override described in the [plan](PLAN.md). |
