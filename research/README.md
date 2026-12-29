# Reading order in LLM judges

**Can balanced rotations reduce first-position bias?**

Proposed follow-up. Execution is pending. [Existing project](../README.md) · [Ideas and prior decisions](../docs/ideas-log.md) · [Learning notes](../NOTES.md)

## Reading and reproduction

Multi-answer comparisons allow controlled rotations. The existing reward scores leave the judge order question open. [Read the reference](https://arxiv.org/abs/2506.01937)

Start with [the existing project entry point](../scripts/run_main.py). Match its split, preprocessing, scorer and compute budget before changing one factor. Record the upstream revision, dataset version, reported value, reproduced value and difference. If the population or metric differs, report the two estimates separately.

## Comparison

| Choice | Proposed design |
| --- | --- |
| Reference | fixed-order repeated judgments |
| Candidate | balanced rotations |
| Outcome | answer accuracy (higher is better) |
| Independent unit | prompt family |
| Development grid | number of matched calls · 4, 8, 12 |

Compare equal call budgets. Separate the exploratory vote study from the predefined judge test. Exclude Ties from the position comparison.

**Source fields.** subset, prompt ID, rotation, original answer ID, judge revision, seed and correctness. Keep raw data in its authorised environment. Export only paired aggregate scores. Check missingness, duplicate IDs, group sizes, outliers, failed runs and split overlap before fitting. Keep the same cases across settings.

## Interview questions

**How is the endpoint calculated?** Map output positions to original answer IDs. Score each prompt once and measure accuracy with the gold answer first versus its mean in other positions.

**What could produce a misleading win?** Counting the rotations as independent multiplies the apparent sample size. Keep each prompt and its rotations together.

**Why compare in pairs?** For matched scores A and B, Var(B − A) = Var(A) + Var(B) − 2 Cov(A,B). Shared difficulty can reduce the variance of the difference. Equal group weights answer a different question from pooling all cases.

## Next decision

Check the original study criteria first. Freeze the setting on development scores. Inspect the held-out effect, its interval and the failure cases before accepting a change. Treat this replay as exploratory wherever the project specifies a different scorer, weighting or multiple-testing rule.

[Remote workflow](REMOTE.md) · [Machine-readable grid](study.json) · [Paper draft](manuscript.md)
