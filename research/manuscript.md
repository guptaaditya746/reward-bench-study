# Reading order in LLM judges — working manuscript

## Abstract

Multi-answer comparisons allow controlled rotations. The existing reward scores leave the judge order question open. We propose a paired study of balanced rotations against fixed-order repeated judgments. The primary question is whether the change improves answer accuracy on unseen groups.

## Methods

Compare equal call budgets. Separate the exploratory vote study from the predefined judge test. Exclude Ties from the position comparison. The proposed search varies number of matched calls over 4, 8, 12. We select the best mean development gain, resolving ties by the listed order. Each prompt family contributes equally to the exploratory estimate.

Map output positions to original answer IDs. Score each prompt once and measure accuracy with the gold answer first versus its mean in other positions.

## Planned results

| Comparison | Independent groups | Reference | Candidate | Signed gain | Interval |
| --- | --- | --- | --- | --- | --- |
| answer accuracy | pending | pending | pending | pending | pending |

Figure 1 will show the held-out paired gain with a zero reference line. Report the study-specific checks alongside the [replay report](REMOTE.md). Keep synthetic controls separate from measured evidence.

## Limitations

Counting the rotations as independent multiplies the apparent sample size. Keep each prompt and its rotations together. The development search adds selection uncertainty. The group bootstrap conditions on the already selected setting. Report how many groups were available and whether confirmation used genuinely fresh data.

## Reference

[RewardBench 2](https://arxiv.org/abs/2506.01937)
