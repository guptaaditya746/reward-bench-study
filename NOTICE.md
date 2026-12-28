# Notice and attribution

This repository contains **no** third-party code, prompts, answers or per-prompt scores. It saves averages only. Checked on 28 December 2026.

| Used at run time | Licence | Where stated |
|---|---|---|
| [RewardBench code](https://github.com/allenai/reward-bench), commit `891b11d` | Apache-2.0 | `LICENSE` in that repository |
| [RewardBench 2 data](https://huggingface.co/datasets/allenai/reward-bench-2) | ODC-BY; some answers were written by third-party models with their own terms | dataset card |
| [RewardBench v1 data](https://huggingface.co/datasets/allenai/reward-bench) | ODC-BY; you must also follow the licences of the parts | dataset card |
| [Published RewardBench 2 results](https://huggingface.co/datasets/allenai/reward-bench-2-results) | **no licence stated**, so we do not copy them | dataset page |

**Parts of RewardBench v1**, as listed on its card: AlpacaEval CC BY-NC 4.0, MT Bench Apache-2.0, LLMBar MIT, Do Not Answer CC BY-NC-SA 4.0,
XSTest CC BY 4.0, HumanEvalPack MIT, PRM Math MIT. The two "NC" parts do not allow commercial use.

`src/reward_bench_study/metrics.py` computes the same scores as the official package. It was written again from the papers and the code. The subset names and prompt counts are facts from the official package.

Papers: Lambert et al., [RewardBench](https://arxiv.org/abs/2403.13787). Malik et al., [RewardBench 2](https://arxiv.org/abs/2506.01937).

Licences of the models: see [docs/PLAN.md](docs/PLAN.md).

This repository does not have its own licence file yet; add one before others reuse the code.
