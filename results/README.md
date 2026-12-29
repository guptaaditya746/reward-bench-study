# Results

Every result in `README.md` and `NOTES.md` comes from a file here.

| File | What it holds | Real or made up | Rebuild with |
|---|---|---|---|
| `length_baseline.json` | Official scores of "longest wins", "shortest wins" and random guessing; how often the correct answer is longer | **real result, no model**, averages only | `python scripts/length_baseline.py --download` (10 s) |
| `example.json` | The museum example of the README | made up by hand | `python scripts/example.py` |
| `demo/` | Output of the demo | made-up data and scorers | `python scripts/demo.py --out results/demo` |
| `main_run/` | Totals of five reward models on both benchmarks, and of the published scores. The judges are missing (2 of 8 passes done) | **real result, 29 December 2026**, totals only | `python scripts/run_main.py --run` |

**Data versions.** `length_baseline.json` names the exact revision of each dataset. The script checks the SHA-256 of each file.

**Random guessing** is the average of 200 random scorers, because chance is not simply 1/4 in the *Ties* subset.
A single subset can differ from the exact chance by a few tenths of a point.

**A rule can score below zero on *Ties*.** The official formula has a small extra term of up to ±1 point.

**Never saved here:** prompts, answers, or scores of single prompts.
