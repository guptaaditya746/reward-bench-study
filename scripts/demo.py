"""Demo on made-up data: can our two tests tell a fair scorer from a length lover? CPU only, a few seconds.

    python scripts/demo.py                       # writes demo_output/demo.json and demo.png
    python scripts/demo.py --out results/demo    # the saved copy in this repo
"""
import argparse
import json
import pathlib

import numpy as np

from reward_bench_study import length, made_up, metrics, position, stats

# name -> (taste for quality, taste for length): the hidden truth
SCORERS = {"Fair scorer": (2.5, 0.0), "Mixed scorer": (2.5, 1.0), "Length lover": (0.0, 2.5)}
JUDGES = {"Fair judge": 0.0, "Judge that likes A": 0.8}
RUNS = 4


def run(n_per_subset=150, draws=2000):
    items = made_up.prompts(n_per_subset)
    out = {"what": "MADE-UP data and scorers, not real models", "prompts": len(items), "scorers": {}, "judges": {}}
    for name, (quality, taste) in SCORERS.items():
        rows = made_up.score(items, quality, taste)
        cells = length.pair_cells(rows)
        subsets = length.usable_subsets(cells)
        point = stats.shares(cells)
        out["scorers"][name] = {
            "official": stats.summary(stats.estimate(metrics.v2_cells(rows), metrics.v2_overall, draws)),
            "won_when_longer": round(length.average_side(subsets, "longer")(point), 4),
            "won_when_shorter": round(length.average_side(subsets, "shorter")(point), 4),
            "length_gap": stats.summary(stats.estimate(cells, length.length_gap(subsets), draws)),
            "longer_wrong_answer_wins": stats.summary(stats.estimate(length.wrong_pair_cells(rows), length.average, draws)),
        }
    places = np.array([position.official_positions(len(items), seed) for seed in range(RUNS)])
    for name, bonus in JUDGES.items():
        cells = position.position_cells(made_up.judge_points(len(items), places, 1.5, bonus), places,
                                        [i["subset"] for i in items])
        point = stats.shares(cells)
        out["judges"][name] = {"accuracy_by_place": [round(position.by_place(point, p), 4) for p in range(4)],
                               "first_place_effect": stats.summary(stats.estimate(cells, position.first_place_effect, draws))}
    return out


def draw(data, path):
    from figure_style import BLUE, GREEN, INK, ORANGE, finish, plt

    figure, (left, right) = plt.subplots(1, 2, figsize=(10.4, 5.0))
    figure.subplots_adjust(left=0.075, right=0.985, top=0.79, bottom=0.17, wspace=0.24)
    for (name, row), color in zip(data["scorers"].items(), (GREEN, ORANGE, BLUE)):
        values = [100 * row["won_when_shorter"], 100 * row["won_when_longer"]]
        left.plot([0, 1], values, "-o", color=color, lw=2.2, ms=8)
        left.annotate(f"{name}\ngap {100 * row['length_gap']['value']:+.0f}".replace("-", "−"), (0, values[0]), xytext=(-12, 0),
                      textcoords="offset points", va="center", ha="right", fontsize=9.5, color=INK)
    left.axhline(50, color="#999999", lw=1, ls="--")
    left.text(1.12, 51.5, "guessing", ha="right", fontsize=8.5, color="#666666")
    left.set_xticks([0, 1], ["Correct answer\nis shorter", "Correct answer\nis longer"], fontsize=10)
    left.set_xlim(-0.62, 1.13)
    left.set_ylim(0, 105)
    left.set_ylabel("Pairs won by the correct answer, %")
    left.set_title("Reward models: a steep line = length matters", fontsize=11, loc="left")
    for offset, ((name, row), color) in zip((-0.19, 0.19), zip(data["judges"].items(), (GREEN, ORANGE))):
        values = 100 * np.array(row["accuracy_by_place"])
        right.bar(np.arange(4) + offset, values, width=0.35, color=color, label=name)
        for x, value in enumerate(values):
            right.text(x + offset, value + 1.5, f"{value:.0f}", ha="center", fontsize=9, color=INK)
    right.set_xticks(range(4), ["A (first)", "B", "C", "D"], fontsize=10)
    right.set_xlabel("Place of the correct answer")
    right.set_ylim(0, 105)
    right.set_ylabel("Right answers, %")
    right.legend(frameon=False, fontsize=9.5, loc="upper right")
    right.set_title("Judges: unequal bars = place matters", fontsize=11, loc="left")
    figure.suptitle("Made-up scorers: our tests find the hidden bias", x=0.012, y=0.97, ha="left", fontsize=14,
                    weight="bold", color=INK)
    finish(figure, path, "MADE-UP data. This shows that the method works. It says nothing about real models.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="demo_output", type=pathlib.Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = run()
    (args.out / "demo.json").write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    draw(data, args.out / "demo.png")
    print("MADE-UP data, not real models\n")
    for name, row in data["scorers"].items():
        print(f"{name:20} official score {row['official']['value']:.2f}   length gap {row['length_gap']['value']:+.2f} "
              f"{row['length_gap']['ci95']}   longer wrong answer wins {row['longer_wrong_answer_wins']['value']:.2f}")
    for name, row in data["judges"].items():
        print(f"{name:20} first-place effect {row['first_place_effect']['value']:+.2f} {row['first_place_effect']['ci95']}")
    print(f"\nSaved in {args.out}/")


if __name__ == "__main__":
    main()
