"""How far do you get on RewardBench by looking only at the length of the answers? No model, no GPU.

    python scripts/length_baseline.py --download      # get the two public files (about 15 MB) into work/data, then score
    python scripts/length_baseline.py                 # score files that are already there
    python scripts/length_baseline.py --chart-only    # draw the charts again from results/length_baseline.json

Only averages are written to results/. The texts stay in work/, which git ignores.
"""
import argparse
import hashlib
import json
import pathlib
import urllib.request

import numpy as np

from reward_bench_study import length, metrics, scores, stats

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "work" / "data"
RESULT = ROOT / "results" / "length_baseline.json"

# One exact version of each dataset. SHA-256 is checked after the download.
FILES = {
    1: {"repo": "allenai/reward-bench", "revision": "168d848cdbbea9764fae4a544dc9ca1e6cca4931",
        "path": "data/filtered-00000-of-00001.parquet", "sha256": "65473c20ed0627e02503557ae102c25c6b0e66b5ed69ee327e224bb95e70ca29"},
    2: {"repo": "allenai/reward-bench-2", "revision": "7ff08853b0d5686e79b13fda8677024f566a104a",
        "path": "data/test-00000-of-00001.parquet", "sha256": "c8ec60efbd75d2f9dcba4121e6101f7a6015abc38a34e034ae2c7ae886265958"},
}
RULES = {"longest_wins": length.longest_wins, "shortest_wins": length.shortest_wins}
RANDOM_RUNS = 200


def local_file(version):
    return DATA / f"v{version}" / pathlib.Path(FILES[version]["path"]).name


def get_file(version, download=False):
    """The local copy of the public file. Stops if it is not exactly the version we planned with."""
    info, target = FILES[version], local_file(version)
    if download and not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{info['repo']}/resolve/{info['revision']}/{info['path']}"
        print("downloading", url)
        urllib.request.urlretrieve(url, target)
    if not target.exists():
        raise SystemExit(f"{target} is missing. Run: python scripts/length_baseline.py --download")
    if hashlib.sha256(target.read_bytes()).hexdigest() != info["sha256"]:
        raise SystemExit(f"{target} is not the expected version. Delete it and download again.")
    return target


def official(items, version):
    """Official subset scores and the overall score, with intervals."""
    cells = metrics.v1_cells(items) if version == 1 else metrics.v2_cells(items)
    combine = metrics.v1_overall if version == 1 else metrics.v2_overall
    point = stats.shares(cells)
    subsets = point if version == 1 else metrics.v2_subsets(point)
    return {"overall": stats.summary(stats.estimate(cells, combine)),
            **({"sections": {k: round(float(v), 4) for k, v in metrics.v1_sections(point).items()}} if version == 1 else {}),
            "subsets": {k: round(float(v), 4) for k, v in subsets.items()}}


def random_baseline(items, version):
    """Average official score of random scorers. Needed for Ties, where chance is not simply 1/4."""
    runs = []
    for seed in range(RANDOM_RUNS):
        rows = length.random_scores(items, seed)
        point = stats.shares(metrics.v1_cells(rows) if version == 1 else metrics.v2_cells(rows))
        runs.append(point if version == 1 else metrics.v2_subsets(point))
    subsets = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
    overall = metrics.v1_overall(subsets) if version == 1 else sum(subsets.values()) / len(subsets)
    return {"overall": round(float(overall), 4), "subsets": {k: round(v, 4) for k, v in subsets.items()}}


def shape(items):
    """Where can length be tested at all? Counts and shares of pairs, never single prompts."""
    cells = length.pair_cells(items)
    out = {}
    for subset, rows in metrics.group_by_subset(items).items():
        pairs = {side: int(sum(cells[subset, side][2])) if (subset, side) in cells else 0
                 for side in ("longer", "shorter", "similar")}
        total = sum(pairs.values())
        out[subset] = {"prompts": len(rows), "pairs": total,
                       **{f"correct_{side}": round(n / total, 4) for side, n in pairs.items()}}
    return out


def precision(items):
    """How wide is the interval of the length gap? Tried with random scores, the noisiest case."""
    cells = length.pair_cells(length.random_scores(items))
    low, high = stats.interval(stats.estimate(cells, length.length_gap(length.usable_subsets(cells)))[1])
    return round((high - low) / 2, 4)


def measure(version):
    items = scores.benchmark_items(get_file(version), version)
    no_ties = [i for i in length.longest_wins(items) if i["subset"] != "Ties"]  # Ties has its own rules, so tests skip it
    return {"dataset": FILES[version]["repo"], "revision": FILES[version]["revision"], "prompts": len(items),
            "answers": sum(len(i["lengths"]) for i in items),
            "rules": {name: official(rule(items), version) for name, rule in RULES.items()},
            "random": random_baseline(items, version),
            "correct_answer_length": shape(length.longest_wins(items)),
            "subsets_for_the_length_gap": length.usable_subsets(length.pair_cells(no_ties)),
            "length_gap_half_interval_with_random_scores": precision(no_ties),
            "subsets_for_the_wrong_pair_test": sorted(length.wrong_pair_cells(no_ties))}


def draw(data):
    from figure_style import BLUE, INK, ORANGE, finish, plt

    # Figure 1: the rule scores on both benchmarks
    v1, v2 = data["v1"], data["v2"]
    rows = [("RewardBench 2", None, None, None)]
    rows += [(s, v2["rules"]["longest_wins"]["subsets"][s], v2["rules"]["shortest_wins"]["subsets"][s],
              v2["random"]["subsets"][s]) for s in (*metrics.V2_BEST_OF_4, "Ties")]
    rows += [("RewardBench v1", None, None, None)]
    chance = metrics.v1_sections(v1["random"]["subsets"])
    rows += [(s, v1["rules"]["longest_wins"]["sections"][s], v1["rules"]["shortest_wins"]["sections"][s], chance[s])
             for s in metrics.V1_SECTIONS]
    figure, axis = plt.subplots(figsize=(9.6, 6.6))
    figure.subplots_adjust(left=0.17, right=0.97, top=0.82, bottom=0.14)
    for y, (name, longest, shortest, guess) in enumerate(rows):
        if longest is None:
            axis.text(-5, y + 0.1, name, fontsize=11, weight="bold", color=INK, va="center")
            continue
        axis.plot([100 * longest, 100 * shortest], [y, y], color="#d5d5d5", lw=2.5, zorder=1)
        axis.plot([100 * guess] * 2, [y - 0.32, y + 0.32], color=INK, lw=2, zorder=2)
        for value, other, color in ((longest, shortest, BLUE), (shortest, longest, ORANGE)):
            axis.scatter(100 * value, y, s=90, color=color, edgecolor="white", lw=1.5, zorder=3)
            right = value >= other
            place = guess if not right and 0 < value - guess < 0.06 else value  # keep the number off the black line
            axis.annotate(f"{100 * value:.0f}".replace("-", "−"), (100 * place, y), xytext=(9 if right else -9, 0), textcoords="offset points",
                          ha="left" if right else "right", va="center", fontsize=9.5, color=INK)
    axis.set_yticks([y for y, r in enumerate(rows) if r[1] is not None], [r[0] for r in rows if r[1] is not None], fontsize=10.5)
    axis.set_ylim(len(rows) - 0.4, -0.7)
    axis.set_xlim(-6, 100)
    axis.set_xlabel("Official score in %, higher is better", fontsize=10)
    axis.grid(axis="x", color="#ececec", lw=0.8)
    axis.tick_params(axis="y", length=0)
    handles = [axis.scatter([], [], s=80, color=BLUE, label="Rule: longest answer wins"),
               axis.scatter([], [], s=80, color=ORANGE, label="Rule: shortest answer wins"),
               axis.plot([], [], color=INK, lw=2, label="Random guessing")[0]]
    figure.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.16, 0.905), ncol=3, frameon=False, fontsize=10)
    figure.suptitle("On Focus, “always pick the shortest answer” is right twice as often as guessing", x=0.012, y=0.975, ha="left", fontsize=14, weight="bold", color=INK)
    finish(figure, ROOT / "docs/figures/length_baseline.png",
           "Real result, no model used. Public data, averages only. v1 without the older “prior sets”.")

    # Figure 2: where the correct answer is longer or shorter
    figure, axis = plt.subplots(figsize=(9.6, 7.4))
    figure.subplots_adjust(left=0.23, right=0.97, top=0.85, bottom=0.12)
    names, y, ticks = [], 0, []
    for title, block, order in (("RewardBench 2", v2, (*metrics.V2_BEST_OF_4, "Ties")),
                                ("RewardBench v1", v1, metrics.V1_SUBSETS)):
        y += 0.6 if y else 0
        axis.text(-1, y + 0.1, title, fontsize=11, weight="bold", ha="right", va="center", color=INK)
        y += 1
        for subset in order:
            row, left = block["correct_answer_length"][subset], 0
            for key, color in (("correct_longer", BLUE), ("correct_similar", "#dddddd"), ("correct_shorter", ORANGE)):
                axis.barh(y, 100 * row[key], left=left, height=0.72, color=color, edgecolor="white", lw=1)
                left += 100 * row[key]
            used = subset in block["subsets_for_the_length_gap"]
            names.append(("● " if used else "") + subset)
            ticks.append(y)
            y += 1
    axis.set_yticks(ticks, names, fontsize=9)
    axis.set_ylim(y - 0.4, -0.7)
    axis.set_xlim(0, 100)
    axis.set_xlabel("Share of (correct, wrong) pairs in %", fontsize=10)
    axis.tick_params(axis="y", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=t) for c, t in
               ((BLUE, "Correct answer is longer"), ("#dddddd", "Similar length (within 10%)"),
                (ORANGE, "Correct answer is shorter"))]
    figure.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.22, 0.925), ncol=3, frameon=False, fontsize=9.5)
    figure.suptitle("Is the correct answer the longer one? It depends on the subset", x=0.012, y=0.98, ha="left", fontsize=14,
                    weight="bold", color=INK)
    finish(figure, ROOT / "docs/figures/correct_answer_length.png",
           "Real result, no model used. ● = used for the length gap: at least 20 prompts with a longer and 20 with a shorter "
           "correct answer.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--chart-only", action="store_true")
    args = parser.parse_args()
    if not args.chart_only:
        for version in FILES:
            get_file(version, args.download)
        data = {"what": "REAL RESULT, no model: official scores of rules that see only the number of characters",
                                "v1": measure(1), "v2": measure(2)}
        RESULT.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    data = json.loads(RESULT.read_text(encoding="utf-8"))
    draw(data)
    for name in ("v1", "v2"):
        block = data[name]
        print(name, {k: v["overall"] for k, v in block["rules"].items()}, "random", block["random"]["overall"])


if __name__ == "__main__":
    main()
