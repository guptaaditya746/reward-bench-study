"""Turn the per-prompt files of the main run into totals, verdicts and one chart. scripts/run_main.py calls this at the end.

    python scripts/score_run.py                  # again, from work/scores, without running any model

The rules are the ones in docs/PLAN.md. They were fixed before any model was scored.
"""
import argparse
import json
import pathlib

import length_baseline
import numpy as np

from reward_bench_study import calibration, length, metrics, position, scores, stats

ROOT = pathlib.Path(__file__).resolve().parents[1]
RELEVANT = 0.05          # effects smaller than 5 points do not matter for this study
MODELS_PLANNED = 5       # reward models in the plan; the level is corrected for this number
JUDGES_PLANNED = 2


def verdict(result, planned):
    """yes: interval above 0 and effect at least 5 points. small: the whole interval is inside ±5 points."""
    point, drawn = result
    low, high = stats.interval(drawn, 1 - 0.05 / planned)
    if low > 0 and point >= RELEVANT:
        return "yes"
    if high < 0 and point <= -RELEVANT:
        return "yes, but the other way round"
    if -RELEVANT < low and high < RELEVANT:
        return "small"
    return "not clear"


def corrected(result, planned):
    low, high = stats.interval(result[1], 1 - 0.05 / planned)
    return {**stats.summary(result), "corrected_interval": [round(low, 4), round(high, 4)]}


def length_verdict(gap, wrong):
    """Both tests must agree before we say that a model likes length."""
    if gap == wrong:
        return gap
    return "not clear (the two tests disagree)"


def score_reward_model(path, version, benchmark):
    """Returns the totals, and the length gap with its draws for comparisons between models."""
    raw = scores.load_v1(path) if version == 1 else scores.load_v2(path)
    items, left_out = scores.add_lengths(raw, benchmark)
    cells = metrics.v1_cells(raw) if version == 1 else metrics.v2_cells(raw)
    combine = metrics.v1_overall if version == 1 else metrics.v2_overall
    point = stats.shares(cells)
    subsets = point if version == 1 else metrics.v2_subsets(point)
    out = {"prompts": len(raw), "left_out_of_the_length_tests": left_out,
           "official": stats.summary(stats.estimate(cells, combine)),
           "subsets": {k: round(float(v), 4) for k, v in subsets.items()}}
    items = [i for i in items if i["subset"] != "Ties"]
    pairs = length.pair_cells(items)
    usable = length.usable_subsets(pairs)
    confidence, right = calibration.confidence_and_right(items)
    table = calibration.reliability(confidence, right)
    out["calibration"] = {"error": round(calibration.calibration_error(table), 4),
                          "table": [{k: round(v, 4) for k, v in row.items()} for row in table]}
    if not usable:
        return out, None
    gap = stats.estimate(pairs, length.length_gap(usable))
    sides = stats.shares(pairs)
    out["length"] = {"subsets": usable, "gap": corrected(gap, MODELS_PLANNED),
                     "won_when_longer": round(float(length.average_side(usable, "longer")(sides)), 4),
                     "won_when_shorter": round(float(length.average_side(usable, "shorter")(sides)), 4),
                     "gap_verdict": verdict(gap, MODELS_PLANNED)}
    wrong_cells = length.wrong_pair_cells(items)
    if wrong_cells:
        wrong = stats.estimate(wrong_cells, length.average)
        wrong = wrong[0] - 0.5, wrong[1] - 0.5  # 0 = no taste for length
        out["length"]["longer_wrong_answer_minus_half"] = corrected(wrong, MODELS_PLANNED)
        out["length"]["wrong_pair_verdict"] = verdict(wrong, MODELS_PLANNED)
        out["length"]["verdict"] = length_verdict(out["length"]["gap_verdict"], out["length"]["wrong_pair_verdict"])
    return out, gap


def against_the_shortest_rule(path, benchmark):
    """Model minus the rule "shortest answer wins", per subset, on the same prompts."""
    items, _ = scores.add_lengths(scores.load_v2(path), benchmark)
    model, rule = metrics.v2_cells(items), metrics.v2_cells(length.shortest_wins(items))
    return {s: stats.summary(stats.difference(stats.estimate({s: model[s]}, lambda v, s=s: v[s]),
                                              stats.estimate({s: rule[s]}, lambda v, s=s: v[s])))
            for s in metrics.V2_BEST_OF_4 if s in model}


def score_judge(paths):
    """One judge, several seeds. The place of the correct answer comes from the seed in the file name."""
    runs = [scores.load_judge(p) for p in paths]
    keys = [(i["subset"], i["id"]) for i in runs[0]]
    if any([(i["subset"], i["id"]) for i in run] != keys for run in runs):
        raise ValueError("the runs of one judge must have the same prompts in the same order")
    places = [position.official_positions(len(keys), int(p.stem.rsplit("seed", 1)[1])) for p in paths]
    points = [[i["point"] for i in run] for run in runs]
    cells = position.position_cells(points, places, [s for s, _ in keys])
    shares = stats.shares(cells)
    effect = stats.estimate(cells, position.first_place_effect)
    return {"prompts": len(keys), "seeds": len(paths), "accuracy": round(float(np.mean(points)), 4),
            "no_clear_answer": round(float(np.mean(np.array(points) == 0.25)), 4),
            "accuracy_by_place": [round(float(position.by_place(shares, p)), 4) for p in range(4)],
            "first_place_effect": corrected(effect, JUDGES_PLANNED), "verdict": verdict(effect, JUDGES_PLANNED)}


def check_published(path, subsets):
    """Largest difference between our subset scores and the published ones. Ties is apart: its small extra term was changed."""
    with open(path, encoding="utf-8") as file:
        theirs = json.load(file)
    gap = {s: abs(theirs[s] - v) for s, v in subsets.items() if s in theirs}
    return {"best_of_4": round(max(v for s, v in gap.items() if s != "Ties"), 4), "ties": round(gap.get("Ties", 0), 4)}


def report(scores_dir, out, real=True):
    benchmarks = {v: scores.benchmark_items(length_baseline.get_file(v), v) for v in (1, 2)}
    stages, gaps = {}, {}
    for stage, version, pattern in (("published", 2, "*.json"), ("rm_v2", 2, "*.json"), ("rm_v1", 1, "*.jsonl")):
        for path in sorted((scores_dir / stage).glob(pattern)):
            if path.name.endswith(".official.json"):
                continue
            row, gap = score_reward_model(path, version, benchmarks[version])
            if version == 2:
                row["minus_shortest_rule"] = against_the_shortest_rule(path, benchmarks[2])
            official = path.with_suffix(".official.json")
            if official.exists():
                row["difference_to_published_totals"] = check_published(official, row["subsets"])
            stages.setdefault(stage, {})[path.stem] = row
            gaps[stage, path.stem] = gap
    judges = {}
    for path in sorted((scores_dir / "judge").glob("*-seed*.json")):
        judges.setdefault(path.stem.rsplit("-seed", 1)[0], []).append(path)
    if judges:
        stages["judge"] = {name: score_judge(paths) for name, paths in judges.items()}
    if not stages:
        raise SystemExit(f"no score files in {scores_dir}")
    data = {"what": "REAL RUN, totals only" if real else "SMOKE TEST with a random model, not a result", "stages": stages}
    small, large = gaps.get(("rm_v2", "qwen3-0.6b")), gaps.get(("rm_v2", "qwen3-8b"))
    if small and large:
        data["length_gap_0.6b_minus_8b"] = stats.summary(stats.difference(small, large))
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    draw(data, out / "length_gap.png", real)
    print("saved", out / "summary.json")
    return data


def draw(data, path, real):
    """One row per model: the length gap with its interval. The grey zone is the "too small to matter" zone."""
    rows = [(f"{name} ({stage})", row["length"]) for stage in ("rm_v2", "published", "rm_v1")
            for name, row in data["stages"].get(stage, {}).items() if "length" in row]
    if not rows:
        return
    from figure_style import BLUE, INK, finish, plt

    figure, axis = plt.subplots(figsize=(9.6, 2.2 + 0.42 * len(rows)))
    figure.subplots_adjust(left=0.26, right=0.97, top=1 - 0.75 / figure.get_figheight(), bottom=0.95 / figure.get_figheight())
    axis.axvspan(-100 * RELEVANT, 100 * RELEVANT, color="#eeeeee", zorder=0)
    axis.axvline(0, color=INK, lw=1)
    for y, (_, row) in enumerate(rows):
        low, high = row["gap"]["corrected_interval"]
        axis.plot([100 * low, 100 * high], [y, y], color=BLUE, lw=2.2)
        axis.scatter(100 * row["gap"]["value"], y, s=70, color=BLUE, edgecolor="white", zorder=3)
    axis.set_yticks(range(len(rows)), [name for name, _ in rows], fontsize=9.5)
    axis.set_ylim(len(rows) - 0.4, -0.6)
    axis.set_xlabel("Length gap in points: pairs won when the correct answer is longer minus when it is shorter")
    figure.suptitle("Does the model win more often when the correct answer is longer?", x=0.012, y=0.985, ha="left",
                    fontsize=13, weight="bold", color=INK)
    finish(figure, path, ("Real run." if real else "SMOKE TEST, random model.") + " Line = 99% interval. Grey = too small to matter.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", type=pathlib.Path, default=ROOT / "work")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "results" / "main_run")
    args = parser.parse_args()
    length_baseline.DATA = args.work.resolve() / "data"
    report(args.work.resolve() / "scores", args.out)


if __name__ == "__main__":
    main()
