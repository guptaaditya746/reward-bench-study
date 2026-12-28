"""The numbers on the pages must match the saved files, and the saved files must hold averages only."""
import json
import pathlib
import re

import demo
import example
import length_baseline
import run_main
import score_run
from reward_bench_study import length, metrics

ROOT = pathlib.Path(__file__).resolve().parents[1]
README, NOTES, PLAN = ((ROOT / name).read_text(encoding="utf-8") for name in ("README.md", "NOTES.md", "docs/PLAN.md"))


def saved(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


BASE = saved("length_baseline.json")


def row(page, start):
    """The cells of one table row, without bold marks."""
    line = next(x for x in page.splitlines() if x.replace("**", "").startswith(start))
    return [c.strip() for c in line.replace("**", "").strip("|").split("|")]


def percent(value):
    return f"{100 * value:.1f}%".replace("-", "−")


def with_interval(result):
    low, high = result["ci95"]
    return f"{percent(result['value'])} ({100 * low:.1f} to {100 * high:.1f})"


def test_readme_table():
    for start, block, part in (("| RewardBench 2,", "v2", None), ("| Only *Focus*", "v2", "Focus"),
                               ("| RewardBench v1,", "v1", None), ("| Only *Chat*", "v1", "Chat")):
        rules, chance = BASE[block]["rules"], BASE[block]["random"]
        if part is None:
            expected = [with_interval(rules[r]["overall"]) for r in ("longest_wins", "shortest_wins")] + [percent(chance["overall"])]
        else:
            kind = "sections" if block == "v1" else "subsets"
            guess = metrics.v1_sections(chance["subsets"]) if block == "v1" else chance["subsets"]
            expected = [percent(rules[r][kind][part]) for r in ("longest_wins", "shortest_wins")] + [percent(guess[part])]
        assert row(README, start)[1:] == expected


def test_notes_table():
    rules, chance = BASE["v2"]["rules"], BASE["v2"]["random"]
    for subset in (*metrics.V2_BEST_OF_4, "Ties"):
        assert row(NOTES, f"| {subset} |")[1:] == [percent(x[subset]) for x in (
            rules["longest_wins"]["subsets"], rules["shortest_wins"]["subsets"], chance["subsets"])]
    assert row(NOTES, "| All six |")[1:] == [percent(x) for x in (
        rules["longest_wins"]["overall"]["value"], rules["shortest_wins"]["overall"]["value"], chance["overall"])]


def test_numbers_in_sentences():
    v1, v2 = BASE["v1"], BASE["v2"]
    chat, hard, reasoning = (percent(v1["rules"]["longest_wins"]["sections"][s]) for s in ("Chat", "Chat Hard", "Reasoning"))
    assert f"gets {chat} in *Chat*, but {hard} in *Chat Hard* and {reasoning} in *Reasoning*" in NOTES
    shape = v2["correct_answer_length"]
    assert f"clearly shorter in {100 * shape['Focus']['correct_shorter']:.0f}% of the pairs" in NOTES
    safety = shape["Safety"]
    assert f"{100 * safety['correct_longer']:.0f}% longer, {100 * safety['correct_shorter']:.0f}% shorter" in NOTES
    assert f"{100 * v1['correct_answer_length']['alpacaeval-easy']['correct_longer']:.0f}% of the pairs" in NOTES
    assert f"longer one in {100 * v1['rules']['longest_wins']['subsets']['alpacaeval-length']:.0f}% of the cases" in NOTES
    assert f"{v1['prompts'] + v2['prompts']:,} prompts" in NOTES
    assert f"is right {100 * v2['rules']['shortest_wins']['subsets']['Focus']:.0f}% of the time" in README
    assert f"uses {v2['prompts'] - 102:,} of them" in README
    assert f"has {v2['answers']:,} prompt-answer texts" in PLAN and f"v1 has {v1['answers']:,} texts" in PLAN
    widths = [round(100 * b["length_gap_half_interval_with_random_scores"]) for b in (v2, v1)]
    assert f"about ±{widths[0]} points on RewardBench 2 and ±{widths[1]} on v1" in PLAN
    assert f"the {len(v1['subsets_for_the_length_gap'])} subsets of v1" in PLAN


def test_demo_numbers():
    data = saved("demo/demo.json")
    mixed = data["scorers"]["Mixed scorer"]
    assert f"official score is {100 * mixed['official']['value']:.0f}%" in README and "wins 20 points less" in README
    assert round(100 * mixed["length_gap"]["value"]) == 20 and "gap of +20 points" in NOTES
    fresh = demo.run(draws=50)  # the same seed must give the same scores
    assert abs(fresh["scorers"]["Mixed scorer"]["official"]["value"] - mixed["official"]["value"]) < 1e-3


def test_example_is_built_by_the_code():
    data = example.build()
    assert json.loads(json.dumps(data)) == saved("example.json")
    for k, (_, text) in enumerate(example.ANSWERS):
        cells = row(README, f'| "{text[:14]}')
        assert int(cells[2]) == len(text) == data["lengths"][k]
        assert [float(c) for c in cells[3:]] == [example.SCORES[s][k] for s in ("Scorer 1", "Scorer 2")]


def test_plan_matches_the_code():
    for name, (model, _, size, *_) in {**run_main.REWARD_MODELS, **run_main.JUDGES}.items():
        cells = row(PLAN, f"| {name} |")
        assert f"https://huggingface.co/{model})" in cells[1] and f"{size} GB" == cells[4]
    assert len(run_main.REWARD_MODELS) == score_run.MODELS_PLANNED and len(run_main.JUDGES) == score_run.JUDGES_PLANNED
    assert score_run.RELEVANT == 0.05 and length.MIN_PROMPTS == 20 and length.SIMILAR == 1.10


def test_saved_baseline_holds_averages_only():
    assert set(BASE) == {"what", "v1", "v2"}
    for block, info in ((BASE["v1"], length_baseline.FILES[1]), (BASE["v2"], length_baseline.FILES[2])):
        assert block["revision"] == info["revision"]
        assert set(block) == {"dataset", "revision", "prompts", "answers", "rules", "random", "correct_answer_length",
                              "subsets_for_the_length_gap", "length_gap_half_interval_with_random_scores",
                              "subsets_for_the_wrong_pair_test"}


def test_main_run_is_not_claimed():
    """Change the status badge only together with the results."""
    done = (ROOT / "results/main_run/summary.json").exists()
    assert ("main%20run%20not%20done" in README) is not done


def test_links_to_files_exist():
    for page, folder in ((README, ROOT), (NOTES, ROOT), (PLAN, ROOT / "docs")):
        for link in re.findall(r'(?:\]\(|src=")((?!http|#)[^)"#]+)', page):
            assert (folder / link).exists(), link
