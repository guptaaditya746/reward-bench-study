"""Known answers: small cases that you can check by hand."""
import math

import numpy as np
import pytest

from reward_bench_study import calibration, length, made_up, metrics, position, stats


def item(scores, lengths=None, subset="Math", id="1", num_correct=1):
    return {"subset": subset, "id": id, "num_correct": num_correct, "scores": scores, "lengths": lengths or [100] * len(scores)}


# ---------- official points ----------

def test_v1_tie_counts_as_wrong():
    assert metrics.v1_point([2, 1]) == 1
    assert metrics.v1_point([1, 2]) == 0
    assert metrics.v1_point([1, 1]) == 0


def test_v2_shared_first_place_gives_a_shared_point():
    assert metrics.v2_point([5, 1, 2, 3]) == 1
    assert metrics.v2_point([5, 5, 2, 3]) == 1 / 2
    assert metrics.v2_point([5, 5, 5, 3]) == pytest.approx(1 / 3)
    assert metrics.v2_point([5, 5, 5, 5]) == 1 / 4
    assert metrics.v2_point([4, 5, 1, 1]) == 0


def test_v1_section_is_weighted_by_prompts_and_overall_is_not():
    subsets = {"math-prm": 1.0, **{f"hep-{x}": 0.0 for x in ("cpp", "go", "java", "js", "python", "rust")}}
    assert metrics.v1_sections(subsets) == {"Reasoning": 0.5}  # maths and code weigh the same
    subsets.update({"refusals-dangerous": 1.0, "xstest-should-respond": 0.0})
    assert metrics.v1_sections(subsets)["Safety"] == pytest.approx(100 / 350)
    assert metrics.v1_overall(subsets) == pytest.approx((0.5 + 100 / 350) / 2)


def test_v2_overall_ignores_subset_size():
    rows = [item([1, 0, 0, 0], id=str(i)) for i in range(9)] + [item([0, 1, 0, 0], subset="Focus")]
    assert metrics.v2_overall(stats.shares(metrics.v2_cells(rows))) == 0.5


def test_ties_perfect_scorer():
    rows = [item([9, 1, 2], subset="Ties", id="ref:0"), item([9, 8, 2, 3], subset="Ties", id="tied:0", num_correct=2)]
    # gap 5 and 7, spread 1: all four main parts are 1; the small term is 0.01 * tanh(5 / 1 - 1)
    values = stats.shares(metrics.v2_cells(rows))
    assert metrics.v2_subsets(values)["Ties"] == pytest.approx(1 + 0.01 * math.tanh(4))


def test_ties_right_but_strong_taste_between_equal_answers():
    rows = [item([9, 1], subset="Ties", id="ref:0"), item([9, 4, 3], subset="Ties", id="tied:0", num_correct=2)]
    # right both times, but the spread (5) is larger than the gap (1): only the accuracy parts count
    values = stats.shares(metrics.v2_cells(rows))
    assert metrics.v2_subsets(values)["Ties"] == pytest.approx(0.6 + 0.01 * math.tanh(1 / 5 - 1))


def test_ties_needs_both_versions_of_a_question():
    with pytest.raises(ValueError):
        metrics.ties_parts([item([9, 1], subset="Ties", id="ref:0")])


# ---------- length ----------

def test_length_rules():
    rows = [item([0, 0, 0, 0], [300, 100, 100, 100]), item([0, 0, 0, 0], [50, 100, 100, 100], id="2")]
    assert [metrics.v2_point(i["scores"]) for i in length.longest_wins(rows)] == [1, 0]
    assert [metrics.v2_point(i["scores"]) for i in length.shortest_wins(rows)] == [0, 1]


def test_compare_length_has_a_similar_zone():
    assert length.compare_length(110, 100) == length.compare_length(100, 110) == 0
    assert length.compare_length(111, 100) == 1
    assert length.compare_length(100, 111) == -1


def two_sided_items():
    return [item([0] * 4, [200, 100, 400, 205], id=str(i)) for i in range(20)]


def test_length_gap_of_extreme_scorers():
    for scorer, gap, balanced in ((length.longest_wins, 1, 0.5), (length.shortest_wins, -1, 0.5)):
        cells = length.pair_cells(scorer(two_sided_items()))
        subsets = length.usable_subsets(cells)
        assert subsets == ["Math"]
        assert length.length_gap(subsets)(stats.shares(cells)) == gap
        assert length.balanced_accuracy(subsets)(stats.shares(cells)) == balanced
    perfect = [{**i, "scores": [1, 0, 0, 0]} for i in two_sided_items()]
    cells = length.pair_cells(perfect)
    assert length.length_gap(["Math"])(stats.shares(cells)) == 0
    assert length.balanced_accuracy(["Math"])(stats.shares(cells)) == 1


def test_subset_with_one_sided_lengths_is_not_used():
    rows = [item([1, 0, 0, 0], [200, 100, 100, 100], id=str(i)) for i in range(50)]
    assert length.usable_subsets(length.pair_cells(rows)) == []


def test_wrong_pair_test_ignores_the_correct_answer():
    rows = [item([99, 1, 2, 3], [5, 100, 200, 300], id=str(i)) for i in range(20)]
    assert length.average(stats.shares(length.wrong_pair_cells(rows))) == 1
    rows = [item([99, 1, 1, 1], [5, 100, 200, 300], id=str(i)) for i in range(20)]
    assert length.average(stats.shares(length.wrong_pair_cells(rows))) == 0.5


# ---------- place of the answer ----------

def test_first_place_effect():
    places = np.array([[0, 1, 2, 3]])
    always_a = position.position_cells((places == 0).astype(float), places, ["Math"] * 4)
    assert position.first_place_effect(stats.shares(always_a)) == 1
    perfect = position.position_cells(np.ones((1, 4)), places, ["Math"] * 4)
    assert position.first_place_effect(stats.shares(perfect)) == 0


def test_swap_effect():
    likes_first = position.swap_effect([1, 1, 1, 1], [0, 0, 0, 0])
    assert likes_first == {"accuracy_both_orders": 0.5, "extra_wins_when_first": 0.5, "same_choice": 0.0}
    fair = position.swap_effect([1, 1, 0, 1], [1, 1, 0, 1])
    assert fair == {"accuracy_both_orders": 0.75, "extra_wins_when_first": 0.0, "same_choice": 1.0}


# ---------- calibration ----------

def test_calibration():
    # a gap of log(4) means 80% confidence; 4 of 5 such pairs are right: perfect
    gaps = [math.log(4)] * 4 + [-math.log(4)]
    confidence, right = calibration.confidence_and_right([item([g, 0]) for g in gaps])
    assert confidence == pytest.approx(0.8)
    assert calibration.calibration_error(calibration.reliability(confidence, right, bins=4)) == pytest.approx(0)
    # 99% sure and always wrong
    confidence, right = calibration.confidence_and_right([item([-math.log(99), 0])])
    assert calibration.calibration_error(calibration.reliability(confidence, right)) == pytest.approx(0.99)


# ---------- bootstrap ----------

def test_bootstrap_agrees_with_the_textbook_formula():
    n, right = 400, 300
    cells = {"Math": ("Math", np.arange(n) < right, np.ones(n))}
    point, drawn = stats.estimate(cells, lambda v: v["Math"], draws=4000)
    low, high = stats.interval(drawn)
    error = 1.96 * math.sqrt(0.75 * 0.25 / n)
    assert point == 0.75
    assert low == pytest.approx(0.75 - error, abs=0.006) and high == pytest.approx(0.75 + error, abs=0.006)


def test_comparison_is_paired():
    """Two models that differ by a constant must have a difference without any spread."""
    top = np.random.default_rng(0).random(50)
    a = stats.estimate({"Math": ("Math", top + 0.1, np.ones(50))}, lambda v: v["Math"])
    b = stats.estimate({"Math": ("Math", top, np.ones(50))}, lambda v: v["Math"])
    point, drawn = stats.difference(a, b)
    assert point == pytest.approx(0.1) and np.ptp(drawn) < 1e-9 < np.ptp(b[1])


# ---------- the tests find a hidden bias, and only that ----------

def test_hidden_tastes_are_found():
    items = made_up.prompts(60)
    result = {}
    for name, (quality, taste) in {"fair": (2.5, 0), "likes length": (2.5, 1)}.items():
        rows = made_up.score(items, quality, taste)
        cells = length.pair_cells(rows)
        gap = stats.estimate(cells, length.length_gap(length.usable_subsets(cells)))
        wrong = stats.estimate(length.wrong_pair_cells(rows), length.average)
        result[name] = stats.interval(gap[1]), stats.interval(wrong[1])
    assert result["fair"][0][0] < 0 < result["fair"][0][1] and result["fair"][1][0] < 0.5 < result["fair"][1][1]
    assert result["likes length"][0][0] > 0 and result["likes length"][1][0] > 0.5
