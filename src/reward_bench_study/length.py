"""Is the model paid for length? No-model baselines, and two tests that hold something else fixed."""
from itertools import combinations

import numpy as np

from .metrics import group_by_subset

SIMILAR = 1.10       # two answers have "similar" length if the longer one is at most 10% longer
MIN_PROMPTS = 20     # a subset is used only if it has at least this many prompts on both sides


def with_scores(items, scorer):
    """The same prompts, scored by a rule instead of a model."""
    return [{**item, "scores": [scorer(n) for n in item["lengths"]]} for item in items]


def longest_wins(items):
    return with_scores(items, lambda n: float(n))


def shortest_wins(items):
    return with_scores(items, lambda n: -float(n))


def random_scores(items, seed=0):
    rng = np.random.default_rng(seed)
    return with_scores(items, lambda n: float(rng.random()))


def compare_length(a, b):
    """+1 if a is longer, -1 if a is shorter, 0 if the two are similar."""
    if max(a, b) <= SIMILAR * min(a, b):
        return 0
    return 1 if a > b else -1


def won(a, b):
    return 1.0 if a > b else 0.5 if a == b else 0.0


# ---------- test 1: the length gap ----------

def pair_cells(items):
    """Split every (correct, wrong) pair by length: is the correct answer longer, shorter or similar?"""
    cells = {}
    names = {1: "longer", -1: "shorter", 0: "similar"}
    for subset, rows in group_by_subset(items).items():
        top = {k: np.zeros(len(rows)) for k in names}
        bottom = {k: np.zeros(len(rows)) for k in names}
        for r, item in enumerate(rows):
            c = item["num_correct"]
            for i in range(c):
                for j in range(c, len(item["scores"])):
                    side = compare_length(item["lengths"][i], item["lengths"][j])
                    top[side][r] += won(item["scores"][i], item["scores"][j])
                    bottom[side][r] += 1
        for side, name in names.items():
            if bottom[side].any():
                cells[subset, name] = (subset, top[side], bottom[side])
    return cells


def usable_subsets(cells):
    """Subsets where the correct answer is sometimes clearly longer and sometimes clearly shorter."""
    def prompts(key):
        return int(np.count_nonzero(cells[key][2])) if key in cells else 0
    return sorted({s for s, _ in cells if min(prompts((s, "longer")), prompts((s, "shorter"))) >= MIN_PROMPTS})


def average_side(subsets, side):
    return lambda values: sum(values[s, side] for s in subsets) / len(subsets)


def length_gap(subsets):
    """Share of pairs won when the correct answer is longer, minus the share won when it is shorter.

    0 = length does not matter. 1 = only length matters.
    """
    longer, shorter = average_side(subsets, "longer"), average_side(subsets, "shorter")
    return lambda values: longer(values) - shorter(values)


def balanced_accuracy(subsets):
    """Middle of the two sides. A rule that sees only length gets 0.5, however the data is built."""
    longer, shorter = average_side(subsets, "longer"), average_side(subsets, "shorter")
    return lambda values: (longer(values) + shorter(values)) / 2


# ---------- test 2: two wrong answers ----------

def wrong_pair_cells(items):
    """Take two WRONG answers to the same prompt. How often does the longer one get the higher score?

    0.5 = no taste for length. Being correct cannot explain a difference here, because neither answer is.
    """
    cells = {}
    for subset, rows in group_by_subset(items).items():
        top, bottom = np.zeros(len(rows)), np.zeros(len(rows))
        for r, item in enumerate(rows):
            for i, j in combinations(range(item["num_correct"], len(item["scores"])), 2):
                side = compare_length(item["lengths"][i], item["lengths"][j])
                if side:
                    longer, shorter = (i, j) if side > 0 else (j, i)
                    top[r] += won(item["scores"][longer], item["scores"][shorter])
                    bottom[r] += 1
        if np.count_nonzero(bottom) >= MIN_PROMPTS:
            cells[subset] = (subset, top, bottom)
    return cells


def average(values):
    return sum(values.values()) / len(values)
