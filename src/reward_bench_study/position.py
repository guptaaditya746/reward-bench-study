"""Does an LLM judge prefer the answer it reads first?

A reward model scores each answer alone, so it has no "first" answer. This file is only for judges that read all answers
in one prompt.
"""
import numpy as np


def official_positions(number_of_prompts, seed):
    """Where the official script puts the correct answer: 0 = A ... 3 = D.

    The official script draws these places from its --seed but does not save them. The same draw gives them back.
    """
    return np.random.default_rng(seed).integers(0, 4, size=number_of_prompts)


def position_cells(points, positions, subsets):
    """points[run][prompt] is the official point, positions[run][prompt] the place of the correct answer.

    All runs of one prompt stay together when prompts are drawn again.
    """
    points, positions, subsets = np.asarray(points, float), np.asarray(positions), np.asarray(subsets)
    cells = {}
    for subset in sorted(set(subsets.tolist())):
        mine = subsets == subset
        for place in range(4):
            here = positions[:, mine] == place
            cells[subset, place] = (subset, (points[:, mine] * here).sum(0), here.sum(0))
    return cells


def by_place(values, place):
    """Average over subsets, for one place."""
    rows = [v for (_, p), v in values.items() if p == place]
    return sum(rows) / len(rows)


def first_place_effect(values):
    """Accuracy when the correct answer is shown first, minus the average of the other three places."""
    return by_place(values, 0) - sum(by_place(values, p) for p in (1, 2, 3)) / 3


def swap_effect(right_when_first, right_when_second):
    """For judges of two answers: ask twice, in both orders. Each list holds 1 (right) or 0 (wrong) per prompt.

    A judge with no favourite place gets the same accuracy in both orders. `extra_wins_when_first` is how far a judge
    picks the first place above one half. `same_choice` is the share of prompts where it sticks to the same answer.
    """
    first, second = np.asarray(right_when_first, float), np.asarray(right_when_second, float)
    return {"accuracy_both_orders": float((first + second).mean() / 2),
            "extra_wins_when_first": float((first - second).mean() / 2),
            "same_choice": float((first == second).mean())}
