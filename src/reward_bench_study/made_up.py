"""Made-up prompts and made-up scorers, for the demo and the tests. They say nothing about real models."""
import numpy as np

from .metrics import V2_BEST_OF_4


def prompts(n_per_subset=150, seed=0):
    """Best-of-4 prompts. Quality and length are drawn independently, so length carries no information here."""
    rng = np.random.default_rng(seed)
    return [{"subset": s, "id": str(k), "num_correct": 1, "quality": [1.0, 0.0, 0.0, 0.0],
             "lengths": np.maximum(20, rng.lognormal(6, 0.6, 4)).astype(int).tolist()}
            for s in V2_BEST_OF_4 for k in range(n_per_subset)]


def score(items, taste_for_quality, taste_for_length, noise=1.0, seed=1):
    """score = quality part + length part + noise. The two tastes are the hidden truth that our tests should find."""
    rng = np.random.default_rng(seed)
    out = []
    for item in items:
        lengths = np.log(np.array(item["lengths"], float))
        scores = (taste_for_quality * np.array(item["quality"]) + taste_for_length * (lengths - 6) / 0.6
                  + noise * rng.gumbel(size=4))
        out.append({**item, "scores": scores.tolist()})
    return out


def judge_points(number_of_prompts, positions, skill, first_bonus, seed=2):
    """A made-up judge of four answers. `first_bonus` is its hidden love for place A."""
    rng = np.random.default_rng(seed)
    points = np.zeros(positions.shape)
    for run in range(len(positions)):
        feeling = rng.gumbel(size=(number_of_prompts, 4))
        feeling[np.arange(number_of_prompts), positions[run]] += skill
        feeling[:, 0] += first_bonus
        points[run] = feeling.argmax(1) == positions[run]
    return points
