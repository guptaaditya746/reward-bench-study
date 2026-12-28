"""Can we trust the size of a score difference?

Many reward models are trained with the Bradley-Terry rule: P(A better than B) = sigmoid(score A - score B).
If that holds, then of all pairs with 80% confidence, about 80% should be right.
"""
import numpy as np


def confidence_and_right(items):
    """For every (correct, wrong) pair: how sure is the model of its favourite, and is the favourite the correct one?"""
    gaps = np.array([item["scores"][i] - item["scores"][j] for item in items
                     for i in range(item["num_correct"]) for j in range(item["num_correct"], len(item["scores"]))], float)
    confidence = 1 / (1 + np.exp(-np.abs(gaps)))
    return confidence, np.where(gaps == 0, 0.5, gaps > 0)


def reliability(confidence, right, bins=5):
    """Average confidence and share right in equal steps from 0.5 to 1."""
    step = np.minimum(((confidence - 0.5) / 0.5 * bins).astype(int), bins - 1)
    return [{"confidence": float(confidence[step == b].mean()), "right": float(right[step == b].mean()),
             "pairs": int((step == b).sum())} for b in range(bins) if (step == b).any()]


def calibration_error(table):
    """Average distance between confidence and share right, weighted by the number of pairs. 0 is perfect."""
    total = sum(row["pairs"] for row in table)
    return sum(row["pairs"] * abs(row["confidence"] - row["right"]) for row in table) / total
