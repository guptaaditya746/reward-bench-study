"""Paired bootstrap over prompts.

Every number in this study is built from shares: right answers / prompts, or won pairs / pairs. One share is a "cell":

    cells["Math"] = (group, top, bottom)

`top` and `bottom` hold one number per prompt, and the share is sum(top) / sum(bottom). `group` names the prompts that are
drawn together. A `combine` function turns the shares into one final number, for example the average over the subsets.
"""
import zlib

import numpy as np


def shares(cells):
    with np.errstate(invalid="ignore"):  # an empty cell gives "not a number"
        return {name: np.sum(top) / np.sum(bottom) for name, (_, top, bottom) in cells.items()}


def estimate(cells, combine, draws=2000, seed=0):
    """The final number, and the same number for many re-drawn sets of prompts.

    Prompts are drawn with replacement inside each group. The draw depends only on the seed, the group name and the group
    size. So two models get the SAME prompts in draw 1, draw 2 and so on. This makes their comparison paired.
    """
    counts, drawn = {}, {}
    for name, (group, top, bottom) in cells.items():
        n = len(top)
        if (group, n) not in counts:
            rng = np.random.default_rng([seed, zlib.crc32(group.encode())])
            counts[group, n] = rng.multinomial(n, np.full(n, 1 / n), size=draws)  # how often each prompt was drawn
        times = counts[group, n]
        with np.errstate(invalid="ignore", divide="ignore"):
            drawn[name] = times @ np.asarray(top, float) / (times @ np.asarray(bottom, float))
    return float(combine(shares(cells))), np.asarray(combine(drawn), float)


def interval(drawn, level=0.95):
    """The middle 95% of the re-drawn numbers."""
    tail = 100 * (1 - level) / 2
    low, high = np.nanpercentile(drawn, [tail, 100 - tail])
    return [float(low), float(high)]


def summary(result, level=0.95):
    point, drawn = result
    return {"value": round(point, 4), "ci95" if level == 0.95 else "ci": [round(x, 4) for x in interval(drawn, level)]}


def difference(a, b):
    """a minus b, draw by draw. Both must come from `estimate` with the same seed and the same prompts."""
    return a[0] - b[0], a[1] - b[1]
