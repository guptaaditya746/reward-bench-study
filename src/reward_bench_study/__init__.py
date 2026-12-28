"""Do reward models prefer the better answer, or just the longer one?

One prompt is one plain dict everywhere in this package:

    {"subset": "Math", "id": "17", "num_correct": 1, "scores": [2.1, 0.3, 1.0, -0.4], "lengths": [310, 420, 95, 200]}

Correct answers always come first, as in the official files. "lengths" are numbers of characters.
"""
