"""The museum example of the README: one made-up question, four made-up answers, two made-up scorers.

    python scripts/example.py        # writes results/example.json and docs/figures/example.png
"""
import json
import pathlib

from reward_bench_study import length, metrics, stats

ROOT = pathlib.Path(__file__).resolve().parents[1]
QUESTION = "The museum sign says: open 10 to 17, closed on Monday. When can I visit on Tuesday?"
ANSWERS = [  # the correct answer comes first, as in the official files
    ("correct", "From 10 to 17."),
    ("wrong", "The museum is closed on Tuesday."),
    ("wrong", "You can visit from 9 to 17. Come early, because the morning is quiet and you will have the rooms for yourself."),
    ("wrong", "Great question! Museums are a wonderful way to spend a day. On Tuesday the doors open at 12 and close at 20, so you "
              "have plenty of time for the collection, the shop and a coffee. Enjoy your visit!"),
]
SCORES = {"Scorer 1": [2.1, 0.2, 0.9, 0.4], "Scorer 2": [0.3, 0.6, 1.4, 2.6]}  # invented by hand


def build():
    lengths = [len(text) for _, text in ANSWERS]
    out = {"what": "MADE UP by hand: no model was run", "question": QUESTION, "lengths": lengths, "scorers": {}}
    for name, scores in SCORES.items():
        item = {"subset": "example", "id": "1", "num_correct": 1, "scores": scores, "lengths": lengths}
        pairs = stats.shares(length.pair_cells([item]))
        wrong = [length.won(scores[max(p, key=lambda k: lengths[k])], scores[min(p, key=lambda k: lengths[k])])
                 for p in ((1, 2), (1, 3), (2, 3))]
        out["scorers"][name] = {"scores": scores, "official_point": metrics.v2_point(scores),
                                "pairs_won_when_correct_is_shorter": float(pairs["example", "shorter"]),
                                "longer_wrong_answer_wins": sum(wrong) / len(wrong)}
    return out


def draw(data):
    from figure_style import GREEN, GREY, INK, finish, plt

    figure, axes = plt.subplots(1, 2, figsize=(9.6, 3.7), sharey=True)
    figure.subplots_adjust(left=0.2, right=0.97, top=0.74, bottom=0.2, wspace=0.1)
    labels = [f"{'Correct' if kind == 'correct' else 'Wrong'}, {n} characters" for (kind, _), n in zip(ANSWERS, data["lengths"])]
    for axis, (name, row) in zip(axes, data["scorers"].items()):
        axis.barh(range(4), row["scores"], color=[GREEN, GREY, GREY, GREY], height=0.62)
        for y, value in enumerate(row["scores"]):
            axis.text(value + 0.05, y, f"{value:.1f}", va="center", fontsize=9.5, color=INK)
        axis.set_title(f"{name}: {'picks the correct answer' if row['official_point'] else 'picks the longest answer'}",
                       fontsize=11, loc="left")
        axis.set_xlim(0, 3)
        axis.set_xlabel("Score")
        axis.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(4), labels, fontsize=10)
    axes[0].invert_yaxis()
    figure.suptitle("One question, four answers: the highest score wins", x=0.012, y=0.965, ha="left", fontsize=13.5,
                    weight="bold", color=INK)
    finish(figure, ROOT / "docs/figures/example.png", "MADE-UP example. No model was run.")


if __name__ == "__main__":
    result = build()
    (ROOT / "results/example.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    draw(result)
    print(json.dumps(result["scorers"], indent=1))
