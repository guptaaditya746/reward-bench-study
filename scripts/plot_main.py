"""Draw docs/figures/length_result.png from the saved totals in results/main_run/summary.json. No model is needed."""
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODELS = [("qwen3-0.6b", "Qwen3 0.6B"), ("qwen3-1.7b", "Qwen3 1.7B"), ("grm-2b", "GRM Gemma-2 2B"), ("qwen3-4b", "Qwen3 4B"), ("qwen3-8b", "Qwen3 8B")]
COLOURS = {"yes": "#d9822b", "not clear": "#8a929c", "small": "#2a6fbb"}


def main():
    rows = json.loads((ROOT / "results/main_run/summary.json").read_text())["stages"]["rm_v2"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    for ax, key, title in ((axes[0], "gap", "Test 1: wins more often when the\ncorrect answer is the longer one"),
                           (axes[1], "longer_wrong_answer_minus_half", "Test 2: of two WRONG answers,\nprefers the longer one")):
        ax.axvspan(-5, 5, color="#f1f1f1", lw=0)
        ax.axvline(0, color="#777777", lw=1)
        for y, (model, _) in enumerate(MODELS):
            length = rows[model]["length"]
            colour, part = COLOURS[length["verdict"]], length[key]
            ax.plot([100 * v for v in part["corrected_interval"]], [y, y], color=colour, lw=3.5, alpha=0.5, solid_capstyle="round")
            ax.scatter(100 * part["value"], y, s=75, color=colour, zorder=3)
            ax.text(100 * part["value"], y - 0.27, f"+{100 * part['value']:.1f}", ha="center", fontsize=10)
        ax.set(xlim=(-6, 18), ylim=(4.6, -0.7), xlabel="points above no preference")
        ax.set_title(title, loc="left", fontsize=11.5, weight="bold")
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_yticks(range(len(MODELS)), [f"{label}\nlikes length: {rows[m]['length']['verdict']}" for m, label in MODELS], fontsize=10)
    fig.text(0.01, 0.015, "RewardBench 2, five subsets, our own run. Lines: 99% intervals over prompts. Grey area: below 5 points, too small to matter. "
             "Orange: both tests say yes.", fontsize=8.5, color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(ROOT / "docs/figures/length_result.png", dpi=150)


if __name__ == "__main__":
    main()
