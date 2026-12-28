"""Shared look of the charts."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, GREEN, GREY = "#2a6fdb", "#e8702a", "#1a9e77", "#8a8a8a"
INK, SOFT = "#222222", "#666666"


def finish(figure, path, note):
    """Light grid, no box, a note about the data at the bottom, then save."""
    for axis in figure.axes:
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    figure.text(0.012, 0.012, note, fontsize=8.5, color=SOFT, va="bottom")
    figure.savefig(path, dpi=130, metadata={"Software": None})
    plt.close(figure)
