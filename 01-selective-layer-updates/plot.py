"""Draw the forest plot from the published book-level analysis."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROWS = (
    ("gate-off", "Gated selector", "no updates"),
    ("gate-gated_uniform", "Gated selector", "gated random layer"),
    ("learned-uniform", "Ungated selector", "random layer"),
    ("all-off", "All six layers", "no updates"),
)
INK, MUTED, PRIMARY = "#162A40", "#50637A", "#006C68"


def signed(value):
    return f"{value:+.3f}".replace("-", "−")


def main():
    data = json.loads((HERE / "data/summary.json").read_text(encoding="utf-8"))
    bootstrap = data["bootstrap"]
    if (data["delta_unit"], bootstrap["unit"], bootstrap["percentiles"]) != (
        "0.001 nat/token", "book", [2.5, 97.5]
    ):
        raise ValueError("Unexpected units or interval definition")

    plt.rcdefaults()
    fig = plt.figure(figsize=(12, 5.7), facecolor="white")
    axes = fig.add_axes([0.303, 0, 0.383, 1], frameon=False)
    axes.set(xlim=(-0.35, 1.55), ylim=(0, 1))
    axes.set_axis_off()

    def label(x, y, text, size=12, color=INK, bold=False, align="left"):
        fig.text(x, y, text, color=color, fontsize=size, ha=align, va="center",
                 family="DejaVu Sans", weight="bold" if bold else "normal")

    label(0.03, 0.929, "Neither primary comparison shows a clear gain", 20, bold=True)
    label(0.03, 0.851, f"Qwen3-4B   ·   {len(data['test_idx'])} held-out PG-19 books"
          f"   ·   {bootstrap['repeats']:,} paired bootstrap resamples by book", 12, MUTED)

    label(0.03, 0.75, "PRIMARY", 11, PRIMARY, True)
    label(0.03, 0.433, "EXPLORATORY", 11, MUTED, True)
    label(0.494, 0.75, "Δ NLL  (0.001 nat/token)", 12, INK, True, "center")
    label(0.792, 0.75, "Mean", 12, INK, True, "right")
    label(0.896, 0.75, "95% interval", 12, INK, True, "center")

    for x in (-0.25, 0, 0.5, 1, 1.5):
        axes.vlines(x, 0.135, 0.705, color="#8293A1" if x == 0 else "#E2E9ED",
                    linewidth=1.5 if x == 0 else 1)
        axes.text(x, 0.098, f"{x:g}".replace("-", "−"), ha="center", va="center",
                  fontsize=11, color=INK if x == 0 else MUTED)

    for i, (key, policy, baseline) in enumerate(ROWS):
        y = (0.647, 0.53, 0.335, 0.218)[i]
        effect = data["comparisons"][key]
        mean, (lo, hi) = effect["mean"], effect["ci"]
        if not -0.35 <= lo <= mean <= hi <= 1.55:
            raise ValueError(f"Check plotting bounds for {key}")
        color = PRIMARY if i < 2 else MUTED
        label(0.03, y + 0.023, policy, 13, INK, True)
        label(0.03, y - 0.026, f"vs. {baseline}", 12, MUTED)
        axes.hlines(y, lo, hi, color=color, linewidth=2.5)
        axes.vlines([lo, hi], y - 0.012, y + 0.012, color=color, linewidth=1.6)
        axes.plot(mean, y, marker="o" if i < 2 else "s", markersize=10,
                  markeredgecolor="white", markeredgewidth=1.2, color=color)
        label(0.792, y, signed(mean), 13, color, True, "right")
        label(0.896, y, f"[{signed(lo)}, {signed(hi)}]", 12, INK, False, "center")

    label(0.494, 0.041, "Lower favors the first policy", 11.5, MUTED, False, "center")
    out = HERE / "figures/effects.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
