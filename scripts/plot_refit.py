"""The refit-against-DR4 figure, from compare_refit.py's _sources.csv.

Usage:
  python -I scripts/plot_refit.py SOURCES_CSV OUT (writes OUT.pdf and OUT.png)

Three panels: (a) our period against DR4's, coloured by whether our orbit
is more likely than DR4's on the same data by more than 5 in ln L; (b) the
jitter against DR4's where the periods agree within 5%; (c) the
distribution of that likelihood gain.
"""
import csv
import math
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"  # categorical slots 1 and 2
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
GAIN = 5.0


def main():
    path, out = sys.argv[1], sys.argv[2]
    rows = list(csv.DictReader(open(path, newline="")))
    f = lambda r, k: float(r[k]) if r[k] not in ("", "None") else None  # noqa: E731
    plt.rcParams.update({
        "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
        "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    })
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.5), constrained_layout=True)

    gain = [f(r, "ln_l_gain") for r in rows]
    better = [g is not None and g > GAIN for g in gain]
    for flag, colour, label in ((False, BLUE, f"gain $\\leq$ {GAIN:g}"), (True, ORANGE, f"gain > {GAIN:g}")):
        xs = [f(r, "dr4_period") for r, b in zip(rows, better) if b == flag]
        ys = [f(r, "period") for r, b in zip(rows, better) if b == flag]
        ax[0].scatter(xs, ys, s=3, lw=0, color=colour, alpha=0.6, label=f"{label} ({len(xs)})", rasterized=True)
    ax[0].plot([1, 5e4], [1, 5e4], color=INK2, lw=0.6)
    ax[0].set(xscale="log", yscale="log", xlim=(1, 6e4), ylim=(1, 6e4),
              xlabel="DR4 period (d)", ylabel="Refit period (d)")
    ax[0].legend(loc="upper left", fontsize=7, markerscale=3)
    ax[0].set_title("(a)", loc="left", color=INK)

    agree = [r for r in rows if abs(math.log(f(r, "period") / f(r, "dr4_period"))) < math.log(1.05)
             and f(r, "dr4_jitter") is not None]
    xs, ys = [f(r, "dr4_jitter") for r in agree], [f(r, "jitter") for r in agree]
    top = max(max(xs, default=0.1), max(ys, default=0.1)) * 1.05
    ax[1].scatter(xs, ys, s=3, lw=0, color=BLUE, alpha=0.6, rasterized=True)
    ax[1].plot([0, top], [0, top], color=INK2, lw=0.6)
    ax[1].set(xlim=(0, top), ylim=(0, top), xlabel="DR4 jitter (mas)", ylabel="Refit jitter (mas)")
    ax[1].set_title(f"(b) periods within 5% ({len(agree)})", loc="left", color=INK)

    g = [x for x in gain if x is not None]
    # Symmetric log of the gain: linear within 1, logarithmic beyond.
    ax[2].hist([max(x, -2.0) for x in g], bins=[-2, -1, -0.5, 0, 0.5, 1, 2, 5, 10, 20, 50, 100, 1e3, 1e4],
               color=BLUE, edgecolor="white", linewidth=1.0)
    ax[2].axvline(GAIN, color=ORANGE, lw=1.0)
    ax[2].set_xscale("symlog", linthresh=1.0)
    ax[2].set_xticks([-1, 0, 1, 10, 100, 1000, 10000], ["$-1$", "0", "1", "10", "$10^2$", "$10^3$", "$10^4$"])
    ax[2].set(xlim=(-2, 1e4), xlabel="ln L refit $-$ ln L at DR4 orbit", ylabel="Sources")
    ax[2].set_title(f"(c) same data ({len(g)})", loc="left", color=INK)

    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=200)


if __name__ == "__main__":
    main()
