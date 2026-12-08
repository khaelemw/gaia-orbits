"""The note's figure: (a) the reproduction of DR4's published BIC, (b) our
refit against DR4's maximum on the same data, by solution type.

Usage:
  python -I scripts/plot_headline.py REPRODUCE_CSV[,CSV] OUT_STEM LABEL=SOURCES_CSV [LABEL=SOURCES_CSV ...]

REPRODUCE_CSV: scripts/reproduce_nss.py output; each SOURCES_CSV:
scripts/compare_headline.py's OUT_PREFIX_sources.csv for one solution type,
LABEL its name on the plot. Writes OUT_STEM.pdf and OUT_STEM.png.

Outcomes in (b), per solution: the same maximum as DR4 (|Delta ln L| <=
0.01); higher, with our orbit at an edge of the search (e > 0.99 or the
period at 1 or 50,000 d); higher at an interior maximum; missed (our search
ended below DR4's maximum).
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Categorical slots 1-4 of the validated reference palette (light mode);
# adjacent-pair CVD Delta E >= 11.8. Three sit below 3:1 on white, so every
# series is named in the legend and the counts are printed beside the bars.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED = "#191919", "#666666"


def style(ax, grid_axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
    ax.grid(axis=grid_axis, color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)


def outcome(src):
    edge = (src.eccentricity_ours > 0.99) | (src.period_ours <= 1.001) | (src.period_ours >= 50_000 * 0.999)
    return np.select([src.outcome == "same", (src.outcome == "higher") & edge, src.outcome == "higher"],
                     ["same", "edge", "interior"], "missed")


def main():
    rep_paths, stem, *groups = sys.argv[1:]
    rep = pd.concat([pd.read_csv(p) for p in rep_paths.split(",")], ignore_index=True)
    rep = rep[rep.status == "ok"].copy()
    rep["pipeline"] = np.where(rep.solution_type.str.startswith("OrbitalAlternative"), "exoplanet", "binary")
    rep["dbic"] = (rep.bic_repro - rep.bic).abs().clip(lower=1e-9)

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), constrained_layout=True, width_ratios=[1, 1.15])

    bins = np.logspace(-9, 1, 41)
    reps = [(rep[rep.pipeline == "binary"].dbic, "Binary pipeline", BLUE),
            (rep[rep.pipeline == "exoplanet"].dbic, "Exoplanet pipeline", ORANGE)]
    a.hist([g[0].clip(upper=9.9) for g in reps], bins=bins, stacked=True, color=[g[2] for g in reps],
           label=[f"{g[1]}: {len(g[0]):,}" for g in reps], edgecolor="white", linewidth=0.5)
    a.set_xscale("log")
    a.set_xlabel(r"|BIC$_{\rm recomputed}$ $-$ BIC$_{\rm DR4}$|", fontsize=8, color=INK)
    a.set_ylabel("Solutions", fontsize=8, color=INK)
    a.set_title("(a) DR4's BIC from its own parameters", fontsize=8.5, color=INK, loc="left")
    a.set_ylim(0, a.get_ylim()[1] * 1.3)
    a.legend(fontsize=6.5, frameon=False, loc="upper left")
    style(a)

    cats = [("same", "Same maximum as DR4", BLUE), ("edge", "Higher, at an edge of the search", ORANGE),
            ("interior", "Higher, interior maximum", AQUA), ("missed", "Missed (our search lower)", YELLOW)]
    labels, rows = [], []
    for g in groups:
        label, path = g.split("=", 1)
        src = pd.read_csv(path)
        kind = outcome(src)
        labels.append(f"{label}\n({len(src):,})")
        rows.append([int((kind == c).sum()) for c, _, _ in cats])
    rows = np.array(rows, dtype=float)
    share = rows / rows.sum(axis=1, keepdims=True) * 100
    y = np.arange(len(labels))[::-1]
    left = np.zeros(len(labels))
    for j, (c, name, colour) in enumerate(cats):
        b.barh(y, share[:, j], left=left, height=0.6, color=colour, edgecolor="white", linewidth=1.0,
               label=f"{name}: {int(rows[:, j].sum()):,}")
        left += share[:, j]
    for i in range(len(labels)):
        b.text(101, y[i], " / ".join(f"{int(v):,}" for v in rows[i]), va="center", fontsize=6, color=MUTED)
    b.text(101, y[0] + 0.45, "same / edge /\ninterior / missed", va="bottom", fontsize=5.5, color=MUTED)
    b.set_yticks(y, labels, fontsize=7.5)
    b.set_xlim(0, 100)
    b.set_xlabel("Share of refitted solutions (%), same data and likelihood", fontsize=8, color=INK)
    b.set_title("(b) Our maximum against DR4's", fontsize=8.5, color=INK, loc="left")
    b.legend(fontsize=6.3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    style(b, grid_axis="x")

    fig.savefig(stem + ".pdf")
    fig.savefig(stem + ".png", dpi=200)
    print("wrote", stem + ".pdf", stem + ".png")


if __name__ == "__main__":
    main()
