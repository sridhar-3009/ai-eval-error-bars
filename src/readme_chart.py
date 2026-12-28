"""The headline chart at the top of the README.

Coverage of a nominal 95% error bar for one model's accuracy with n = 200
questions, for the naive interval (all nK answers treated as independent)
and the clustered CLT interval, in three settings:

  - the plasmode simulation on GSM8K, 10 runs per question
  - real answers resampled from the full GSM8K test set, 3 runs
  - real answers resampled from ARC-Challenge, 5 runs

Dots are the average over the four models, bars the range across them.

    python src/readme_chart.py    # writes docs/coverage.png
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_style import GRID, INK_2, METHOD_STYLE, apply_style  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "docs" / "coverage.png"
N = 200
SETTINGS = [  # (label, file, runs)
    ("Simulation, GSM8K\n10 runs per question", "sim_frequentist.parquet", 10),
    ("Real answers, full GSM8K\n3 runs per question", "real_coverage.parquet", 3),
    ("Real answers, ARC-Challenge\n5 runs per question", "arc_coverage.parquet", 5),
]
METHODS = [("naive", "Naive: every answer counted as independent"),
           ("clustered CLT", "Clustered by question")]


def coverage(file, K, method):
    d = pd.read_parquet(PROC / file)
    d = d[(d.target == "accuracy") & (d.n == N) & (d.K == K) & (d.method == method)]
    per_model = d.groupby("what").covered.mean() * 100
    return per_model.mean(), per_model.min(), per_model.max()


def main():
    apply_style()
    plt.rcParams.update({"font.size": 10, "xtick.labelsize": 9, "ytick.labelsize": 10,
                         "axes.grid.axis": "x", "figure.facecolor": "white"})
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    ax.axvspan(93.6, 96.4, color=GRID, lw=0, zorder=0)
    ax.axvline(95, color=INK_2, lw=0.8, ls=(0, (2, 2)), zorder=1)
    ax.text(93.2, 2.62, "target 95%", ha="right", va="bottom", fontsize=9, color=INK_2)

    offset = {"naive": 0.12, "clustered CLT": -0.12}
    for row, (_, file, K) in enumerate(SETTINGS):
        y0 = len(SETTINGS) - 1 - row
        for m, _ in METHODS:
            mean, lo, hi = coverage(file, K, m)
            st = METHOD_STYLE[m]
            y = y0 + offset[m]
            ax.plot([lo, hi], [y, y], color=st["color"], lw=1.6, solid_capstyle="round", zorder=2)
            ax.plot(mean, y, marker=st["marker"], ms=7, mew=1.6, color=st["color"],
                    mfc="white" if m == "clustered CLT" else st["color"], ls="none", zorder=3)
            ax.text(lo - 0.8 if m == "naive" else hi + 0.8, y, f"{mean:.0f}%",
                    ha="right" if m == "naive" else "left", va="center", fontsize=9, color=INK_2)

    ax.set_yticks(range(len(SETTINGS)))
    ax.set_yticklabels([s[0] for s in reversed(SETTINGS)])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.55, 2.85)
    ax.set_xlim(50, 100)
    ax.set_xticks([50, 60, 70, 80, 90, 95, 100])
    ax.set_xlabel("How often the 95% error bar contains the true accuracy (%), 200 questions")
    handles = [Line2D([], [], color=METHOD_STYLE[m]["color"], marker=METHOD_STYLE[m]["marker"], ms=7, mew=1.6,
                      mfc="white" if m == "clustered CLT" else METHOD_STYLE[m]["color"], lw=1.6, label=lab)
               for m, lab in METHODS]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.6, 1.0))
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.9))
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=220)
    print(f"wrote {OUT}")
    for label, file, K in SETTINGS:
        print(label.replace("\n", " "), {m: [round(v, 1) for v in coverage(file, K, m)] for m, _ in METHODS})


if __name__ == "__main__":
    main()
