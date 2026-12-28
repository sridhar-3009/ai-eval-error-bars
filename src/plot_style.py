"""One house style for every figure in the project, matched to the paper.

Import this at the top of every notebook:

    from plot_style import MODELS, COLOR, LABEL, apply_style, save

so each model always has the same colour, name and order, and every figure
is saved the same way (PDF for the paper, PNG for the README).

Style choices, so the figures sit naturally in a LaTeX paper:
- Times-like serif text and STIX maths, matching the ICLR template's body font.
- Okabe-Ito colours: the standard colour-blind-safe palette in science.
- Thin lines, plain markers, light y-grid only, no top/right axes.
"""

from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper" / "figures"

# Fixed order (by size) and fixed colours. Never re-order or re-colour per figure.
MODELS = ["qwen2.5:1.5b", "gemma2:2b", "llama3.2", "qwen2.5:7b"]
LABEL = {
    "qwen2.5:1.5b": "Qwen 2.5 1.5B",
    "gemma2:2b": "Gemma 2 2B",
    "llama3.2": "Llama 3.2 3B",
    "qwen2.5:7b": "Qwen 2.5 7B",
}
COLOR = {  # Okabe-Ito
    "qwen2.5:1.5b": "#0072B2",  # blue
    "gemma2:2b": "#D55E00",     # vermillion
    "llama3.2": "#009E73",      # bluish green
    "qwen2.5:7b": "#E69F00",    # orange
}
MARKER = {"qwen2.5:1.5b": "o", "gemma2:2b": "s", "llama3.2": "^", "qwen2.5:7b": "D"}

# Interval methods: colour plus line style plus marker, so they read in greyscale too.
METHOD_STYLE = {
    "naive":                  dict(color="#999999", ls=(0, (4, 2)), marker="x"),
    "clustered CLT":          dict(color="#000000", ls="-", marker="o"),
    "Wilson (effective n)":   dict(color="#CC79A7", ls="-", marker="s"),
    "bootstrap (questions)":  dict(color="#56B4E9", ls="-", marker="^"),
    "bootstrap (two-stage)":  dict(color="#666666", ls=(0, (1, 1.5)), marker="v"),
    "hierarchical Bayes":     dict(color="#009E73", ls="-", marker="D"),
    "unpaired":               dict(color="#999999", ls=(0, (4, 2)), marker="x"),
    "paired CLT":             dict(color="#000000", ls="-", marker="o"),
    "paired bootstrap (questions)": dict(color="#56B4E9", ls="-", marker="^"),
    "paired bootstrap (two-stage)": dict(color="#666666", ls=(0, (1, 1.5)), marker="v"),
    # Bayesian variants (notebook 07): all Bayes green, told apart by marker.
    # The original model keeps the open diamond above; the others are filled.
    "Bayes, normal (long chains)": dict(color="#009E73", ls="-", marker="D", filled=True),
    "Bayes, Student-t": dict(color="#009E73", ls="-", marker="P", filled=True),
    "Bayes, Bayesian bootstrap": dict(color="#009E73", ls="-", marker="*", filled=True),
}

INK = "#000000"
INK_2 = "#444444"
GRID = "#e5e5e5"

# Figure widths in inches for a two-column paper (ICLR is single-column at 5.5 in).
COL = 3.3
FULL = 5.5


def apply_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "axes.titleweight": "normal",
        "legend.frameon": False,
        "legend.handlelength": 1.8,
        "lines.linewidth": 1.2,
        "lines.markersize": 4,
        "errorbar.capsize": 2,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        # Save at exactly the size asked for (COL or FULL wide), never cropped,
        # so \includegraphics needs no scaling and all text prints at 7.5-9 pt.
        "savefig.bbox": None,
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.h_pad": 0.03,
        "figure.constrained_layout.w_pad": 0.03,
        "pdf.fonttype": 42,  # embed real text, so the paper's PDF stays searchable
    })


def save(fig, name):
    """Save as paper/figures/<name>.pdf and .png."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.pdf")
    fig.savefig(FIG_DIR / f"{name}.png")
