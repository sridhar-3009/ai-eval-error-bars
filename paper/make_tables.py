"""Build every table in the paper from the data, and print the numbers quoted in the text.

    python paper/make_tables.py

Writes paper/tables/*.tex. Re-run after any change to the data or simulations,
so the paper never disagrees with the results.
"""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import power  # noqa: E402
import stats as S  # noqa: E402
from plot_style import LABEL, MODELS  # noqa: E402

OUT = ROOT / "paper" / "tables"
OUT.mkdir(exist_ok=True)
df = pd.concat([pd.read_csv(f) for f in sorted((ROOT / "data" / "raw").glob("*.csv"))], ignore_index=True)
X = {m: S.matrix(df, m, 0.7) for m in MODELS}
X0 = {m: S.matrix(df, m, 0.0) for m in MODELS}
pct = lambda v: 100 * v  # noqa: E731


def write(name, body):
    (OUT / f"{name}.tex").write_text(body)
    print(f"--- {name}.tex\n{body}")


# ---------- Table 1: the data ----------
rows = []
for m in MODELS:
    x = X[m]
    lo, hi = S.clustered_ci(x)
    runs = x.mean(axis=0)
    k = x.sum(axis=1)
    vc = S.variance_components(x)
    nse = np.sqrt(x.mean() * (1 - x.mean()) / x.size)
    rows.append(
        f"{LABEL[m]} & {pct(x.mean()):.1f} [{pct(lo):.1f}, {pct(hi):.1f}] & {pct(runs.min()):.1f}--{pct(runs.max()):.1f}"
        f" & {pct(X0[m].mean()):.1f} & {int(((k > 0) & (k < x.shape[1])).sum())}"
        f" & {vc['icc']:.2f} & {S.clustered_se(x) / nse:.1f} \\\\"
    )
write("tab_data", "\n".join(rows) + "\n")

# ---------- Table 2: coverage summary ----------
f = pd.read_parquet(ROOT / "data" / "processed" / "sim_frequentist.parquet")
b = pd.read_parquet(ROOT / "data" / "processed" / "sim_bayes.parquet")
cov = pd.concat([f, b]).groupby(["target", "method", "what", "n", "K"]).covered.mean().mul(100).reset_index()
settings = [(50, 1), (50, 10), (200, 1), (200, 10)]


def cell(target, method, n, K):
    c = cov[(cov.target == target) & (cov.method == method) & (cov.n == n) & (cov.K == K)].covered
    if c.empty:
        return "--"
    return f"{c.min():.0f}" if round(c.min()) == round(c.max()) else f"{c.min():.0f}--{c.max():.0f}"


acc_methods = ["naive", "clustered CLT", "Wilson (effective n)", "bootstrap (questions)", "bootstrap (two-stage)", "hierarchical Bayes"]
gap_methods = ["unpaired", "paired CLT", "paired bootstrap (questions)", "paired bootstrap (two-stage)", "hierarchical Bayes"]
lines = ["\\multicolumn{5}{l}{\\textit{Accuracy of one model}} \\\\"]
for mth in acc_methods:
    lines.append(f"\\quad {mth} & " + " & ".join(cell("accuracy", mth, n, K) for n, K in settings) + " \\\\")
lines.append("\\midrule\n\\multicolumn{5}{l}{\\textit{Gap between two models}} \\\\")
for mth in gap_methods:
    lines.append(f"\\quad {mth} & " + " & ".join(cell("gap", mth, n, K) for n, K in settings) + " \\\\")
write("tab_coverage", "\n".join(lines) + "\n")

# ---------- Table 3: power ----------
d = S.diff_variance_components(X["qwen2.5:1.5b"], X["gemma2:2b"])
s2q, s2r = d["sigma2_q"], d["sigma2_r"]
lines = []
for g in [2, 3, 5, 10]:
    gap = g / 100
    ns = [power.questions_needed(gap, s2q, s2r, runs=K) for K in (1, 3, 10)]
    floor = int(np.ceil((1.959964 + 0.841621) ** 2 * s2q / gap**2))
    lines.append(f"{g} & " + " & ".join(f"{v:,}" for v in ns) + f" & {floor:,} \\\\")
write("tab_power", "\n".join(lines) + "\n")

# ---------- numbers quoted in the text ----------
print("\n=== text numbers ===")
print(f"Qwen1.5-Gemma: sigma2_q={s2q:.4f} sigma2_r={s2r:.4f} gap={pct(d['gap']):.2f}")
for K in (1, 3, 10):
    print(f"  detectable gap at n=200, K={K}: {pct(power.smallest_detectable_gap(200, s2q, s2r, runs=K)):.1f} pts")
print(f"  power, 2000 answers as 1x2000: {power.power_of(2000, 0.03, s2q, s2r, runs=1):.2f};"
      f" 10x200: {power.power_of(200, 0.03, s2q, s2r, runs=10):.2f}")
for a, c in combinations(MODELS, 2):
    xa, xb = X[a], X[c]
    up = S.unpaired_diff_ci(xa, xb)
    pr = S.paired_diff_ci(xa, xb)
    print(f"  {a} - {c}: gap {pct(xa.mean() - xb.mean()):.1f}, paired [{pct(pr[0]):.1f}, {pct(pr[1]):.1f}],"
          f" width paired/unpaired {(pr[1] - pr[0]) / (up[1] - up[0]):.2f}")
w = f[f.target == "gap"].groupby(["method", "K"]).width.mean().unstack()
print("  gap width vs paired CLT (%):\n", (100 * (w / w.loc["paired CLT"] - 1)).round(0))
print("  T=0 flipping questions:", {m: int(((X0[m].sum(1) > 0) & (X0[m].sum(1) < X0[m].shape[1])).sum()) for m in MODELS})
print("  Bayes max-rhat median by setting:", b.groupby(["n", "K"]).rhat.median().round(3).to_dict(),
      "share >1.05:", round((b.rhat > 1.05).mean(), 3))
