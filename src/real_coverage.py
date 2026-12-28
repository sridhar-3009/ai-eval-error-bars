"""Coverage and power checked on real answers, with no fitted model in between.

The simulation in simulate.py builds its population from a fitted model. Here
the population is the real full GSM8K test set instead: 1,319 questions, each
answered 3 times by every LLM (data/raw_full). A simulated eval

  1. draws n questions with replacement from the 1,319 (same questions for every LLM),
  2. keeps K of each question's 3 real answers (K = 1: one run picked at random;
     K = 3: all three),
  3. computes every interval method on these real 0/1 answers.

Sampling with replacement means the true value is exactly the full-set mean
(for one model) or the full-set paired gap (for two), so coverage can be
counted without any modelling assumption about how hard questions are.

Power check: the power tool (power.py) predicts power from the pilot's two
variances (200 questions x 10 runs). Here we test that prediction on fresh
data: questions 200-1318 only, which the pilot never saw.

Usage (from the repo root):
    python src/real_coverage.py coverage   # a few minutes on 8 cores
    python src/real_coverage.py power      # under a minute
"""

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import power as PW  # noqa: E402
import stats as S  # noqa: E402
from simulate import MODELS, ONE, PAIRS, TWO  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "data" / "raw_full"
PROC = ROOT / "data" / "processed"
FILES = {"qwen2.5:1.5b": "qwen2.5-1.5b", "gemma2:2b": "gemma2-2b", "llama3.2": "llama3.2", "qwen2.5:7b": "qwen2.5-7b"}
NS = [25, 50, 100, 200, 400]
KS = [1, 3]
PILOT_QIDS = 200  # question_id < 200 were the 200-question pilot


def load_full():
    """dict model -> (1319 x 3) 0/1 matrix, rows in question_id order (same for all models)."""
    X = {}
    for m, f in FILES.items():
        d = pd.read_csv(FULL / f"{f}_T0.7.csv")
        X[m] = d.pivot(index="question_id", columns="run", values="correct").sort_index().to_numpy(float)
    return X


def draw(X, n, K, rng, rows=None):
    """One eval on real answers: n questions with replacement, K runs each (1 or all)."""
    first = next(iter(X.values()))
    rows = np.arange(first.shape[0]) if rows is None else rows
    qi = rng.choice(rows, n, replace=True)
    if K == first.shape[1]:
        return {m: x[qi] for m, x in X.items()}
    assert K == 1, "K must be 1 or the number of stored runs"
    # K = 1: an independent random run for every drawn question and every model
    return {m: x[qi, rng.integers(0, x.shape[1], n)][:, None] for m, x in X.items()}


# ---------- coverage ----------

def _coverage_setting(args):
    n, K, R, seed = args
    X = load_full()
    truth = {m: x.mean() for m, x in X.items()}
    rng = np.random.default_rng(seed)
    out = []
    for rep in range(R):
        E = draw(X, n, K, rng)
        for m in MODELS:
            for name, f in ONE.items():
                lo, hi = f(E[m], rng)
                out.append(("accuracy", m, name, n, K, rep, lo, hi, truth[m]))
        for a, b in PAIRS:
            for name, f in TWO.items():
                lo, hi = f(E[a], E[b], rng)
                out.append(("gap", f"{a} - {b}", name, n, K, rep, lo, hi, truth[a] - truth[b]))
    return out


def run_coverage(R=2000):
    jobs = [(n, K, R, 500 * i + 13) for i, (n, K) in enumerate((n, K) for n in NS for K in KS)]
    t = time.time()
    with Pool(min(len(jobs), 8)) as pool:
        res = pool.map(_coverage_setting, jobs)
    cols = ["target", "what", "method", "n", "K", "rep", "low", "high", "truth"]
    df = pd.DataFrame([row for r in res for row in r], columns=cols)
    df["covered"] = (df.low <= df.truth) & (df.truth <= df.high)
    df["width"] = df.high - df.low
    PROC.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROC / "real_coverage.parquet")
    print(f"done in {time.time() - t:.0f}s, {len(df)} intervals")


# ---------- power on fresh questions ----------

POWER_PAIR = ("qwen2.5:1.5b", "gemma2:2b")
POWER_NS = [50, 100, 200, 400, 800]


def run_power(R=4000, seed=29):
    X = load_full()
    a, b = POWER_PAIR
    fresh = np.arange(PILOT_QIDS, X[a].shape[0])
    Xf = {a: X[a][fresh], b: X[b][fresh]}
    true_gap = Xf[a].mean() - Xf[b].mean()
    own = S.diff_variance_components(Xf[a], Xf[b])  # the fresh pool's own variances
    rng = np.random.default_rng(seed)
    rows = []
    for K in KS:
        for n in POWER_NS:
            hits = 0
            for _ in range(R):
                E = draw(Xf, n, K, rng)
                lo, hi = S.paired_diff_ci(E[a], E[b])
                hits += (lo > 0) or (hi < 0)
            rows.append({
                "n": n, "K": K, "observed power": hits / R,
                "predicted (pilot variances)": PW.power_of(n, true_gap, runs=K),
                "predicted (fresh-pool variances)": PW.power_of(n, true_gap, own["sigma2_q"], own["sigma2_r"], K),
            })
    out = pd.DataFrame(rows)
    out.attrs = {"true_gap": true_gap, **own}
    out.to_csv(PROC / "real_power.csv", index=False)
    pd.Series({"true_gap": true_gap, "sigma2_q": own["sigma2_q"], "sigma2_r": own["sigma2_r"],
               "pilot_sigma2_q": PW.DEFAULT_SIGMA2_Q, "pilot_sigma2_r": PW.DEFAULT_SIGMA2_R}).to_csv(PROC / "real_power_meta.csv")
    print(f"fresh-pool gap {100 * true_gap:.2f} pts, sigma2_q {own['sigma2_q']:.3f}, sigma2_r {own['sigma2_r']:.3f}")
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "coverage":
        run_coverage()
    elif what == "power":
        run_power()
    else:
        print(__doc__)
