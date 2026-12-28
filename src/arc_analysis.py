"""Second benchmark: do the GSM8K findings hold on ARC-Challenge?

Data: data/raw_arc, 400 ARC-Challenge test questions (shuffle seed 2026), each
answered 5 times at temperature 0.7 by the same four LLMs (src/run_arc.py).
An answer with no readable letter counts as wrong.

The checks are the same ones run on GSM8K, so the two can be compared directly:

  summary   accuracy, clustered 95% CI, variance split and ICC per LLM,
            paired gaps for the GSM8K pairs plus Llama - Gemma
  coverage  every interval method on real answers: draw n of the 400
            questions with replacement, keep 1 random run or all 5, and count
            how often the interval holds the full-set value (as real_coverage.py)
  power     estimate the two variances on the first 200 questions only, then
            check the predicted power on the other 200, which the estimate
            never saw; also check the GSM8K defaults in power.py on ARC
  bayes     fit the default-prior Bambi model and the weak-prior PyMC model
            (+ Bayesian bootstrap) to all 400 x 5 answers; compare the
            population estimate with the observed accuracy

Usage (from the repo root):
    python src/arc_analysis.py summary    # seconds
    python src/arc_analysis.py coverage   # a few minutes on 8 cores
    python src/arc_analysis.py power      # about a minute
    python src/arc_analysis.py bayes      # about 10-20 minutes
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
from real_coverage import FILES, draw  # noqa: E402
from simulate import MODELS, ONE, PAIRS, TWO  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw_arc"
PROC = ROOT / "data" / "processed"
RUNS = 5
NS = [25, 50, 100, 200, 400]
KS = [1, RUNS]
SUMMARY_PAIRS = PAIRS + [("llama3.2", "gemma2:2b")]
HALF = 200  # questions 0-199 estimate the variances, 200-399 test the prediction


def load_arc():
    """dict model -> (400 x 5) 0/1 matrix, rows in question_id order (same for all models)."""
    X = {}
    for m, f in FILES.items():
        d = pd.read_csv(RAW / f"{f}_T0.7.csv")
        X[m] = d.pivot(index="question_id", columns="run", values="correct").sort_index().to_numpy(float)
    return X


# ---------- summary ----------

def run_summary():
    X = load_arc()
    rows = []
    for m in MODELS:
        x = X[m]
        lo, hi = S.clustered_ci(x)
        vc = S.variance_components(x)
        q = x.mean(axis=1)
        rows.append({"what": m, "estimate": 100 * x.mean(), "low": 100 * lo, "high": 100 * hi,
                     "sigma2_q": vc["sigma2_q"], "sigma2_r": vc["sigma2_r"], "icc": vc["icc"],
                     "all runs right": 100 * (q == 1).mean(), "all runs wrong": 100 * (q == 0).mean()})
    for a, b in SUMMARY_PAIRS:
        lo, hi = S.paired_diff_ci(X[a], X[b])
        ulo, uhi = S.unpaired_diff_ci(X[a], X[b])
        dv = S.diff_variance_components(X[a], X[b])
        rows.append({"what": f"{a} - {b}", "estimate": 100 * (X[a].mean() - X[b].mean()),
                     "low": 100 * lo, "high": 100 * hi, "unpaired low": 100 * ulo, "unpaired high": 100 * uhi,
                     "sigma2_q": dv["sigma2_q"], "sigma2_r": dv["sigma2_r"]})
    out = pd.DataFrame(rows)
    PROC.mkdir(parents=True, exist_ok=True)
    out.to_csv(PROC / "arc_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(out.round(3).to_string(index=False))


# ---------- coverage on real answers ----------

def _coverage_setting(args):
    n, K, R, seed = args
    X = load_arc()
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
    jobs = [(n, K, R, 700 * i + 17) for i, (n, K) in enumerate((n, K) for n in NS for K in KS)]
    t = time.time()
    with Pool(min(len(jobs), 8)) as pool:
        res = pool.map(_coverage_setting, jobs)
    cols = ["target", "what", "method", "n", "K", "rep", "low", "high", "truth"]
    df = pd.DataFrame([row for r in res for row in r], columns=cols)
    df["covered"] = (df.low <= df.truth) & (df.truth <= df.high)
    df["width"] = df.high - df.low
    df.to_parquet(PROC / "arc_coverage.parquet")
    print(f"done in {time.time() - t:.0f}s, {len(df)} intervals")
    tab = df.groupby(["target", "method", "n", "K"]).covered.mean().mul(100).unstack(["n"]).round(1)
    print(tab.to_string())


# ---------- power on held-out questions ----------

POWER_PAIR = ("gemma2:2b", "qwen2.5:1.5b")  # on ARC Gemma is ahead
POWER_NS = [50, 100, 200, 400]


def run_power(R=4000, seed=31):
    X = load_arc()
    a, b = POWER_PAIR
    est = S.diff_variance_components(X[a][:HALF], X[b][:HALF])
    held = np.arange(HALF, X[a].shape[0])
    Xh = {a: X[a][held], b: X[b][held]}
    gap = Xh[a].mean() - Xh[b].mean()
    own = S.diff_variance_components(Xh[a], Xh[b])
    rng = np.random.default_rng(seed)
    rows = []
    for K in KS:
        for n in POWER_NS:
            hits = 0
            for _ in range(R):
                E = draw(Xh, n, K, rng)
                lo, hi = S.paired_diff_ci(E[a], E[b])
                hits += (lo > 0) or (hi < 0)
            rows.append({
                "n": n, "K": K, "observed power": hits / R,
                "predicted (first-half variances)": PW.power_of(n, gap, est["sigma2_q"], est["sigma2_r"], K),
                "predicted (GSM8K defaults)": PW.power_of(n, gap, runs=K),
            })
    out = pd.DataFrame(rows)
    out.to_csv(PROC / "arc_power.csv", index=False)
    pd.Series({"held_out_gap": gap, "sigma2_q": est["sigma2_q"], "sigma2_r": est["sigma2_r"],
               "held_sigma2_q": own["sigma2_q"], "held_sigma2_r": own["sigma2_r"],
               "gsm8k_sigma2_q": PW.DEFAULT_SIGMA2_Q, "gsm8k_sigma2_r": PW.DEFAULT_SIGMA2_R}).to_csv(PROC / "arc_power_meta.csv")
    print(f"held-out gap {100 * gap:.2f} pts; first-half sigma2_q {est['sigma2_q']:.3f}, sigma2_r {est['sigma2_r']:.3f}; "
          f"held-out {own['sigma2_q']:.3f}, {own['sigma2_r']:.3f}")
    print(out.round(3).to_string(index=False))
    for K in (1, RUNS):
        print(f"questions for a 3-pt gap, K={K}: ARC {PW.questions_needed(0.03, est['sigma2_q'], est['sigma2_r'], K)}, "
              f"GSM8K {PW.questions_needed(0.03, runs=K)}")


# ---------- Bayes on the real ARC answers ----------

def _bambi_all(k, K, seed):
    import bambi as bmb
    from bayes_fix import SAMPLER

    n = k.shape[1]
    agg = pd.concat([pd.DataFrame({"model": m, "question": [str(i) for i in range(n)], "k": k[j], "n": K})
                     for j, m in enumerate(MODELS)], ignore_index=True)
    bm = bmb.Model("p(k, n) ~ 0 + model + (1|question) + (1|model:question)", agg, family="binomial")
    idata = bm.fit(**SAMPLER, cores=1, random_seed=seed, progressbar=False)
    post = idata.posterior.stack(s=("chain", "draw"))
    mdim = [d for d in post["model"].dims if d != "s"][0]
    stored = [str(v) for v in post["model"][mdim].values]
    alpha = post["model"].values[[stored.index(m) for m in MODELS]].T  # (S, 4)
    return idata, alpha, post["1|question_sigma"].values, post["1|model:question_sigma"].values


def run_bayes():
    from bayes_fix import _quad, _quiet, bayes_bootstrap, fit, max_rhat, population

    _quiet()
    X = load_arc()
    k = np.stack([X[m].sum(axis=1) for m in MODELS]).astype(int)
    obs = {m: X[m].mean() for m in MODELS}
    rng = np.random.default_rng(7)
    pops, diag = {}, {}

    t = time.time()
    idata_b, alpha, sq, smq = _bambi_all(k, RUNS, seed=11)
    pops["Bambi, default priors"] = _quad(alpha, sq, smq)
    diag["Bambi, default priors"] = (max_rhat(idata_b), int(idata_b.sample_stats.diverging.sum()))
    print(f"bambi: {time.time() - t:.0f}s", flush=True)

    t = time.time()
    idata = fit(k, RUNS, "normal", seed=13)
    pops["weak priors"] = population(idata, "normal")
    pops["weak priors + Bayesian bootstrap"] = bayes_bootstrap(idata, rng)
    d = (max_rhat(idata), int(idata.sample_stats.diverging.sum()))
    diag["weak priors"] = diag["weak priors + Bayesian bootstrap"] = d
    print(f"weak priors: {time.time() - t:.0f}s", flush=True)

    rows = []
    for name, pop in pops.items():
        for j, m in enumerate(MODELS):
            lo, hi = np.quantile(pop[:, j], [0.025, 0.975])
            rows.append({"fit": name, "what": m, "observed": 100 * obs[m], "population": 100 * pop[:, j].mean(),
                         "low": 100 * lo, "high": 100 * hi, "max rhat": diag[name][0], "divergences": diag[name][1]})
        for a, b in SUMMARY_PAIRS:
            ia, ib = MODELS.index(a), MODELS.index(b)
            g = pop[:, ia] - pop[:, ib]
            lo, hi = np.quantile(g, [0.025, 0.975])
            rows.append({"fit": name, "what": f"{a} - {b}", "observed": 100 * (obs[a] - obs[b]),
                         "population": 100 * g.mean(), "low": 100 * lo, "high": 100 * hi,
                         "P(A > B)": (g > 0).mean(), "max rhat": diag[name][0], "divergences": diag[name][1]})
    out = pd.DataFrame(rows)
    out.to_csv(PROC / "arc_bayes.csv", index=False)
    pd.set_option("display.width", 220)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    {"summary": run_summary, "coverage": run_coverage, "power": run_power, "bayes": run_bayes}.get(
        what, lambda: print(__doc__))()
