"""Coverage simulation: which 95% intervals really contain the truth 95% of the time?

The "true" population is built from the real data, not from a textbook
distribution: each LLM's pass rate on each of the 200 real questions, taken
from the hierarchical model fitted to all 10 runs (posterior mean of p_mi).
A simulated eval then

  1. draws n questions with replacement from these 200 (same questions for every LLM),
  2. draws K runs per question: Bernoulli(p_mi),
  3. computes every interval method on the simulated 0/1 data.

Because we built the population, the true accuracy (mean p_mi over the 200)
and the true gaps are known exactly, so coverage can be counted.

Usage (from the repo root):
    python src/simulate.py population      # fit the model, save data/processed/population_p.csv
    python src/simulate.py frequentist     # about 5 minutes on 8 cores
    python src/simulate.py bayes           # about 20-40 minutes
"""

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stats as S  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MODELS = ["qwen2.5:1.5b", "gemma2:2b", "llama3.2", "qwen2.5:7b"]
PAIRS = [("qwen2.5:1.5b", "gemma2:2b"), ("llama3.2", "qwen2.5:1.5b"), ("qwen2.5:7b", "llama3.2")]
NS = [25, 50, 100, 200]
KS = [1, 3, 10]


# ---------- the population ----------

def fit_population():
    import bambi as bmb
    from scipy.special import expit

    df = pd.concat([pd.read_csv(f) for f in sorted((ROOT / "data" / "raw").glob("*T0.7.csv"))])
    agg = df.groupby(["model", "question_id"]).correct.agg(k="sum", n="size").reset_index()
    agg["question"] = agg.question_id.astype(str)
    m = bmb.Model("p(k, n) ~ 0 + model + (1|question) + (1|model:question)", agg, family="binomial")
    idata = m.fit(draws=1000, tune=1000, chains=4, random_seed=11, target_accept=0.95, progressbar=False)
    m.predict(idata, kind="response_params")  # adds the fitted p for every row
    p = idata.posterior["p"].mean(dim=("chain", "draw")).values
    agg["p"] = p
    pop = agg.pivot(index="question_id", columns="model", values="p")[MODELS]
    PROC.mkdir(parents=True, exist_ok=True)
    pop.to_csv(PROC / "population_p.csv")
    print(pop.mean().round(4))
    return pop


def load_population():
    return pd.read_csv(PROC / "population_p.csv", index_col=0)[MODELS].to_numpy()


def simulate(P, n, K, rng):
    """One simulated eval: dict model -> (n x K) 0/1 matrix, same questions for all."""
    qi = rng.integers(0, P.shape[0], n)
    p = P[qi]  # (n, 4)
    draws = rng.random((n, K, len(MODELS))) < p[:, None, :]
    return {m: draws[:, :, j].astype(float) for j, m in enumerate(MODELS)}


# ---------- frequentist methods ----------

ONE = {
    "naive": lambda x, r: S.naive_ci(x),
    "clustered CLT": lambda x, r: S.clustered_ci(x),
    "Wilson (effective n)": lambda x, r: S.wilson_eff_ci(x),
    "bootstrap (questions)": lambda x, r: S.bootstrap_ci(x, B=1000, rng=r),
    "bootstrap (two-stage)": lambda x, r: S.bootstrap_ci(x, B=1000, two_stage=True, rng=r),
}
TWO = {
    "unpaired": lambda a, b, r: S.unpaired_diff_ci(a, b),
    "paired CLT": lambda a, b, r: S.paired_diff_ci(a, b),
    "paired bootstrap (questions)": lambda a, b, r: S.paired_bootstrap_ci(a, b, B=1000, rng=r),
    "paired bootstrap (two-stage)": lambda a, b, r: S.paired_bootstrap_ci(a, b, B=1000, two_stage=True, rng=r),
}


def _freq_setting(args):
    n, K, R, seed = args
    P = load_population()
    truth = dict(zip(MODELS, P.mean(axis=0)))
    rng = np.random.default_rng(seed)
    out = []
    for rep in range(R):
        X = simulate(P, n, K, rng)
        for m in MODELS:
            for name, f in ONE.items():
                lo, hi = f(X[m], rng)
                out.append(("accuracy", m, name, n, K, rep, lo, hi, truth[m]))
        for a, b in PAIRS:
            for name, f in TWO.items():
                lo, hi = f(X[a], X[b], rng)
                out.append(("gap", f"{a} - {b}", name, n, K, rep, lo, hi, truth[a] - truth[b]))
    return out


def run_frequentist(R=1000):
    jobs = [(n, K, R, 1000 * i + 7) for i, (n, K) in enumerate((n, K) for n in NS for K in KS)]
    t = time.time()
    with Pool(min(len(jobs), 8)) as pool:
        res = pool.map(_freq_setting, jobs)
    cols = ["target", "what", "method", "n", "K", "rep", "low", "high", "truth"]
    df = pd.DataFrame([row for r in res for row in r], columns=cols)
    df["covered"] = (df.low <= df.truth) & (df.truth <= df.high)
    df["width"] = df.high - df.low
    df.to_parquet(PROC / "sim_frequentist.parquet")
    print(f"done in {time.time() - t:.0f}s, {len(df)} intervals")


# ---------- Bayesian method (slow: one MCMC fit per simulated eval) ----------

BAYES_MODELS = ["qwen2.5:1.5b", "gemma2:2b"]


def _bayes_one(args):
    n, K, rep, seed = args
    import logging
    import warnings

    import bambi as bmb
    from scipy.special import expit

    warnings.filterwarnings("ignore")
    logging.getLogger("pymc").setLevel(logging.ERROR)
    P = load_population()
    truth = dict(zip(MODELS, P.mean(axis=0)))
    rng = np.random.default_rng(seed)
    X = simulate(P, n, K, rng)
    rows = []
    for m in BAYES_MODELS:
        x = X[m]
        rows.append(pd.DataFrame({"model": m, "question": [str(i) for i in range(n)], "k": x.sum(axis=1), "n": K}))
    agg = pd.concat(rows, ignore_index=True)
    bm = bmb.Model("p(k, n) ~ 0 + model + (1|question) + (1|model:question)", agg, family="binomial")
    idata = bm.fit(draws=500, tune=500, chains=2, cores=1, random_seed=seed, target_accept=0.95, progressbar=False)
    post = idata.posterior.stack(s=("chain", "draw"))
    mdim = [d for d in post["model"].dims if d != "s"][0]
    stored = [str(v) for v in post["model"][mdim].values]
    alpha = post["model"].values[[stored.index(m) for m in BAYES_MODELS]]
    sq = post["1|question_sigma"].values
    smq = post["1|model:question_sigma"].values
    zu = rng.standard_normal(2000)
    zv = rng.standard_normal((2, 2000))
    pop = np.stack([expit(alpha[:, s][:, None] + sq[s] * zu[None] + smq[s] * zv).mean(axis=1) for s in range(alpha.shape[1])], axis=1)
    rhat = float(__import__("arviz").rhat(idata).to_array().max())
    out = []
    for j, m in enumerate(BAYES_MODELS):
        lo, hi = np.quantile(pop[j], [0.025, 0.975])
        out.append(("accuracy", m, "hierarchical Bayes", n, K, rep, lo, hi, truth[m], rhat))
    d = pop[0] - pop[1]
    lo, hi = np.quantile(d, [0.025, 0.975])
    out.append(("gap", f"{BAYES_MODELS[0]} - {BAYES_MODELS[1]}", "hierarchical Bayes", n, K, rep, lo, hi,
                truth[BAYES_MODELS[0]] - truth[BAYES_MODELS[1]], rhat))
    return out


def run_bayes(R=200, settings=((50, 1), (50, 10), (200, 1), (200, 10)), workers=8):
    jobs = [(n, K, rep, 50_000 + 1000 * i + rep) for i, (n, K) in enumerate(settings) for rep in range(R)]
    t = time.time()
    with Pool(workers) as pool:
        res = pool.map(_bayes_one, jobs, chunksize=4)
    cols = ["target", "what", "method", "n", "K", "rep", "low", "high", "truth", "rhat"]
    df = pd.DataFrame([row for r in res for row in r], columns=cols)
    df["covered"] = (df.low <= df.truth) & (df.truth <= df.high)
    df["width"] = df.high - df.low
    df.to_parquet(PROC / "sim_bayes.parquet")
    print(f"done in {time.time() - t:.0f}s, {len(df)} intervals")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "frequentist"
    {"population": fit_population, "frequentist": run_frequentist, "bayes": run_bayes}[what]()
