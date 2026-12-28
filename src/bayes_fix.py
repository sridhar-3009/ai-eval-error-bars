"""Can the hierarchical Bayesian model be fixed?

The normal-effects GLMM under-covers one model's population accuracy (88-93%,
notebook 04) because real question difficulty is skewed. This script tests
three repairs against the original, on the same simulated evals as
simulate.py, plus a check on the real 200 x 10 data.

Model, for LLM m on question i with K runs:

    k_mi ~ Binomial(K, p_mi),   logit p_mi = alpha_m + sigma_u * z_i + sigma_v * e_mi,
    e_mi ~ N(0, 1)

and the question effect z_i is

    normal       z_i ~ N(0, 1)                         (the original model)
    student_t    z_i ~ t_nu(0, 1),  nu ~ Gamma(2, 0.1)  (heavy tails)
    skew_normal  z_i ~ SkewNormal(0, 1, a), a ~ N(0, 4) (a lopsided distribution)

Priors: alpha_m ~ N(0, 2.5), sigma_u, sigma_v ~ HalfNormal(2.5). Every z and e
is non-centred, and the t is written as a normal scale mixture so NUTS
samples it well.

Population accuracy is E[logit^-1(alpha_m + sigma_u z + sigma_v e)] over the
fitted distribution of z and e, computed per posterior draw on a fixed grid
of quantiles (no Monte Carlo noise).

A fourth estimate needs no new model: the "Bayesian bootstrap" (Rubin 1981)
keeps the normal model's per-question pass rates p_mi and averages them over
the questions with Dirichlet(1, ..., 1) weights, a fresh set per posterior
draw and the same for both LLMs. The population step then assumes nothing
about the shape of the difficulty distribution.

Usage (from the repo root):
    python src/bayes_fix.py real     # fit all variants to the real data, about 5 minutes
    python src/bayes_fix.py sim      # coverage simulation, about an hour on 8 cores
    python src/bayes_fix.py ablation # why the original fit under-covered, about 25 minutes
"""

import logging
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simulate import BAYES_MODELS, MODELS, PROC, ROOT, load_population, simulate  # noqa: E402

VARIANTS = ["normal", "student_t", "skew_normal"]
# skew-normal is left out of the simulation: on the real data it converged worst
# (max R-hat 1.25) and moved the population estimate least (see run_real)
SIM_VARIANTS = ["normal", "student_t"]
LABELS = {
    "normal": "normal effects",
    "student_t": "Student-t effects",
    "skew_normal": "skew-normal effects",
    "bayes_boot": "normal + Bayesian bootstrap",
}
SAMPLER = dict(chains=4, tune=1000, draws=500, target_accept=0.95)

# quantile grids for the population integral
_G1 = (np.arange(1000) + 0.5) / 1000
_G2 = (np.arange(200) + 0.5) / 200
_GV = (np.arange(50) + 0.5) / 50
Q_NORM_1000 = stats.norm.ppf(_G1)
Q_HALF_200 = stats.halfnorm.ppf(_G2)
Q_NORM_50 = stats.norm.ppf(_GV)


def _quiet():
    warnings.filterwarnings("ignore")
    for name in ("pymc", "pytensor", "pymc.sampling.mcmc"):
        logging.getLogger(name).setLevel(logging.ERROR)


def build(k, K, variant):
    """PyMC model for counts k (n_llms x n_questions), each out of K runs."""
    import pymc as pm

    M, n = k.shape
    with pm.Model() as model:
        alpha = pm.Normal("alpha", 0, 2.5, shape=M)
        su = pm.HalfNormal("sigma_u", 2.5)
        sv = pm.HalfNormal("sigma_v", 2.5)
        if variant == "normal":
            z = pm.Normal("z", 0, 1, shape=n)
        elif variant == "student_t":
            nu = pm.Gamma("nu", 2, 0.1)
            lam = pm.Gamma("lam", nu / 2, nu / 2, shape=n)  # t as a normal scale mixture
            z = pm.Deterministic("z", pm.Normal("z_raw", 0, 1, shape=n) / pm.math.sqrt(lam))
        elif variant == "skew_normal":
            a = pm.Normal("skew", 0, 4)
            z = pm.SkewNormal("z", mu=0, sigma=1, alpha=a, shape=n)
        else:
            raise ValueError(variant)
        e = pm.Normal("e", 0, 1, shape=(M, n))
        eta = alpha[:, None] + su * z[None, :] + sv * e
        pm.Binomial("k", n=K, logit_p=eta, observed=k)
    return model


def fit(k, K, variant, seed, log_likelihood=False):
    import pymc as pm

    _quiet()
    with build(k, K, variant):
        idata = pm.sample(**SAMPLER, cores=1, random_seed=seed, progressbar=False,
                          compute_convergence_checks=False,
                          idata_kwargs={"log_likelihood": log_likelihood})
    return idata


def draws(idata, name):
    """Posterior draws with chain and draw flattened into the first axis."""
    v = idata.posterior[name].values
    return v.reshape(-1, *v.shape[2:])


def population(idata, variant):
    """Population accuracy per posterior draw: array (S, n_llms)."""
    alpha = draws(idata, "alpha")  # (S, M)
    su = draws(idata, "sigma_u")[:, None, None]
    sv = draws(idata, "sigma_v")[:, None, None]
    a = alpha[:, :, None]
    if variant == "normal":
        # alpha + N(0, su^2 + sv^2): one-dimensional
        sd = np.sqrt(su**2 + sv**2)
        return expit(a + sd * Q_NORM_1000[None, None, :]).mean(axis=2)
    if variant == "student_t":
        nu = draws(idata, "nu")
        out = np.empty(alpha.shape)
        for s in range(alpha.shape[0]):
            qt = stats.t.ppf(_G2, nu[s])
            eta = alpha[s][:, None, None] + su[s, 0, 0] * qt[None, :, None] + sv[s, 0, 0] * Q_NORM_50[None, None, :]
            out[s] = expit(eta).mean(axis=(1, 2))
        return out
    if variant == "skew_normal":
        # z = delta |Z0| + sqrt(1 - delta^2) Z1; fold the normal part into e.
        # Done in chunks of draws: the full grid is (S, M, 200, 50).
        sk = draws(idata, "skew")
        out = np.empty(alpha.shape)
        for c in range(0, alpha.shape[0], 100):
            sl = slice(c, c + 100)
            delta = (sk[sl] / np.sqrt(1 + sk[sl] ** 2))[:, None, None, None]
            u = su[sl][..., None]
            sd = np.sqrt(u**2 * (1 - delta**2) + sv[sl][..., None] ** 2)
            eta = (a[sl][..., None] + u * delta * Q_HALF_200[None, None, :, None]
                   + sd * Q_NORM_50[None, None, None, :])
            out[sl] = expit(eta).mean(axis=(2, 3))
        return out
    raise ValueError(variant)


def per_question(idata):
    """Per-question pass rates p_mi per posterior draw: (S, M, n)."""
    alpha = draws(idata, "alpha")
    z = draws(idata, "z")
    e = draws(idata, "e")
    su = draws(idata, "sigma_u")
    sv = draws(idata, "sigma_v")
    return expit(alpha[:, :, None] + su[:, None, None] * z[:, None, :] + sv[:, None, None] * e)


def bayes_bootstrap(idata, rng):
    """Population accuracy by Dirichlet-weighting the fitted per-question rates: (S, M)."""
    p = per_question(idata)
    w = rng.dirichlet(np.ones(p.shape[2]), size=p.shape[0])  # same weights for every LLM
    return np.einsum("smn,sn->sm", p, w)


def max_rhat(idata):
    import arviz as az

    r = az.rhat(idata)
    # one variable at a time: to_array() would broadcast all dims together
    return float(max(r[v].max() for v in r.data_vars))


# ---------- real data ----------

def run_real():
    import arviz as az

    df = pd.concat([pd.read_csv(f) for f in sorted((ROOT / "data" / "raw").glob("*T0.7.csv"))])
    k = np.stack([df[df.model == m].groupby("question_id").correct.sum().sort_index().to_numpy() for m in MODELS])
    K = 10
    obs = k.sum(axis=1) / (K * k.shape[1])
    rng = np.random.default_rng(5)
    rows, loos = [], {}
    for v in VARIANTS:
        t = time.time()
        idata = fit(k, K, v, seed=3, log_likelihood=True)
        print(f"  {v}: sampled in {time.time() - t:.0f}s", flush=True)
        pops = {v: population(idata, v)}
        if v == "normal":
            pops["bayes_boot"] = bayes_bootstrap(idata, rng)
        # posterior predictive: questions solved on 9 or 10 of the 10 runs
        p = per_question(idata)
        these = p.mean(axis=2)
        rep = rng.binomial(K, p)
        hi_obs = (k >= 9).sum(axis=1)
        hi_rep = (rep >= 9).sum(axis=2)
        loos[v] = az.loo(idata)
        extra = ""
        if v == "student_t":
            extra = f"nu median {np.median(draws(idata, 'nu')):.1f}"
        if v == "skew_normal":
            sk = draws(idata, "skew")
            extra = f"skew a median {np.median(sk):.2f} [{np.quantile(sk, .05):.2f}, {np.quantile(sk, .95):.2f}]"
        rh = max_rhat(idata)
        for name, pop in pops.items():
            for j, m in enumerate(MODELS):
                lo, hi = np.quantile(pop[:, j], [0.025, 0.975])
                q5, q95 = np.quantile(hi_rep[:, j], [0.05, 0.95])
                rows.append({"variant": name, "model": m, "observed": 100 * obs[j],
                             "these questions": 100 * these[:, j].mean(),
                             "population": 100 * pop[:, j].mean(), "pop low": 100 * lo, "pop high": 100 * hi,
                             "solved 9-10/10 obs": hi_obs[j], "rep 5%": q5, "rep 95%": q95,
                             "max rhat": rh, "divergences": int(idata.sample_stats.diverging.sum())})
        print(f"{v}: {time.time() - t:.0f}s, elpd_loo {loos[v].elpd_loo:.1f} (se {loos[v].se:.1f}) {extra}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(PROC / "bayes_fix_real.csv", index=False)
    cmp = az.compare(loos)
    cmp.to_csv(PROC / "bayes_fix_loo.csv")
    pd.set_option("display.width", 220)
    print(out.round(2).to_string(index=False))
    print(cmp)


# ---------- coverage simulation (same evals as simulate.run_bayes) ----------

SETTINGS = ((50, 1), (50, 10), (200, 1), (200, 10))


def _one(args):
    n, K, rep, seed = args
    _quiet()
    P = load_population()
    truth = dict(zip(MODELS, P.mean(axis=0)))
    rng = np.random.default_rng(seed)
    X = simulate(P, n, K, rng)  # identical draw to simulate._bayes_one with this seed
    k = np.stack([X[m].sum(axis=1) for m in BAYES_MODELS]).astype(int)
    out = []
    brng = np.random.default_rng(seed + 7)
    for v in SIM_VARIANTS:
        t = time.time()
        idata = fit(k, K, v, seed=seed)
        rh = max_rhat(idata)
        div = int(idata.sample_stats.diverging.sum())
        pops = {v: population(idata, v)}
        if v == "normal":
            pops["bayes_boot"] = bayes_bootstrap(idata, brng)
        secs = time.time() - t
        for name, pop in pops.items():
            for j, m in enumerate(BAYES_MODELS):
                lo, hi = np.quantile(pop[:, j], [0.025, 0.975])
                out.append(("accuracy", m, name, n, K, rep, lo, hi, truth[m], rh, div, secs))
            d = pop[:, 0] - pop[:, 1]
            lo, hi = np.quantile(d, [0.025, 0.975])
            out.append(("gap", f"{BAYES_MODELS[0]} - {BAYES_MODELS[1]}", name, n, K, rep, lo, hi,
                        truth[BAYES_MODELS[0]] - truth[BAYES_MODELS[1]], rh, div, secs))
    return out


def run_sim(R=200, workers=8):
    jobs = [(n, K, rep, 50_000 + 1000 * i + rep) for i, (n, K) in enumerate(SETTINGS) for rep in range(R)]
    t = time.time()
    rows = []
    with Pool(workers) as pool:
        for j, r in enumerate(pool.imap_unordered(_one, jobs, chunksize=2)):
            rows.extend(r)
            if (j + 1) % 40 == 0:
                print(f"{j + 1}/{len(jobs)} evals, {time.time() - t:.0f}s", flush=True)
    cols = ["target", "what", "method", "n", "K", "rep", "low", "high", "truth", "rhat", "divergences", "seconds"]
    df = pd.DataFrame(rows, columns=cols)
    df["covered"] = (df.low <= df.truth) & (df.truth <= df.high)
    df["width"] = df.high - df.low
    df.to_parquet(PROC / "sim_bayes_fix.parquet")
    print(f"done in {time.time() - t:.0f}s, {len(df)} intervals")


# ---------- ablation: why did the original Bambi fit under-cover? ----------
# The original (simulate._bayes_one) differs from the "normal" variant here in
# three ways: Bambi's default priors, short chains (2 x 500 after 500 tuning)
# and a Monte Carlo population integral with 2,000 draws shared by all
# posterior draws. Each fit below changes one of these, on the same evals.

SHORT = dict(chains=2, tune=500, draws=500, target_accept=0.95)
ABL_SETTINGS = ((50, 10), (200, 10))


def _bambi_fit(k, K, seed, sampler):
    import bambi as bmb

    n = k.shape[1]
    agg = pd.concat([pd.DataFrame({"model": m, "question": [str(i) for i in range(n)], "k": k[j], "n": K})
                     for j, m in enumerate(BAYES_MODELS)], ignore_index=True)
    bm = bmb.Model("p(k, n) ~ 0 + model + (1|question) + (1|model:question)", agg, family="binomial")
    idata = bm.fit(**sampler, cores=1, random_seed=seed, progressbar=False)
    post = idata.posterior.stack(s=("chain", "draw"))
    mdim = [d for d in post["model"].dims if d != "s"][0]
    stored = [str(v) for v in post["model"][mdim].values]
    alpha = post["model"].values[[stored.index(m) for m in BAYES_MODELS]].T  # (S, 2)
    return idata, alpha, post["1|question_sigma"].values, post["1|model:question_sigma"].values


def _quad(alpha, sq, smq):
    sd = np.sqrt(sq**2 + smq**2)[:, None, None]
    return expit(alpha[:, :, None] + sd * Q_NORM_1000[None, None, :]).mean(axis=2)


def _ablation_one(args):
    n, K, rep, seed = args
    _quiet()
    import pymc as pm

    P = load_population()
    truth = dict(zip(MODELS, P.mean(axis=0)))
    rng = np.random.default_rng(seed)
    X = simulate(P, n, K, rng)
    k = np.stack([X[m].sum(axis=1) for m in BAYES_MODELS]).astype(int)
    pops = {}
    # Bambi, short chains: the original fit (same seed and settings as simulate._bayes_one)
    idata, alpha, sq, smq = _bambi_fit(k, K, seed, SHORT)
    rh_short = max_rhat(idata)
    zu = rng.standard_normal(2000)  # the original's Monte Carlo draws, same stream
    zv = rng.standard_normal((2, 2000))
    pops["bambi short, MC integral (original)"] = (np.stack(
        [expit(alpha[s][:, None] + sq[s] * zu[None] + smq[s] * zv).mean(axis=1) for s in range(alpha.shape[0])]), rh_short)
    pops["bambi short, exact integral"] = (_quad(alpha, sq, smq), rh_short)
    idata, alpha, sq, smq = _bambi_fit(k, K, seed, SAMPLER)
    pops["bambi long, exact integral"] = (_quad(alpha, sq, smq), max_rhat(idata))
    with build(k, K, "normal"):
        idata = pm.sample(**SHORT, cores=1, random_seed=seed, progressbar=False, compute_convergence_checks=False)
    pops["own priors short, exact integral"] = (population(idata, "normal"), max_rhat(idata))
    out = []
    for name, (pop, rh) in pops.items():
        for j, m in enumerate(BAYES_MODELS):
            lo, hi = np.quantile(pop[:, j], [0.025, 0.975])
            out.append(("accuracy", m, name, n, K, rep, lo, hi, truth[m], rh))
        d = pop[:, 0] - pop[:, 1]
        lo, hi = np.quantile(d, [0.025, 0.975])
        out.append(("gap", f"{BAYES_MODELS[0]} - {BAYES_MODELS[1]}", name, n, K, rep, lo, hi,
                    truth[BAYES_MODELS[0]] - truth[BAYES_MODELS[1]], rh))
    return out


def run_ablation(R=200, workers=8):
    # seeds match simulate.run_bayes: setting index i is the position in its SETTINGS list
    idx = {s: i for i, s in enumerate(SETTINGS)}
    jobs = [(n, K, rep, 50_000 + 1000 * idx[(n, K)] + rep) for (n, K) in ABL_SETTINGS for rep in range(R)]
    t = time.time()
    rows = []
    with Pool(workers) as pool:
        for j, r in enumerate(pool.imap_unordered(_ablation_one, jobs, chunksize=2)):
            rows.extend(r)
            if (j + 1) % 40 == 0:
                print(f"{j + 1}/{len(jobs)} evals, {time.time() - t:.0f}s", flush=True)
    cols = ["target", "what", "method", "n", "K", "rep", "low", "high", "truth", "rhat"]
    df = pd.DataFrame(rows, columns=cols)
    df["covered"] = (df.low <= df.truth) & (df.truth <= df.high)
    df["width"] = df.high - df.low
    df.to_parquet(PROC / "sim_bayes_ablation.parquet")
    print(f"done in {time.time() - t:.0f}s, {len(df)} intervals")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "real":
        run_real()
    elif what == "sim":
        run_sim()
    elif what == "ablation":
        run_ablation()
    elif what == "time1":  # time a single eval of the slowest setting
        t = time.time()
        res = _one((200, 10, 0, 50_000 + 3000))
        print(f"one eval: {time.time() - t:.0f}s")
        for r in res:
            print(r[2], r[0], round(100 * r[6], 1), round(100 * r[7], 1), round(100 * r[8], 1), "rhat", round(r[9], 3), "div", r[10])
    else:
        print(__doc__)
