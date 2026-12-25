"""Error bars for eval scores.

Everything works on a 0/1 matrix `x` with one row per question and one column
per run (shape n x K). For comparisons, `a` and `b` are two such matrices on
the same questions, rows in the same order.

All intervals are 95% by default and returned as (low, high).
"""

import numpy as np
from scipy import stats

Z = stats.norm.ppf(0.975)


# ---------- loading ----------

def matrix(df, model, temperature=0.7):
    """0/1 matrix (questions x runs) for one model from the long data table."""
    d = df[(df.model == model) & (df.temperature == temperature)]
    return d.pivot(index="question_id", columns="run", values="correct").sort_index().to_numpy(float)


# ---------- one model ----------

def naive_ci(x, level=0.95):
    """Treats all n*K answers as independent. Wrong when K > 1; shown for comparison."""
    z = stats.norm.ppf(0.5 + level / 2)
    p = x.mean()
    se = np.sqrt(p * (1 - p) / x.size)
    return p - z * se, p + z * se


def clustered_se(x):
    """SE of the mean when each question (row) is one cluster: SE of the row means."""
    m = x.mean(axis=1)
    return m.std(ddof=1) / np.sqrt(len(m))


def clustered_ci(x, level=0.95):
    """CLT interval using the clustered SE (Miller 2024)."""
    z = stats.norm.ppf(0.5 + level / 2)
    p = x.mean()
    se = clustered_se(x)
    return p - z * se, p + z * se


def wilson(k, n, level=0.95):
    """Wilson score interval for k successes out of n (n may be non-integer)."""
    z = stats.norm.ppf(0.5 + level / 2)
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


def wilson_eff_ci(x, level=0.95):
    """Wilson interval with the clustered 'effective sample size'.

    n_eff = p(1-p) / SE_clustered^2 is how many independent answers the data
    is really worth. With K = 1 this is the ordinary Wilson interval.
    """
    p = x.mean()
    se = clustered_se(x)
    if se == 0:  # every question all-right or all-wrong: fall back to n questions
        n_eff = x.shape[0]
    else:
        n_eff = p * (1 - p) / se**2
    return wilson(p * n_eff, n_eff, level)


def clopper_pearson(k, n, level=0.95):
    """Exact binomial interval (one run only)."""
    a = 1 - level
    lo = stats.beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi


def beta_ci(k, n, level=0.95):
    """Equal-tailed credible interval from Beta(1 + k, 1 + n - k) (uniform prior)."""
    a = 1 - level
    return stats.beta.ppf(a / 2, 1 + k, 1 + n - k), stats.beta.ppf(1 - a / 2, 1 + k, 1 + n - k)


def bootstrap_ci(x, B=2000, two_stage=False, level=0.95, rng=None):
    """Percentile bootstrap.

    two_stage=False: resample questions only (rows, with replacement).
    two_stage=True: resample questions, then runs within each chosen question.
    """
    rng = np.random.default_rng(rng)
    n, K = x.shape
    qi = rng.integers(0, n, size=(B, n))
    if two_stage and K > 1:
        ri = rng.integers(0, K, size=(B, n, K))
        est = x[qi[..., None], ri].mean(axis=(1, 2))
    else:
        est = x.mean(axis=1)[qi].mean(axis=1)
    a = (1 - level) / 2
    return tuple(np.quantile(est, [a, 1 - a]))


# ---------- two models on the same questions ----------

def unpaired_diff_ci(a, b, level=0.95):
    """Gap a - b using two separate clustered SEs (ignores that questions are shared)."""
    z = stats.norm.ppf(0.5 + level / 2)
    d = a.mean() - b.mean()
    se = np.sqrt(clustered_se(a) ** 2 + clustered_se(b) ** 2)
    return d - z * se, d + z * se


def paired_diff_ci(a, b, level=0.95):
    """Gap a - b from per-question differences of the run averages (Miller 2024)."""
    z = stats.norm.ppf(0.5 + level / 2)
    dq = a.mean(axis=1) - b.mean(axis=1)
    se = dq.std(ddof=1) / np.sqrt(len(dq))
    return dq.mean() - z * se, dq.mean() + z * se


def paired_bootstrap_ci(a, b, B=2000, two_stage=False, level=0.95, rng=None):
    """Bootstrap of the gap, resampling the same questions for both models."""
    rng = np.random.default_rng(rng)
    n, K = a.shape
    qi = rng.integers(0, n, size=(B, n))
    if two_stage and K > 1:
        ra = rng.integers(0, K, size=(B, n, K))
        rb = rng.integers(0, b.shape[1], size=(B, n, b.shape[1]))
        est = a[qi[..., None], ra].mean(axis=(1, 2)) - b[qi[..., None], rb].mean(axis=(1, 2))
    else:
        dq = a.mean(axis=1) - b.mean(axis=1)
        est = dq[qi].mean(axis=1)
    al = (1 - level) / 2
    return tuple(np.quantile(est, [al, 1 - al]))


def mcnemar_exact(a_run, b_run):
    """Exact McNemar test on one run of each model (0/1 vectors). Returns (b01, b10, p)."""
    a_run = np.asarray(a_run, int)
    b_run = np.asarray(b_run, int)
    n10 = int(((a_run == 1) & (b_run == 0)).sum())  # a right, b wrong
    n01 = int(((a_run == 0) & (b_run == 1)).sum())
    p = stats.binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 > 0 else 1.0
    return n10, n01, p


# ---------- variance split ----------

def variance_components(x):
    """Split the variance of a single answer into between-question and between-run parts.

    sigma2_r: average within-question variance across runs (unbiased per question).
    sigma2_q: variance of the true per-question pass rates (method of moments).
    Their sum is close to p(1-p), the variance of one 0/1 answer.
    """
    n, K = x.shape
    m = x.mean(axis=1)
    sigma2_r = x.var(axis=1, ddof=1).mean() if K > 1 else np.nan
    sigma2_q = m.var(ddof=1) - sigma2_r / K
    return {"sigma2_q": sigma2_q, "sigma2_r": sigma2_r, "icc": sigma2_q / (sigma2_q + sigma2_r)}


def diff_variance_components(a, b):
    """Same split for the paired difference a - b (used by the power analysis)."""
    K = a.shape[1]
    dq = a.mean(axis=1) - b.mean(axis=1)
    sigma2_r = a.var(axis=1, ddof=1).mean() + b.var(axis=1, ddof=1).mean()
    sigma2_q = dq.var(ddof=1) - sigma2_r / K
    return {"sigma2_q": sigma2_q, "sigma2_r": sigma2_r, "gap": dq.mean()}
