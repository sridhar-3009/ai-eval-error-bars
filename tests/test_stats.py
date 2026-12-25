import sys
from pathlib import Path
import numpy as np
from statsmodels.stats.proportion import proportion_confint

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import stats as S


def test_wilson_matches_statsmodels():
    for k, n in [(131, 200), (188, 200), (3, 3), (0, 50)]:
        assert np.allclose(S.wilson(k, n), proportion_confint(k, n, method="wilson"))


def test_clopper_pearson_matches_statsmodels():
    for k, n in [(131, 200), (3, 3), (0, 50)]:
        assert np.allclose(S.clopper_pearson(k, n), proportion_confint(k, n, method="beta"))


def test_one_run_clustered_equals_textbook():
    rng = np.random.default_rng(0)
    x = (rng.random((200, 1)) < 0.6).astype(float)
    p = x.mean()
    # clustered SE with K=1 uses ddof=1, textbook uses p(1-p)/n: equal up to n/(n-1)
    assert np.isclose(S.clustered_se(x) ** 2, p * (1 - p) / 199)


def test_variance_components_add_up():
    rng = np.random.default_rng(1)
    pq = rng.beta(2, 1, size=2000)  # true per-question pass rates
    x = (rng.random((2000, 10)) < pq[:, None]).astype(float)
    vc = S.variance_components(x)
    assert np.isclose(vc["sigma2_q"], pq.var(), atol=0.005)
    assert np.isclose(vc["sigma2_q"] + vc["sigma2_r"], x.mean() * (1 - x.mean()), atol=0.005)


def test_bootstrap_close_to_clustered_clt():
    rng = np.random.default_rng(2)
    pq = rng.beta(2, 1, size=400)
    x = (rng.random((400, 10)) < pq[:, None]).astype(float)
    lo, hi = S.bootstrap_ci(x, B=4000, rng=3)
    clo, chi = S.clustered_ci(x)
    assert abs((hi - lo) - (chi - clo)) < 0.01


def test_paired_tighter_than_unpaired_when_correlated():
    rng = np.random.default_rng(4)
    pq = rng.beta(2, 1, size=200)
    a = (rng.random((200, 10)) < pq[:, None]).astype(float)
    b = (rng.random((200, 10)) < np.clip(pq - 0.05, 0, 1)[:, None]).astype(float)
    pw = np.diff(S.paired_diff_ci(a, b))[0]
    uw = np.diff(S.unpaired_diff_ci(a, b))[0]
    assert pw < uw
