"""How many questions and runs do you need to detect a gap between two models?

For a paired comparison of models A and B on the same n questions, each run K
times, the per-question difference of run averages has variance

    Var(d_i) = sigma2_q + sigma2_r / K

where sigma2_q is the between-question variance of the true per-question gap
and sigma2_r = Var(run noise of A) + Var(run noise of B) (Basics B point 13).
A two-sided test at level alpha has the requested power when

    n = (z_{1-alpha/2} + z_{power})^2 * (sigma2_q + sigma2_r / K) / delta^2.

Estimate sigma2_q and sigma2_r from a pilot run with
stats.diff_variance_components(a, b), or use the defaults measured on GSM8K
in this project.

Command line:
    python src/power.py --gap 3            # questions needed for K = 1..10
    python src/power.py --gap 3 --pool 1319  # also: fewest runs if only 1,319 questions exist
"""

import argparse
import math

from scipy import stats

# Measured on GSM8K (200 questions x 10 runs, temperature 0.7) for the closest
# pair in this project, Qwen 2.5 1.5B vs Gemma 2 2B. See notebook 05.
DEFAULT_SIGMA2_Q = 0.058
DEFAULT_SIGMA2_R = 0.211


def questions_needed(gap, sigma2_q=DEFAULT_SIGMA2_Q, sigma2_r=DEFAULT_SIGMA2_R, runs=1, alpha=0.05, power=0.8):
    """Smallest n that detects a true gap `gap` (a proportion, e.g. 0.03) with the given power."""
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return math.ceil(z**2 * (sigma2_q + sigma2_r / runs) / gap**2)


def power_of(n, gap, sigma2_q=DEFAULT_SIGMA2_Q, sigma2_r=DEFAULT_SIGMA2_R, runs=1, alpha=0.05):
    """Power of the paired test with n questions and `runs` runs each (normal approximation)."""
    se = math.sqrt((sigma2_q + sigma2_r / runs) / n)
    za = stats.norm.ppf(1 - alpha / 2)
    return stats.norm.cdf(abs(gap) / se - za) + stats.norm.cdf(-abs(gap) / se - za)


def runs_needed(gap, pool, sigma2_q=DEFAULT_SIGMA2_Q, sigma2_r=DEFAULT_SIGMA2_R, alpha=0.05, power=0.8, max_runs=100):
    """Fewest runs per question so that `pool` questions are enough. None if no number of runs is enough."""
    for K in range(1, max_runs + 1):
        if questions_needed(gap, sigma2_q, sigma2_r, K, alpha, power) <= pool:
            return K
    return None


def smallest_detectable_gap(n, sigma2_q=DEFAULT_SIGMA2_Q, sigma2_r=DEFAULT_SIGMA2_R, runs=1, alpha=0.05, power=0.8):
    """Smallest true gap the design detects with the given power."""
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return z * math.sqrt((sigma2_q + sigma2_r / runs) / n)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gap", type=float, required=True, help="gap to detect, in percentage points (e.g. 3)")
    p.add_argument("--sigma2-q", type=float, default=DEFAULT_SIGMA2_Q)
    p.add_argument("--sigma2-r", type=float, default=DEFAULT_SIGMA2_R)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--power", type=float, default=0.8)
    p.add_argument("--pool", type=int, help="how many questions the benchmark has")
    a = p.parse_args()
    gap = a.gap / 100
    print(f"Gap {a.gap} points, power {a.power:.0%}, alpha {a.alpha}, sigma2_q {a.sigma2_q}, sigma2_r {a.sigma2_r}")
    print(f"{'runs':>5} {'questions':>10} {'total answers per model':>24}")
    for K in [1, 2, 3, 5, 10, 20]:
        n = questions_needed(gap, a.sigma2_q, a.sigma2_r, K, a.alpha, a.power)
        print(f"{K:>5} {n:>10,} {n * K:>24,}")
    floor = questions_needed(gap, a.sigma2_q, 0.0, 1, a.alpha, a.power)
    print(f"Even with unlimited runs you need at least {floor:,} questions.")
    if a.pool:
        K = runs_needed(gap, a.pool, a.sigma2_q, a.sigma2_r, a.alpha, a.power)
        if K is None:
            print(f"With {a.pool:,} questions, no number of runs is enough.")
        else:
            print(f"With {a.pool:,} questions, you need at least {K} run(s) per question.")


if __name__ == "__main__":
    main()
