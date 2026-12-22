"""
Statistical inference for A/B experiments.
Uses numpy + stdlib math. scipy is an optional enhancement.

P-values use a normal approximation for large samples (N > 100 per arm is typical
for the experiments this workbench targets). The approximation error is negligible
for the sample sizes in this dataset (N≈900+). For exact p-values install scipy.
"""
from __future__ import annotations
import math
import numpy as np


# ─── Normal approximation utilities ──────────────────────────────────────────

def _normal_sf_two_tailed(z: float) -> float:
    """Two-tailed p-value from z-statistic using the complementary error function."""
    return math.erfc(abs(z) / math.sqrt(2))


def _normal_z_from_p(p: float) -> float:
    """Inverse normal CDF approximation (Abramowitz & Stegun 26.2.17)."""
    if p <= 0 or p >= 1:
        raise ValueError("p must be in (0, 1)")
    t = math.sqrt(-2 * math.log(min(p, 1 - p)))
    c = [2.515517, 0.802853, 0.010328]
    d = [1.432788, 0.189269, 0.001308]
    num = c[0] + c[1] * t + c[2] * t**2
    den = 1 + d[0] * t + d[1] * t**2 + d[2] * t**3
    z_approx = t - num / den
    return z_approx if p < 0.5 else -z_approx


# ─── SRM ─────────────────────────────────────────────────────────────────────

def check_srm(
    observed_counts: dict[str, int],
    expected_fractions: dict[str, float],
    threshold: float = 0.001,
) -> dict:
    """
    Chi-square test for Sample Ratio Mismatch.

    Industry standard uses p < 0.001 (not 0.05) because SRM is a data-quality
    signal, not a hypothesis test: false negatives (missing real SRM) are
    operationally costly, so we use a conservative threshold.

    Reference: Kohavi et al. 2020 "Trustworthy Online Controlled Experiments".
    """
    variants = list(observed_counts.keys())
    n_total = sum(observed_counts.values())

    # Normalize fractions
    total_frac = sum(expected_fractions[v] for v in variants)
    expected = {v: expected_fractions[v] / total_frac * n_total for v in variants}

    chi2 = sum(
        (observed_counts[v] - expected[v]) ** 2 / expected[v]
        for v in variants
    )
    df = len(variants) - 1

    # Chi-square SF via regularized incomplete gamma (see _chi2_sf below)
    p_value = _chi2_sf(chi2, df)

    return {
        "statistic": round(chi2, 4),
        "p_value": p_value,
        "df": df,
        "threshold": threshold,
        "has_srm": p_value < threshold,
        "observed": observed_counts,
        "expected": {v: round(expected[v], 1) for v in variants},
        "note": (
            "SRM detected — assignment process may be biased. "
            "Effect estimates are unreliable until root cause is resolved."
            if p_value < threshold else
            "No SRM detected at threshold {:.3f}.".format(threshold)
        ),
    }


def _chi2_sf(x: float, df: int) -> float:
    """Survival function P(χ² > x) via regularized upper incomplete gamma Q(df/2, x/2)."""
    return _gammaincc(df / 2.0, x / 2.0)


def _gammaincc(a: float, x: float) -> float:
    """Upper regularized incomplete gamma Q(a, x). Numerical Recipes algorithm."""
    if x < 0:
        return 1.0
    if x == 0:
        return 1.0
    if x < a + 1:
        return 1.0 - _gammap_series(a, x)
    return _gammaq_cf(a, x)


def _gammap_series(a: float, x: float) -> float:
    gln = math.lgamma(a)
    if x <= 0:
        return 0.0
    ap, s, delta = a, 1.0 / a, 1.0 / a
    for _ in range(500):
        ap += 1
        delta *= x / ap
        s += delta
        if abs(delta) < abs(s) * 3e-10:
            break
    return s * math.exp(-x + a * math.log(x) - gln)


def _gammaq_cf(a: float, x: float) -> float:
    gln = math.lgamma(a)
    b, c, d = x + 1.0 - a, 1.0 / 1e-30, 1.0 / (x + 1.0 - a)
    h = d
    for i in range(1, 501):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-30:
            d = 1e-30
        c = b + an / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-10:
            break
    return math.exp(-x + a * math.log(x) - gln) * h


# ─── Two-proportion z-test ────────────────────────────────────────────────────

def two_proportion_z_test(
    n_control: int,
    n_treatment: int,
    x_control: int,
    x_treatment: int,
) -> dict:
    """
    Two-proportion z-test for conversion rate difference.
    Uses pooled proportion for the standard error (standard for A/B testing).
    """
    p_c = x_control / n_control
    p_t = x_treatment / n_treatment
    p_pool = (x_control + x_treatment) / (n_control + n_treatment)

    se = math.sqrt(p_pool * (1 - p_pool) * (1 / n_control + 1 / n_treatment))
    z = (p_t - p_c) / se if se > 0 else 0.0
    p_value = _normal_sf_two_tailed(z)

    # 95% CI for the difference (unpooled SE)
    se_diff = math.sqrt(p_c * (1 - p_c) / n_control + p_t * (1 - p_t) / n_treatment)
    z_95 = 1.959964
    lift_pp = (p_t - p_c) * 100
    ci_lo = lift_pp - z_95 * se_diff * 100
    ci_hi = lift_pp + z_95 * se_diff * 100

    return {
        "control_rate": round(p_c, 4),
        "treatment_rate": round(p_t, 4),
        "lift_pp": round(lift_pp, 3),
        "z_stat": round(z, 4),
        "p_value": p_value,
        "ci_95": (round(ci_lo, 3), round(ci_hi, 3)),
        "significant": p_value < 0.05,
        "n_control": n_control,
        "n_treatment": n_treatment,
    }


# ─── Welch t-test (numpy approximation) ──────────────────────────────────────

def welch_t_test(
    control: list[float] | np.ndarray,
    treatment: list[float] | np.ndarray,
) -> dict:
    """
    Welch's t-test for continuous metrics (e.g. revenue per user).
    Uses normal approximation for large samples (df >> 100).
    For exact p-value with scipy: scipy.stats.ttest_ind(equal_var=False).
    """
    c = np.asarray(control, dtype=float)
    t = np.asarray(treatment, dtype=float)
    n_c, n_t = len(c), len(t)
    mu_c, mu_t = c.mean(), t.mean()
    var_c, var_t = c.var(ddof=1), t.var(ddof=1)

    se = math.sqrt(var_c / n_c + var_t / n_t)
    t_stat = (mu_t - mu_c) / se if se > 0 else 0.0

    # Welch–Satterthwaite df
    num = (var_c / n_c + var_t / n_t) ** 2
    den = (var_c / n_c) ** 2 / (n_c - 1) + (var_t / n_t) ** 2 / (n_t - 1)
    df = num / den if den > 0 else 1.0

    # Normal approximation (accurate for df > 100, which holds for N≈900 per arm)
    p_value = _normal_sf_two_tailed(t_stat)

    lift_abs = mu_t - mu_c
    z_95 = 1.959964
    ci_lo = lift_abs - z_95 * se
    ci_hi = lift_abs + z_95 * se

    return {
        "mean_control": round(float(mu_c), 4),
        "mean_treatment": round(float(mu_t), 4),
        "lift_abs": round(float(lift_abs), 4),
        "lift_pct": round(float(lift_abs / abs(mu_c) * 100) if mu_c != 0 else 0.0, 2),
        "t_stat": round(t_stat, 4),
        "df": round(df, 1),
        "p_value": p_value,
        "ci_95": (round(float(ci_lo), 4), round(float(ci_hi), 4)),
        "significant": p_value < 0.05,
        "n_control": n_c,
        "n_treatment": n_t,
    }


# ─── Bootstrap CI ────────────────────────────────────────────────────────────

def bootstrap_ci(
    control: list[float] | np.ndarray,
    treatment: list[float] | np.ndarray,
    statistic: str = "mean_diff",
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """
    Percentile bootstrap CI for mean_diff or rate_diff.
    Provides a non-parametric robustness check on the parametric tests.
    """
    rng = np.random.default_rng(seed)
    c = np.asarray(control, dtype=float)
    t = np.asarray(treatment, dtype=float)

    estimates = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        bc = rng.choice(c, size=len(c), replace=True)
        bt = rng.choice(t, size=len(t), replace=True)
        estimates[i] = bt.mean() - bc.mean()

    alpha = 1 - confidence
    lo = float(np.percentile(estimates, 100 * alpha / 2))
    hi = float(np.percentile(estimates, 100 * (1 - alpha / 2)))
    return round(lo, 4), round(hi, 4)


# ─── Holm-Bonferroni ─────────────────────────────────────────────────────────

def holm_bonferroni(p_values: list[float]) -> list[float]:
    """
    Holm-Bonferroni step-down correction for multiple comparisons.
    More powerful than Bonferroni while still controlling FWER.
    Returns adjusted p-values in original order.
    """
    n = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * n
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = p * (n - rank)
        adj = min(adj, 1.0)
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted
