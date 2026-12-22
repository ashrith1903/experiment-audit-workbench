"""
CUPED — Controlled-experiment Using Pre-Experiment Data.

CUPED reduces the variance of the treatment effect estimate by regressing out
the covariance between the outcome (Y) and a pre-experiment covariate (X).

Y_cuped = Y - θ·(X - E[X])  where  θ = Cov(Y, X) / Var(X)

This is a bias-free variance reduction: since X is pre-experiment and independent
of treatment assignment (by design), subtracting θ·X does not introduce bias.
The expected value of Y_cuped under the null is the same as E[Y].

Reference: Deng et al. 2013 "Improving the Sensitivity of Online Controlled
Experiments by Utilizing Pre-Experiment Data" (KDD 2013).

Limitation: CUPED assumes the covariate is truly independent of treatment.
If the assignment is biased (e.g. SRM), the covariate may not be balanced
across arms, violating this assumption.
"""
from __future__ import annotations
import numpy as np


def apply_cuped(
    treatment_outcome: list[float] | np.ndarray,
    control_outcome: list[float] | np.ndarray,
    treatment_covariate: list[float] | np.ndarray,
    control_covariate: list[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Apply CUPED variance reduction.

    Returns:
        (cuped_treatment, cuped_control, diagnostics)

    diagnostics includes:
        theta         — regression coefficient
        variance_reduction_pct — % reduction in variance of the control outcome
        covariate_mean — grand mean of covariate used for centering
    """
    t_y = np.asarray(treatment_outcome, dtype=float)
    c_y = np.asarray(control_outcome, dtype=float)
    t_x = np.asarray(treatment_covariate, dtype=float)
    c_x = np.asarray(control_covariate, dtype=float)

    # Compute θ on pooled data (standard practice)
    all_y = np.concatenate([c_y, t_y])
    all_x = np.concatenate([c_x, t_x])

    cov_yx = float(np.cov(all_y, all_x, ddof=1)[0, 1])
    var_x = float(np.var(all_x, ddof=1))
    theta = cov_yx / var_x if var_x > 0 else 0.0

    grand_mean_x = float(all_x.mean())

    t_cuped = t_y - theta * (t_x - grand_mean_x)
    c_cuped = c_y - theta * (c_x - grand_mean_x)

    # Variance reduction on control arm (reference arm)
    var_before = float(np.var(c_y, ddof=1))
    var_after  = float(np.var(c_cuped, ddof=1))
    var_reduction_pct = (1 - var_after / var_before) * 100 if var_before > 0 else 0.0

    diagnostics = {
        "theta": round(theta, 6),
        "covariate_mean": round(grand_mean_x, 4),
        "variance_before": round(var_before, 6),
        "variance_after":  round(var_after, 6),
        "variance_reduction_pct": round(var_reduction_pct, 2),
        "note": (
            "CUPED assumes covariate is independent of treatment assignment. "
            "If SRM is present, this assumption may be violated."
        ),
    }
    return t_cuped, c_cuped, diagnostics
