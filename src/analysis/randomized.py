"""
Randomized analysis — metrics derived from the randomized assignment.
Results here are causal claims conditional on the assignment being valid
(i.e. no SRM, no pre-experiment contamination).

If SRM is detected, all effect estimates should be interpreted with
extreme caution: the assignment mechanism is compromised.
"""
from __future__ import annotations
import sqlite3
import numpy as np

from src.sql.loader import query
from src.sql import queries as Q
from src.stats.inference import (
    check_srm,
    two_proportion_z_test,
    welch_t_test,
    bootstrap_ci,
    holm_bonferroni,
)
from src.stats.cuped import apply_cuped


class RandomizedAnalysis:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._data: dict | None = None

    def _load(self) -> dict:
        if self._data is not None:
            return self._data

        funnel = {r["variant"]: r for r in query(self._conn, Q.FUNNEL_BY_VARIANT)}
        counts = {r["variant"]: r["n"] for r in query(self._conn, Q.ASSIGNMENT_COUNTS)}
        per_user = query(self._conn, Q.PURCHASES_BY_USER)
        pre_balance = {r["variant"]: r for r in query(self._conn, Q.PRE_EXPERIMENT_BALANCE)}

        self._data = {
            "funnel": funnel,
            "counts": counts,
            "per_user": per_user,
            "pre_balance": pre_balance,
        }
        return self._data

    # ── SRM ──────────────────────────────────────────────────────────────────

    def run_srm_check(self) -> dict:
        d = self._load()
        return check_srm(
            observed_counts=d["counts"],
            expected_fractions={"control": 0.5, "treatment": 0.5},
        )

    # ── Funnel ───────────────────────────────────────────────────────────────

    def run_funnel_analysis(self) -> list[dict]:
        d = self._load()
        rows = []
        for variant, f in sorted(d["funnel"].items()):
            users = f["users"]
            rows.append({
                "variant": variant,
                "users": users,
                "page_views": f["page_views"],
                "pv_rate": round(f["page_views"] / users, 4) if users else 0,
                "add_to_cart": f["add_to_cart"],
                "atc_rate": round(f["add_to_cart"] / users, 4) if users else 0,
                "checkout_started": f["checkout_started"],
                "checkout_rate": round(f["checkout_started"] / users, 4) if users else 0,
                "purchases": f["purchases"],
                "conversion_rate": round(f["purchases"] / users, 4) if users else 0,
            })
        return rows

    # ── Primary metric: conversion ────────────────────────────────────────────

    def run_primary_metric(self) -> dict:
        d = self._load()
        fc = d["funnel"]["control"]
        ft = d["funnel"]["treatment"]
        result = two_proportion_z_test(
            n_control=fc["users"], n_treatment=ft["users"],
            x_control=fc["purchases"], x_treatment=ft["purchases"],
        )
        return result

    # ── Secondary metric: revenue per user ────────────────────────────────────

    def run_revenue_metric(self) -> dict:
        d = self._load()
        c_rows = [r for r in d["per_user"] if r["variant"] == "control"]
        t_rows = [r for r in d["per_user"] if r["variant"] == "treatment"]
        c_rev = [r["revenue"] for r in c_rows]
        t_rev = [r["revenue"] for r in t_rows]
        result = welch_t_test(c_rev, t_rev)
        # Also compute non-parametric bootstrap CI as robustness check
        boot_lo, boot_hi = bootstrap_ci(c_rev, t_rev, n_bootstrap=1000)
        result["bootstrap_ci_95"] = (boot_lo, boot_hi)
        return result

    # ── CUPED ─────────────────────────────────────────────────────────────────

    def run_cuped(self) -> dict:
        """
        Apply CUPED to conversion using pre_experiment_purchases as covariate.
        Pre-experiment purchases is a reasonable proxy for user engagement.
        """
        d = self._load()
        c_rows = [r for r in d["per_user"] if r["variant"] == "control"]
        t_rows = [r for r in d["per_user"] if r["variant"] == "treatment"]

        c_outcome = [r["converted"] for r in c_rows]
        t_outcome = [r["converted"] for r in t_rows]
        c_cov = [r["pre_experiment_purchases"] for r in c_rows]
        t_cov = [r["pre_experiment_purchases"] for r in t_rows]

        t_cuped, c_cuped, diagnostics = apply_cuped(t_outcome, c_outcome, t_cov, c_cov)

        # Re-run t-test on CUPED outcomes
        result = welch_t_test(c_cuped.tolist(), t_cuped.tolist())
        result["cuped_diagnostics"] = diagnostics
        return result

    # ── Multiple testing correction ───────────────────────────────────────────

    def run_full_audit(self) -> dict:
        srm      = self.run_srm_check()
        funnel   = self.run_funnel_analysis()
        primary  = self.run_primary_metric()
        revenue  = self.run_revenue_metric()
        cuped    = self.run_cuped()

        # Holm-Bonferroni over the two primary p-values
        p_values = [primary["p_value"], revenue["p_value"]]
        adj_p    = holm_bonferroni(p_values)

        return {
            "srm": srm,
            "funnel": funnel,
            "primary_metric": {**primary, "adjusted_p": adj_p[0]},
            "revenue_metric":  {**revenue, "adjusted_p": adj_p[1]},
            "cuped": cuped,
        }
