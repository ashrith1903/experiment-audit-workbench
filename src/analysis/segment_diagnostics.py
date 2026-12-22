"""
Segment diagnostics for the A/B experiment.

Checks:
  1. Segment balance — are user segments proportionally distributed across arms?
  2. Segment conversion — conversion rates broken down by variant × user_tier
  3. Heterogeneous treatment effects — does the lift differ by segment?
  4. Pre-experiment balance — is the pre-experiment covariate balanced?

CAUTION: Segment-level effects are exploratory. With 3 segments and 2 metrics,
multiple-comparison issues apply. These findings should be directional, not
used for separate ship decisions without held-out validation.
"""
from __future__ import annotations
import sqlite3
import numpy as np

from src.sql.loader import query
from src.sql import queries as Q
from src.stats.inference import check_srm, welch_t_test


class SegmentDiagnostics:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def segment_conversion(self) -> list[dict]:
        """Conversion rates by variant × user_tier from SQL."""
        return query(self._conn, Q.SEGMENT_CONVERSION)

    def segment_balance(self) -> dict:
        """
        Check that each user_tier is proportionally distributed across variants.
        A large imbalance indicates the assignment mechanism may not be tier-blind.
        """
        rows = query(self._conn, Q.SEGMENT_CONVERSION)
        tiers = sorted({r["user_tier"] for r in rows})
        results = {}

        for tier in tiers:
            tier_rows = {r["variant"]: r for r in rows if r["user_tier"] == tier}
            if len(tier_rows) < 2:
                continue
            counts = {v: r["users"] for v, r in tier_rows.items()}
            total = sum(counts.values())
            fractions = {v: c / total for v, c in counts.items()}
            # SRM check per tier vs expected 50/50
            srm = check_srm(counts, {v: 0.5 for v in counts})
            results[tier] = {
                "counts": counts,
                "fractions": {v: round(f, 3) for v, f in fractions.items()},
                "srm_p_value": srm["p_value"],
                "imbalanced": srm["has_srm"],
            }
        return results

    def pre_experiment_balance(self) -> dict:
        """
        Welch t-test on pre_experiment_purchases between variants.
        A significant difference (p < 0.05) means the assignment did not
        balance on historical behavior — a red flag for causal inference.
        """
        rows = query(self._conn, Q.PRE_EXPERIMENT_BALANCE)
        bal = {r["variant"]: r for r in rows}

        # Pull individual values for t-test
        c_sql = "SELECT pre_experiment_purchases FROM assignments WHERE variant='control'"
        t_sql = "SELECT pre_experiment_purchases FROM assignments WHERE variant='treatment'"
        c_vals = [r["pre_experiment_purchases"] for r in query(self._conn, c_sql)]
        t_vals = [r["pre_experiment_purchases"] for r in query(self._conn, t_sql)]

        ttest = welch_t_test(c_vals, t_vals)
        return {
            "control_mean_pre_purchases": bal.get("control", {}).get("mean_pre_purchases"),
            "treatment_mean_pre_purchases": bal.get("treatment", {}).get("mean_pre_purchases"),
            "t_test": ttest,
            "imbalanced": ttest["p_value"] < 0.05,
            "note": (
                "Pre-experiment imbalance detected — treatment arm had higher prior "
                "engagement. This is consistent with the planted SRM (power users "
                "over-assigned to treatment)."
                if ttest["p_value"] < 0.05 else
                "No significant pre-experiment imbalance detected."
            ),
        }

    def heterogeneous_treatment_effects(self) -> dict:
        """
        Compute per-segment conversion lift and check whether lifts differ
        across segments (a simplified interaction test).
        """
        rows = query(self._conn, Q.SEGMENT_CONVERSION)
        tiers = sorted({r["user_tier"] for r in rows})
        per_tier: list[dict] = []

        for tier in tiers:
            tier_rows = {r["variant"]: r for r in rows if r["user_tier"] == tier}
            if "control" not in tier_rows or "treatment" not in tier_rows:
                continue
            ctrl = tier_rows["control"]
            trt  = tier_rows["treatment"]
            lift_pp = (trt["conversion_rate"] - ctrl["conversion_rate"]) * 100
            per_tier.append({
                "tier": tier,
                "control_rate": ctrl["conversion_rate"],
                "treatment_rate": trt["conversion_rate"],
                "lift_pp": round(lift_pp, 2),
                "n_control": ctrl["users"],
                "n_treatment": trt["users"],
            })

        lifts = [r["lift_pp"] for r in per_tier]
        lift_range = max(lifts) - min(lifts) if lifts else 0.0

        return {
            "per_tier": per_tier,
            "lift_range_pp": round(lift_range, 2),
            "heterogeneity_flag": lift_range > 5.0,
            "note": (
                "Lift varies by >5pp across segments — investigate heterogeneous "
                "effects before a uniform rollout."
                if lift_range > 5.0 else
                "Lift is roughly consistent across segments."
            ),
        }
