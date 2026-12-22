"""
Observational (non-causal) comparisons.

[⚠ OBSERVATIONAL ONLY — NOT CAUSAL INFERENCE]

The comparisons below are between user segments that were NOT randomly assigned
to conditions. Differences observed here reflect a mix of true segment differences,
selection effects, and confounding. They cannot be interpreted as treatment effects.

These are included to show what an analyst might observe in a dashboard without
experiment context, and to demonstrate the distinction from randomized estimates.
"""
from __future__ import annotations
import sqlite3

from src.sql.loader import query
from src.stats.inference import welch_t_test


class ObservationalAnalysis:
    """
    [⚠ OBSERVATIONAL ONLY — results here are associational, not causal.
    Do not interpret these as experiment effects.]
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def tier_conversion_in_control_arm(self) -> list[dict]:
        """
        Compare conversion by user_tier within the control arm only.
        This is a purely observational comparison — tiers were not randomized.
        Differences between tiers reflect inherent user behavior, not treatment.
        """
        sql = """
            SELECT
                u.user_tier,
                COUNT(DISTINCT a.user_id) AS users,
                COUNT(DISTINCT CASE WHEN e.event_type='purchase' THEN e.user_id END) AS purchasers,
                CAST(COUNT(DISTINCT CASE WHEN e.event_type='purchase' THEN e.user_id END) AS REAL)
                    / COUNT(DISTINCT a.user_id) AS conversion_rate
            FROM assignments a
            JOIN users u ON a.user_id = u.user_id
            LEFT JOIN events e ON a.user_id = e.user_id
            WHERE a.variant = 'control'
            GROUP BY u.user_tier
            ORDER BY u.user_tier
        """
        rows = query(self._conn, sql)
        for r in rows:
            r["causal_note"] = "OBSERVATIONAL — tier differences are inherent, not caused by any intervention"
        return rows

    def revenue_power_vs_others_observational(self) -> dict:
        """
        Compare revenue between power users and others across the full dataset.
        [OBSERVATIONAL: confounded by tier-level differences in purchasing intent]
        """
        sql = """
            SELECT
                CASE WHEN u.user_tier = 'power' THEN 'power' ELSE 'non_power' END AS group_name,
                COALESCE(SUM(CAST(json_extract(e.metadata_json, '$.revenue') AS REAL)), 0) AS revenue,
                COUNT(DISTINCT a.user_id) AS users,
                COALESCE(SUM(CAST(json_extract(e.metadata_json, '$.revenue') AS REAL)), 0)
                    / COUNT(DISTINCT a.user_id) AS revenue_per_user
            FROM assignments a
            JOIN users u ON a.user_id = u.user_id
            LEFT JOIN events e ON a.user_id = e.user_id AND e.event_type = 'purchase'
            GROUP BY group_name
        """
        rows = {r["group_name"]: r for r in query(self._conn, sql)}
        return {
            "power_revenue_per_user": rows.get("power", {}).get("revenue_per_user"),
            "non_power_revenue_per_user": rows.get("non_power", {}).get("revenue_per_user"),
            "causal_note": (
                "OBSERVATIONAL — power users self-select into higher engagement. "
                "This difference is not attributable to any treatment."
            ),
        }
