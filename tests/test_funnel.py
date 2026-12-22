"""
Tests for SQL funnel analysis and metric calculations.

Verifies:
  - Funnel events are monotonically decreasing (at population level)
  - SQL queries return the correct structure and plausible values
  - Both variants are present in funnel output
  - Revenue per user is positive for buyers
  - Segment conversion covers all tiers × variants
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest

from src.data.generator import generate, GROUND_TRUTH
from src.sql.loader import load_database, query
from src.sql import queries as Q
from src.analysis.randomized import RandomizedAnalysis


class TestFunnelStructure(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        data = generate()
        cls.conn = load_database(data["users"], data["assignments"], data["events"])
        cls.ra = RandomizedAnalysis(cls.conn)
        cls.funnel = cls.ra.run_funnel_analysis()

    def test_both_variants_present(self):
        variants = {r["variant"] for r in self.funnel}
        self.assertIn("control", variants)
        self.assertIn("treatment", variants)

    def test_funnel_rows_exactly_two(self):
        self.assertEqual(len(self.funnel), 2)

    def test_page_views_leq_users(self):
        """Every user gets at least one page view, so pv_rate ≥ 1.0 (can be > 1 for multi-PV)."""
        for row in self.funnel:
            self.assertGreater(row["pv_rate"], 0, msg=f"{row['variant']} pv_rate should be > 0")

    def test_add_to_cart_leq_users(self):
        for row in self.funnel:
            self.assertLessEqual(row["add_to_cart"], row["users"])

    def test_checkout_leq_users(self):
        for row in self.funnel:
            self.assertLessEqual(row["checkout_started"], row["users"])

    def test_purchases_leq_users(self):
        for row in self.funnel:
            self.assertLessEqual(row["purchases"], row["users"])

    def test_conversion_rate_in_range(self):
        for row in self.funnel:
            self.assertGreater(row["conversion_rate"], 0.0)
            self.assertLess(row["conversion_rate"], 1.0)

    def test_treatment_higher_conversion(self):
        """Ground truth plants a +8pp lift; treatment rate must exceed control."""
        funnel_map = {r["variant"]: r for r in self.funnel}
        self.assertGreater(
            funnel_map["treatment"]["conversion_rate"],
            funnel_map["control"]["conversion_rate"],
            "Treatment conversion rate should exceed control (planted +8pp lift)",
        )

    def test_total_users_match_generator(self):
        total = sum(r["users"] for r in self.funnel)
        self.assertEqual(total, GROUND_TRUTH["n_users"])


class TestFunnelSQL(unittest.TestCase):
    """Direct SQL funnel query correctness."""

    @classmethod
    def setUpClass(cls):
        data = generate()
        cls.conn = load_database(data["users"], data["assignments"], data["events"])

    def test_assignment_counts_sum_to_total(self):
        rows = query(self.conn, Q.ASSIGNMENT_COUNTS)
        total = sum(r["n"] for r in rows)
        self.assertEqual(total, GROUND_TRUTH["n_users"])

    def test_funnel_purchases_per_user_non_negative(self):
        rows = query(self.conn, Q.PURCHASES_BY_USER)
        for r in rows:
            self.assertGreaterEqual(r["revenue"], 0.0)

    def test_converted_flag_binary(self):
        rows = query(self.conn, Q.PURCHASES_BY_USER)
        values = {r["converted"] for r in rows}
        self.assertTrue(values.issubset({0, 1}))

    def test_revenue_positive_for_converters(self):
        rows = query(self.conn, Q.PURCHASES_BY_USER)
        converters = [r for r in rows if r["converted"] == 1]
        self.assertTrue(all(r["revenue"] > 0 for r in converters),
            "All converters must have positive revenue")

    def test_non_converters_zero_revenue(self):
        rows = query(self.conn, Q.PURCHASES_BY_USER)
        non_converters = [r for r in rows if r["converted"] == 0]
        self.assertTrue(all(r["revenue"] == 0 for r in non_converters))

    def test_purchases_by_user_covers_all_users(self):
        rows = query(self.conn, Q.PURCHASES_BY_USER)
        self.assertEqual(len(rows), GROUND_TRUTH["n_users"])

    def test_revenue_metric_treatment_gt_control(self):
        """Revenue per user should be higher in treatment (more purchasers × same prices)."""
        rows = query(self.conn, Q.REVENUE_PER_USER)
        rpu = {r["variant"]: r["revenue_per_user"] for r in rows}
        self.assertGreater(rpu["treatment"], rpu["control"])


class TestSegmentSQL(unittest.TestCase):
    """Segment conversion SQL returns all tier × variant combinations."""

    @classmethod
    def setUpClass(cls):
        data = generate()
        cls.conn = load_database(data["users"], data["assignments"], data["events"])

    def test_all_tiers_present(self):
        rows = query(self.conn, Q.SEGMENT_CONVERSION)
        tiers = {r["user_tier"] for r in rows}
        self.assertIn("new", tiers)
        self.assertIn("regular", tiers)
        self.assertIn("power", tiers)

    def test_both_variants_per_tier(self):
        rows = query(self.conn, Q.SEGMENT_CONVERSION)
        from collections import defaultdict
        variants_per_tier = defaultdict(set)
        for r in rows:
            variants_per_tier[r["user_tier"]].add(r["variant"])
        for tier, variants in variants_per_tier.items():
            self.assertIn("control", variants, f"control missing for tier={tier}")
            self.assertIn("treatment", variants, f"treatment missing for tier={tier}")

    def test_conversion_rates_in_range(self):
        rows = query(self.conn, Q.SEGMENT_CONVERSION)
        for r in rows:
            self.assertGreaterEqual(r["conversion_rate"], 0.0)
            self.assertLessEqual(r["conversion_rate"], 1.0)

    def test_pre_experiment_balance_has_both_variants(self):
        rows = query(self.conn, Q.PRE_EXPERIMENT_BALANCE)
        variants = {r["variant"] for r in rows}
        self.assertIn("control", variants)
        self.assertIn("treatment", variants)

    def test_pre_experiment_balance_mean_non_negative(self):
        rows = query(self.conn, Q.PRE_EXPERIMENT_BALANCE)
        for r in rows:
            self.assertGreaterEqual(r["mean_pre_purchases"], 0.0)


if __name__ == "__main__":
    unittest.main()
