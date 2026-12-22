"""
Tests for segment diagnostics and observational analysis.

Verifies:
  - Pre-experiment imbalance is detected (planted: power users over-assigned to treatment)
  - Observational outputs carry explicit non-causal labels
  - Heterogeneous treatment effects flag behavior is correct
  - Segment balance check works correctly
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest

from src.data.generator import generate
from src.sql.loader import load_database
from src.analysis.segment_diagnostics import SegmentDiagnostics
from src.analysis.observational import ObservationalAnalysis


class TestPreExperimentBalance(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        data = generate()
        cls.conn = load_database(data["users"], data["assignments"], data["events"])
        cls.sd = SegmentDiagnostics(cls.conn)
        cls.balance = cls.sd.pre_experiment_balance()

    def test_imbalance_detected(self):
        """
        Generator plants power-user over-assignment to treatment.
        Power users have higher pre_experiment_purchases, so the treatment
        arm should have a higher mean → imbalance flagged.
        """
        self.assertTrue(
            self.balance["imbalanced"],
            "Pre-experiment imbalance should be detected given biased assignment",
        )

    def test_treatment_mean_higher_than_control(self):
        """Power users (high prior purchases) are over-represented in treatment."""
        self.assertGreater(
            self.balance["treatment_mean_pre_purchases"],
            self.balance["control_mean_pre_purchases"],
        )

    def test_t_test_p_value_significant(self):
        self.assertLess(self.balance["t_test"]["p_value"], 0.05)

    def test_output_has_note(self):
        self.assertIn("note", self.balance)
        self.assertIsInstance(self.balance["note"], str)
        self.assertGreater(len(self.balance["note"]), 10)

    def test_output_keys(self):
        for key in ("control_mean_pre_purchases", "treatment_mean_pre_purchases",
                    "t_test", "imbalanced", "note"):
            self.assertIn(key, self.balance)


class TestSegmentBalance(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        data = generate()
        cls.conn = load_database(data["users"], data["assignments"], data["events"])
        cls.sd = SegmentDiagnostics(cls.conn)
        cls.balance = cls.sd.segment_balance()

    def test_all_tiers_present(self):
        for tier in ("new", "regular", "power"):
            self.assertIn(tier, self.balance)

    def test_fractions_sum_to_one(self):
        for tier, info in self.balance.items():
            total = sum(info["fractions"].values())
            self.assertAlmostEqual(total, 1.0, delta=0.01)

    def test_srm_p_value_in_unit_interval(self):
        for tier, info in self.balance.items():
            p = info["srm_p_value"]
            self.assertGreaterEqual(p, 0.0)
            self.assertLessEqual(p, 1.0)

    def test_power_tier_imbalanced(self):
        """
        Power users are over-assigned to treatment (65% chance),
        so segment balance for 'power' should detect SRM.
        """
        self.assertTrue(
            self.balance["power"]["imbalanced"],
            "Power tier should be imbalanced given biased assignment",
        )


class TestHeterogeneousTreatmentEffects(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        data = generate()
        cls.conn = load_database(data["users"], data["assignments"], data["events"])
        cls.sd = SegmentDiagnostics(cls.conn)
        cls.het = cls.sd.heterogeneous_treatment_effects()

    def test_per_tier_has_all_tiers(self):
        tiers = {r["tier"] for r in self.het["per_tier"]}
        for t in ("new", "regular", "power"):
            self.assertIn(t, tiers)

    def test_lift_range_non_negative(self):
        self.assertGreaterEqual(self.het["lift_range_pp"], 0.0)

    def test_per_tier_has_required_keys(self):
        for row in self.het["per_tier"]:
            for key in ("tier", "control_rate", "treatment_rate",
                        "lift_pp", "n_control", "n_treatment"):
                self.assertIn(key, row)

    def test_heterogeneity_flag_consistent_with_range(self):
        """Flag should be True iff lift_range_pp > 5.0."""
        expected = self.het["lift_range_pp"] > 5.0
        self.assertEqual(self.het["heterogeneity_flag"], expected)

    def test_note_is_string(self):
        self.assertIsInstance(self.het["note"], str)


class TestObservationalAnalysis(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        data = generate()
        cls.conn = load_database(data["users"], data["assignments"], data["events"])
        cls.obs = ObservationalAnalysis(cls.conn)

    def test_tier_conversion_has_causal_note(self):
        """Every row must carry an explicit non-causal warning."""
        rows = self.obs.tier_conversion_in_control_arm()
        for r in rows:
            self.assertIn("causal_note", r)
            self.assertIn("OBSERVATIONAL", r["causal_note"].upper())

    def test_tier_conversion_all_tiers_present(self):
        rows = self.obs.tier_conversion_in_control_arm()
        tiers = {r["user_tier"] for r in rows}
        for t in ("new", "regular", "power"):
            self.assertIn(t, tiers)

    def test_tier_conversion_rates_valid(self):
        rows = self.obs.tier_conversion_in_control_arm()
        for r in rows:
            self.assertGreaterEqual(r["conversion_rate"], 0.0)
            self.assertLessEqual(r["conversion_rate"], 1.0)

    def test_revenue_power_vs_others_causal_note(self):
        result = self.obs.revenue_power_vs_others_observational()
        self.assertIn("causal_note", result)
        self.assertIn("OBSERVATIONAL", result["causal_note"].upper())

    def test_power_revenue_exceeds_non_power(self):
        """Power users self-select into higher purchasing — observationally higher revenue."""
        result = self.obs.revenue_power_vs_others_observational()
        self.assertGreater(
            result["power_revenue_per_user"],
            result["non_power_revenue_per_user"],
        )

    def test_tier_conversion_control_arm_only(self):
        """
        Results should be from control arm only — verify by checking that
        total users in this analysis < total users.
        """
        from src.data.generator import GROUND_TRUTH
        rows = self.obs.tier_conversion_in_control_arm()
        total_obs_users = sum(r["users"] for r in rows)
        self.assertLess(total_obs_users, GROUND_TRUTH["n_users"])


if __name__ == "__main__":
    unittest.main()
