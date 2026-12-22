"""
Tests for SRM (Sample Ratio Mismatch) detection.

SRM uses p < 0.001 (Kohavi et al.), not p < 0.05.
Tests verify: detection of real imbalance, no false alarms for clean splits,
three-variant support, threshold boundary behavior.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
from src.stats.inference import check_srm


class TestSRMDetection(unittest.TestCase):

    def test_equal_split_no_srm(self):
        """Clean 50/50 split should not trigger SRM."""
        result = check_srm(
            observed_counts={"control": 1000, "treatment": 1000},
            expected_fractions={"control": 0.5, "treatment": 0.5},
        )
        self.assertFalse(result["has_srm"])
        self.assertGreater(result["p_value"], 0.001)

    def test_severe_imbalance_detected(self):
        """900 vs 100 for a 50/50 expected split is a clear SRM."""
        result = check_srm(
            observed_counts={"control": 100, "treatment": 900},
            expected_fractions={"control": 0.5, "treatment": 0.5},
        )
        self.assertTrue(result["has_srm"])
        self.assertLess(result["p_value"], 1e-10)

    def test_mild_imbalance_below_threshold(self):
        """Mild noise (1010 vs 990) should not reach the strict p<0.001 threshold."""
        result = check_srm(
            observed_counts={"control": 990, "treatment": 1010},
            expected_fractions={"control": 0.5, "treatment": 0.5},
        )
        self.assertFalse(result["has_srm"])
        self.assertGreater(result["p_value"], 0.001)

    def test_planted_srm_detected(self):
        """
        Generator plants a ~45/55 split for 2000 users.
        Verify the real dataset's imbalance is flagged.
        """
        from src.data.generator import generate
        data = generate()
        counts = {}
        for a in data["assignments"]:
            counts[a["variant"]] = counts.get(a["variant"], 0) + 1
        result = check_srm(
            observed_counts=counts,
            expected_fractions={"control": 0.5, "treatment": 0.5},
        )
        self.assertTrue(result["has_srm"],
            f"Expected SRM with counts {counts}, p={result['p_value']:.4e}")

    def test_three_variant_srm(self):
        """Three-arm experiment with severe imbalance should detect SRM."""
        result = check_srm(
            observed_counts={"control": 500, "v1": 300, "v2": 100},
            expected_fractions={"control": 1/3, "v1": 1/3, "v2": 1/3},
        )
        self.assertTrue(result["has_srm"])
        self.assertEqual(result["df"], 2)

    def test_three_variant_balanced(self):
        """Three-arm experiment with equal counts should pass."""
        result = check_srm(
            observed_counts={"control": 500, "v1": 500, "v2": 500},
            expected_fractions={"control": 1/3, "v1": 1/3, "v2": 1/3},
        )
        self.assertFalse(result["has_srm"])

    def test_custom_threshold(self):
        """With a relaxed threshold (0.05), mild imbalance might be flagged."""
        result = check_srm(
            observed_counts={"control": 460, "treatment": 540},
            expected_fractions={"control": 0.5, "treatment": 0.5},
            threshold=0.05,
        )
        self.assertEqual(result["threshold"], 0.05)

    def test_output_keys_complete(self):
        """Result dict must contain all expected keys."""
        result = check_srm(
            observed_counts={"control": 500, "treatment": 500},
            expected_fractions={"control": 0.5, "treatment": 0.5},
        )
        for key in ("statistic", "p_value", "df", "threshold", "has_srm",
                    "observed", "expected", "note"):
            self.assertIn(key, result, f"Missing key: {key}")

    def test_p_value_in_unit_interval(self):
        result = check_srm(
            observed_counts={"control": 700, "treatment": 300},
            expected_fractions={"control": 0.5, "treatment": 0.5},
        )
        self.assertGreaterEqual(result["p_value"], 0.0)
        self.assertLessEqual(result["p_value"], 1.0)

    def test_chi2_statistic_positive(self):
        result = check_srm(
            observed_counts={"control": 600, "treatment": 400},
            expected_fractions={"control": 0.5, "treatment": 0.5},
        )
        self.assertGreater(result["statistic"], 0)

    def test_expected_counts_sum_to_total(self):
        obs = {"control": 450, "treatment": 550}
        result = check_srm(obs, {"control": 0.5, "treatment": 0.5})
        total_obs = sum(obs.values())
        total_exp = sum(result["expected"].values())
        self.assertAlmostEqual(total_exp, total_obs, delta=1.0)

    def test_unequal_expected_fractions(self):
        """Non-50/50 expected fractions (e.g., 70/30 holdout design)."""
        result = check_srm(
            observed_counts={"control": 700, "treatment": 300},
            expected_fractions={"control": 0.7, "treatment": 0.3},
        )
        self.assertFalse(result["has_srm"])
        self.assertGreater(result["p_value"], 0.001)


class TestSRMVsGroundTruth(unittest.TestCase):
    """Integration: use generated data and verify SRM flag matches planted truth."""

    def setUp(self):
        from src.data.generator import generate, GROUND_TRUTH
        self.data = generate()
        self.ground_truth = GROUND_TRUTH

    def test_srm_flag_matches_planted_ground_truth(self):
        counts = {}
        for a in self.data["assignments"]:
            counts[a["variant"]] = counts.get(a["variant"], 0) + 1
        result = check_srm(counts, {"control": 0.5, "treatment": 0.5})
        self.assertEqual(result["has_srm"], self.ground_truth["srm_planted"])

    def test_actual_fractions_match_planted_direction(self):
        """Treatment should be over-represented relative to 50/50."""
        counts = {}
        for a in self.data["assignments"]:
            counts[a["variant"]] = counts.get(a["variant"], 0) + 1
        total = sum(counts.values())
        trt_frac = counts["treatment"] / total
        self.assertGreater(trt_frac, 0.50)
