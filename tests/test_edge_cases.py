"""
Edge-case and boundary tests.

Covers: empty event sets, single-user groups, Holm-Bonferroni with identical
p-values, bootstrap with zero-variance data, SRM with exact expected counts,
CUPED with zero-variance covariate, and the full audit pipeline on minimal data.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
import numpy as np

from src.stats.inference import (
    check_srm, two_proportion_z_test, welch_t_test, bootstrap_ci, holm_bonferroni,
)
from src.stats.cuped import apply_cuped
from src.sql.loader import load_database, query


class TestSRMEdgeCases(unittest.TestCase):

    def test_exact_expected_counts_zero_statistic(self):
        """When observed == expected exactly, chi2 should be 0 and p ≈ 1."""
        result = check_srm(
            observed_counts={"control": 500, "treatment": 500},
            expected_fractions={"control": 0.5, "treatment": 0.5},
        )
        self.assertAlmostEqual(result["statistic"], 0.0, places=5)
        self.assertGreater(result["p_value"], 0.999)

    def test_one_variant_much_smaller(self):
        """Extreme ratio should produce very low p-value."""
        result = check_srm(
            observed_counts={"control": 50, "treatment": 950},
            expected_fractions={"control": 0.5, "treatment": 0.5},
        )
        self.assertTrue(result["has_srm"])
        self.assertLess(result["p_value"], 1e-100)


class TestZTestEdgeCases(unittest.TestCase):

    def test_zero_lift(self):
        result = two_proportion_z_test(
            n_control=1000, n_treatment=1000,
            x_control=200, x_treatment=200,
        )
        self.assertAlmostEqual(result["lift_pp"], 0.0, places=5)
        self.assertAlmostEqual(result["z_stat"], 0.0, places=5)
        self.assertAlmostEqual(result["p_value"], 1.0, delta=0.01)

    def test_full_conversion_control(self):
        """Control = 100% conversion — should not crash."""
        result = two_proportion_z_test(
            n_control=100, n_treatment=100,
            x_control=100, x_treatment=90,
        )
        self.assertIsInstance(result["p_value"], float)

    def test_zero_treatment_conversions(self):
        result = two_proportion_z_test(
            n_control=500, n_treatment=500,
            x_control=50, x_treatment=0,
        )
        self.assertLess(result["lift_pp"], 0)


class TestWelchEdgeCases(unittest.TestCase):

    def test_equal_means_p_near_one(self):
        rng = np.random.default_rng(0)
        c = rng.normal(5.0, 1.0, 1000).tolist()
        t = rng.normal(5.0, 1.0, 1000).tolist()
        result = welch_t_test(c, t)
        self.assertFalse(result["significant"])

    def test_very_large_lift_highly_significant(self):
        # Needs nonzero variance — use tiny noise around very different means
        rng = np.random.default_rng(5)
        c = (rng.normal(1.0, 0.01, 500)).tolist()
        t = (rng.normal(100.0, 0.01, 500)).tolist()
        result = welch_t_test(c, t)
        self.assertTrue(result["significant"])
        self.assertLess(result["p_value"], 1e-10)

    def test_different_sample_sizes(self):
        rng = np.random.default_rng(1)
        c = rng.normal(0.0, 1.0, 300).tolist()
        t = rng.normal(0.5, 1.0, 700).tolist()
        result = welch_t_test(c, t)
        self.assertIn("df", result)
        self.assertGreater(result["df"], 0)


class TestBootstrapEdgeCases(unittest.TestCase):

    def test_zero_variance_groups(self):
        """Both groups have same constant value → CI contains 0."""
        c = [5.0] * 200
        t = [5.0] * 200
        lo, hi = bootstrap_ci(c, t, n_bootstrap=200, seed=0)
        self.assertLessEqual(lo, 0.0)
        self.assertGreaterEqual(hi, 0.0)

    def test_different_seeds_different_results(self):
        rng = np.random.default_rng(10)
        c = rng.normal(0.0, 1.0, 100).tolist()
        t = rng.normal(0.5, 1.0, 100).tolist()
        lo1, hi1 = bootstrap_ci(c, t, n_bootstrap=200, seed=1)
        lo2, hi2 = bootstrap_ci(c, t, n_bootstrap=200, seed=2)
        # Different seeds → different values (with overwhelming probability)
        different = (lo1 != lo2) or (hi1 != hi2)
        self.assertTrue(different, "Different seeds should give different bootstrap results")


class TestHolmEdgeCases(unittest.TestCase):

    def test_all_identical_p_values(self):
        """All identical p-values: adjusted = p × n, capped at 1."""
        raw = [0.1, 0.1, 0.1]
        adj = holm_bonferroni(raw)
        expected = min(0.1 * 3, 1.0)
        for a in adj:
            self.assertAlmostEqual(a, expected, places=10)

    def test_empty_list_returns_empty(self):
        self.assertEqual(holm_bonferroni([]), [])

    def test_already_ordered_input(self):
        raw = [0.001, 0.01, 0.05]
        adj = holm_bonferroni(raw)
        self.assertEqual(len(adj), 3)
        # Smallest p gets smallest adjustment
        self.assertLessEqual(adj[0], adj[2])

    def test_pvalue_of_one_stays_one(self):
        adj = holm_bonferroni([1.0, 0.5])
        for a in adj:
            self.assertLessEqual(a, 1.0)


class TestCUPEDEdgeCases(unittest.TestCase):

    def test_zero_variance_covariate(self):
        """Constant covariate → θ should be 0, no variance change."""
        rng = np.random.default_rng(0)
        c_y = rng.normal(0.0, 1.0, 200)
        t_y = rng.normal(0.5, 1.0, 200)
        c_x = np.ones(200)
        t_x = np.ones(200)
        t_cuped, c_cuped, diag = apply_cuped(t_y, c_y, t_x, c_x)
        self.assertAlmostEqual(diag["theta"], 0.0, places=5)

    def test_output_length_preserved(self):
        rng = np.random.default_rng(1)
        n_c, n_t = 100, 150
        c_y = rng.normal(0, 1, n_c)
        t_y = rng.normal(0, 1, n_t)
        c_x = rng.normal(2, 0.5, n_c)
        t_x = rng.normal(2, 0.5, n_t)
        t_cuped, c_cuped, _ = apply_cuped(t_y, c_y, t_x, c_x)
        self.assertEqual(len(t_cuped), n_t)
        self.assertEqual(len(c_cuped), n_c)


class TestEmptyEventsDatabase(unittest.TestCase):
    """When no events are present, funnel should return zeros and not crash."""

    def setUp(self):
        import random
        rng = random.Random(0)
        self.users = [
            {"user_id": i, "user_tier": "regular", "region": "NA",
             "days_since_signup": 30, "pre_experiment_purchases": 1}
            for i in range(1, 21)
        ]
        self.assignments = [
            {"user_id": u["user_id"],
             "variant": "control" if u["user_id"] <= 10 else "treatment",
             "assignment_timestamp": "2024-03-01T00:00:00Z",
             "pre_experiment_purchases": 1}
            for u in self.users
        ]
        self.conn = load_database(self.users, self.assignments, events=[])

    def test_no_events_zero_conversions(self):
        from src.sql import queries as Q
        rows = query(self.conn, Q.FUNNEL_BY_VARIANT)
        for r in rows:
            self.assertEqual(r["purchases"], 0)

    def test_no_events_no_revenue(self):
        from src.sql import queries as Q
        rows = query(self.conn, Q.REVENUE_PER_USER)
        for r in rows:
            self.assertEqual(r["total_revenue"], 0)

    def test_no_events_purchases_by_user_all_zero(self):
        from src.sql import queries as Q
        rows = query(self.conn, Q.PURCHASES_BY_USER)
        for r in rows:
            self.assertEqual(r["converted"], 0)
            self.assertEqual(r["revenue"], 0.0)


class TestFullAuditSmoke(unittest.TestCase):
    """Smoke test: full audit pipeline runs without error on generated data."""

    def test_full_audit_runs(self):
        from src.data.generator import generate
        from src.sql.loader import load_database
        from src.analysis.randomized import RandomizedAnalysis

        data = generate()
        conn = load_database(data["users"], data["assignments"], data["events"])
        ra = RandomizedAnalysis(conn)
        audit = ra.run_full_audit()

        self.assertIn("srm", audit)
        self.assertIn("funnel", audit)
        self.assertIn("primary_metric", audit)
        self.assertIn("revenue_metric", audit)
        self.assertIn("cuped", audit)
        # Holm-Bonferroni applied
        self.assertIn("adjusted_p", audit["primary_metric"])
        self.assertIn("adjusted_p", audit["revenue_metric"])

    def test_primary_metric_significant_despite_srm(self):
        """
        Even with SRM, the planted effect is so large that significance fires.
        The audit's job is to report SRM AND report the metric — both should be true.
        """
        from src.data.generator import generate
        from src.sql.loader import load_database
        from src.analysis.randomized import RandomizedAnalysis

        data = generate()
        conn = load_database(data["users"], data["assignments"], data["events"])
        ra = RandomizedAnalysis(conn)
        audit = ra.run_full_audit()

        self.assertTrue(audit["srm"]["has_srm"])
        self.assertTrue(audit["primary_metric"]["significant"])


if __name__ == "__main__":
    unittest.main()
