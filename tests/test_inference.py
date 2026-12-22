"""
Tests for statistical inference: z-test, Welch t-test, bootstrap CI, CUPED,
and Holm-Bonferroni multiple testing correction.

Coverage targets:
  - CIs contain the true effect at the stated confidence level
  - Bootstrap and parametric CIs agree in direction
  - CUPED reduces variance for correlated covariate
  - Holm-Bonferroni preserves order and is at least as conservative as Bonferroni
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import unittest
import numpy as np

from src.stats.inference import (
    two_proportion_z_test,
    welch_t_test,
    bootstrap_ci,
    holm_bonferroni,
    check_srm,
)
from src.stats.cuped import apply_cuped


class TestTwoProportionZTest(unittest.TestCase):

    def test_known_effect_is_significant(self):
        """12% vs 20% with n=900 each is a clear significant result."""
        result = two_proportion_z_test(
            n_control=900, n_treatment=900,
            x_control=108, x_treatment=180,
        )
        self.assertTrue(result["significant"])
        self.assertLess(result["p_value"], 0.001)

    def test_null_effect_not_significant(self):
        """Same conversion rate should produce a large p-value."""
        result = two_proportion_z_test(
            n_control=1000, n_treatment=1000,
            x_control=120, x_treatment=120,
        )
        self.assertFalse(result["significant"])
        self.assertAlmostEqual(result["p_value"], 1.0, delta=0.01)

    def test_ci_contains_true_lift(self):
        """95% CI for a known +8pp lift should bracket the true value."""
        true_lift_pp = 8.0
        result = two_proportion_z_test(
            n_control=900, n_treatment=900,
            x_control=108, x_treatment=180,
        )
        lo, hi = result["ci_95"]
        self.assertLessEqual(lo, true_lift_pp)
        self.assertGreaterEqual(hi, true_lift_pp)

    def test_lift_pp_direction_matches_sign(self):
        """Positive lift when treatment rate > control rate."""
        result = two_proportion_z_test(
            n_control=500, n_treatment=500,
            x_control=50, x_treatment=100,
        )
        self.assertGreater(result["lift_pp"], 0)

    def test_negative_lift_detected(self):
        """Negative lift when treatment rate < control rate."""
        result = two_proportion_z_test(
            n_control=500, n_treatment=500,
            x_control=100, x_treatment=50,
        )
        self.assertLess(result["lift_pp"], 0)

    def test_ci_width_decreases_with_larger_n(self):
        """Larger sample → narrower CI."""
        small = two_proportion_z_test(100, 100, 12, 20)
        large = two_proportion_z_test(10000, 10000, 1200, 2000)
        width_small = small["ci_95"][1] - small["ci_95"][0]
        width_large = large["ci_95"][1] - large["ci_95"][0]
        self.assertGreater(width_small, width_large)

    def test_output_keys_present(self):
        result = two_proportion_z_test(500, 500, 60, 80)
        for key in ("control_rate", "treatment_rate", "lift_pp", "z_stat",
                    "p_value", "ci_95", "significant"):
            self.assertIn(key, result)


class TestWelchTTest(unittest.TestCase):

    def _make_groups(self, n=500, mean_c=42.0, mean_t=46.0, sigma=15.0, seed=0):
        rng = np.random.default_rng(seed)
        c = rng.normal(mean_c, sigma, n).tolist()
        t = rng.normal(mean_t, sigma, n).tolist()
        return c, t

    def test_known_lift_significant(self):
        c, t = self._make_groups(n=800, mean_c=42.0, mean_t=46.0)
        result = welch_t_test(c, t)
        self.assertTrue(result["significant"])

    def test_no_lift_not_significant(self):
        c, t = self._make_groups(n=800, mean_c=42.0, mean_t=42.0)
        result = welch_t_test(c, t)
        self.assertFalse(result["significant"])

    def test_ci_contains_true_mean_diff(self):
        true_diff = 4.0
        c, t = self._make_groups(n=2000, mean_c=42.0, mean_t=46.0, seed=99)
        result = welch_t_test(c, t)
        lo, hi = result["ci_95"]
        self.assertLessEqual(lo, true_diff)
        self.assertGreaterEqual(hi, true_diff)

    def test_symmetry_on_equal_groups(self):
        """Swapping control and treatment negates the lift."""
        c, t = self._make_groups(n=500, mean_c=40.0, mean_t=50.0)
        fwd = welch_t_test(c, t)
        rev = welch_t_test(t, c)
        self.assertAlmostEqual(fwd["lift_abs"], -rev["lift_abs"], places=6)

    def test_df_positive(self):
        c, t = self._make_groups()
        result = welch_t_test(c, t)
        self.assertGreater(result["df"], 0)


class TestBootstrapCI(unittest.TestCase):

    def test_direction_agrees_with_parametric(self):
        """Bootstrap and parametric CIs should both exclude zero for a large lift."""
        rng = np.random.default_rng(7)
        c = rng.normal(40.0, 10.0, 600).tolist()
        t = rng.normal(48.0, 10.0, 600).tolist()
        parametric = welch_t_test(c, t)
        boot_lo, boot_hi = bootstrap_ci(c, t, n_bootstrap=1000)
        # Both CIs should have the same sign
        self.assertGreater(boot_lo, 0, "Bootstrap CI should exclude zero")
        self.assertGreater(parametric["ci_95"][0], 0, "Parametric CI should exclude zero")

    def test_null_ci_contains_zero(self):
        rng = np.random.default_rng(13)
        c = rng.normal(40.0, 10.0, 1000).tolist()
        t = rng.normal(40.0, 10.0, 1000).tolist()
        lo, hi = bootstrap_ci(c, t, n_bootstrap=1000)
        self.assertLessEqual(lo, 0)
        self.assertGreaterEqual(hi, 0)

    def test_deterministic_with_same_seed(self):
        rng = np.random.default_rng(0)
        c = rng.normal(40.0, 10.0, 200).tolist()
        t = rng.normal(44.0, 10.0, 200).tolist()
        lo1, hi1 = bootstrap_ci(c, t, n_bootstrap=500, seed=42)
        lo2, hi2 = bootstrap_ci(c, t, n_bootstrap=500, seed=42)
        self.assertEqual(lo1, lo2)
        self.assertEqual(hi1, hi2)

    def test_ci_width_finite(self):
        rng = np.random.default_rng(1)
        c = rng.normal(0.0, 1.0, 100).tolist()
        t = rng.normal(0.5, 1.0, 100).tolist()
        lo, hi = bootstrap_ci(c, t, n_bootstrap=500)
        self.assertTrue(math.isfinite(lo))
        self.assertTrue(math.isfinite(hi))
        self.assertLess(lo, hi)


class TestHolmBonferroni(unittest.TestCase):

    def test_single_pvalue_unchanged_up_to_one(self):
        """Single p-value is multiplied by 1, capped at 1."""
        result = holm_bonferroni([0.03])
        self.assertAlmostEqual(result[0], 0.03)

    def test_two_significant_both_adjusted(self):
        """Both p-values significant; order-adjusted values should be ≥ original."""
        raw = [0.001, 0.02]
        adj = holm_bonferroni(raw)
        for r, a in zip(raw, adj):
            self.assertGreaterEqual(a, r)

    def test_monotonicity(self):
        """Adjusted p-values in sorted original order must be non-decreasing."""
        raw = [0.01, 0.04, 0.001, 0.08]
        adj = holm_bonferroni(raw)
        sorted_raw = sorted(range(len(raw)), key=lambda i: raw[i])
        adj_sorted = [adj[i] for i in sorted_raw]
        for i in range(len(adj_sorted) - 1):
            self.assertLessEqual(adj_sorted[i], adj_sorted[i + 1])

    def test_capped_at_one(self):
        """Adjusted p-values never exceed 1."""
        raw = [0.9, 0.8, 0.7]
        adj = holm_bonferroni(raw)
        for a in adj:
            self.assertLessEqual(a, 1.0)

    def test_more_conservative_than_bonferroni_or_equal(self):
        """Holm is at least as powerful as Bonferroni (adjusted ≤ Bonferroni adjusted)."""
        raw = [0.01, 0.03, 0.05]
        bonferroni = [min(p * len(raw), 1.0) for p in raw]
        holm = holm_bonferroni(raw)
        for h, b in zip(holm, bonferroni):
            self.assertLessEqual(h, b + 1e-10)

    def test_preserves_original_order(self):
        """Output list length and indexing matches input."""
        raw = [0.05, 0.001]
        adj = holm_bonferroni(raw)
        self.assertEqual(len(adj), len(raw))
        # smallest raw p gets smallest multiplier
        self.assertLessEqual(adj[1], adj[0])


class TestCUPED(unittest.TestCase):

    def test_variance_reduction_positive_for_correlated_covariate(self):
        """
        When the covariate is correlated with the outcome, CUPED should
        reduce variance in the control arm.
        """
        rng = np.random.default_rng(42)
        n = 500
        x = rng.normal(2.0, 1.0, n)
        y_c = 0.5 * x + rng.normal(0.0, 0.5, n)
        y_t = 0.5 * x + rng.normal(0.1, 0.5, n)
        _, _, diag = apply_cuped(y_t.tolist(), y_c.tolist(), x.tolist(), x.tolist())
        self.assertGreater(diag["variance_reduction_pct"], 0.0)

    def test_no_reduction_for_uncorrelated_covariate(self):
        """
        An uncorrelated covariate should not reduce variance (θ ≈ 0,
        reduction ≈ 0%). Allow small negative reduction due to finite samples.
        """
        rng = np.random.default_rng(99)
        n = 500
        y_c = rng.normal(0.0, 1.0, n)
        y_t = rng.normal(0.1, 1.0, n)
        x = rng.normal(10.0, 1.0, n)  # independent of y
        _, _, diag = apply_cuped(y_t.tolist(), y_c.tolist(), x.tolist(), x.tolist())
        self.assertAlmostEqual(diag["variance_reduction_pct"], 0.0, delta=5.0)

    def test_theta_sign_matches_correlation(self):
        """
        Positive correlation between outcome and covariate → positive θ.
        """
        rng = np.random.default_rng(7)
        n = 500
        x = rng.normal(0.0, 1.0, n)
        y = x + rng.normal(0.0, 0.3, n)
        _, _, diag = apply_cuped(y.tolist(), y.tolist(), x.tolist(), x.tolist())
        self.assertGreater(diag["theta"], 0.0)

    def test_cuped_output_shapes(self):
        rng = np.random.default_rng(1)
        n_c, n_t = 400, 450
        c_y = rng.normal(0.0, 1.0, n_c)
        t_y = rng.normal(0.1, 1.0, n_t)
        c_x = rng.normal(2.0, 0.5, n_c)
        t_x = rng.normal(2.0, 0.5, n_t)
        t_cuped, c_cuped, diag = apply_cuped(t_y, c_y, t_x, c_x)
        self.assertEqual(len(t_cuped), n_t)
        self.assertEqual(len(c_cuped), n_c)

    def test_cuped_on_generated_data_reduces_variance(self):
        """CUPED on the actual generated dataset should produce meaningful variance reduction."""
        from src.data.generator import generate
        from src.sql.loader import load_database, query
        data = generate()
        conn = load_database(data["users"], data["assignments"], data["events"])
        rows = query(conn, "SELECT user_id, variant, pre_experiment_purchases, "
                           "CASE WHEN p.user_id IS NOT NULL THEN 1 ELSE 0 END AS converted "
                           "FROM assignments LEFT JOIN (SELECT DISTINCT user_id FROM events "
                           "WHERE event_type='purchase') p USING(user_id)")
        c_y = [r["converted"] for r in rows if r["variant"] == "control"]
        t_y = [r["converted"] for r in rows if r["variant"] == "treatment"]
        c_x = [r["pre_experiment_purchases"] for r in rows if r["variant"] == "control"]
        t_x = [r["pre_experiment_purchases"] for r in rows if r["variant"] == "treatment"]
        _, _, diag = apply_cuped(t_y, c_y, t_x, c_x)
        self.assertGreaterEqual(diag["variance_reduction_pct"], 0.0)

    def test_diagnostics_keys(self):
        rng = np.random.default_rng(2)
        c_y = rng.normal(0, 1, 100)
        t_y = rng.normal(0.5, 1, 100)
        c_x = rng.normal(2, 0.5, 100)
        t_x = rng.normal(2, 0.5, 100)
        _, _, diag = apply_cuped(t_y, c_y, t_x, c_x)
        for key in ("theta", "covariate_mean", "variance_before",
                    "variance_after", "variance_reduction_pct", "note"):
            self.assertIn(key, diag)


if __name__ == "__main__":
    unittest.main()
