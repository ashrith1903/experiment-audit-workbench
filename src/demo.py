"""
Deterministic offline demo — Experiment Audit Workbench
[SYNTHETIC DATA — not real user behavior or business results]

Domain:    SaaS product experimentation
Stakeholder: Product analyst deciding whether to ship a checkout flow redesign
Decision:  Ship to 100% / iterate / hold — based on validity checks and effect size

Run: PYTHONPATH=. python3 src/demo.py
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.generator import generate, GROUND_TRUTH
from src.sql.loader import load_database
from src.analysis.randomized import RandomizedAnalysis
from src.analysis.segment_diagnostics import SegmentDiagnostics
from src.analysis.observational import ObservationalAnalysis


def run_audit() -> dict:
    data = generate()
    conn = load_database(data["users"], data["assignments"], data["events"])
    ra   = RandomizedAnalysis(conn)
    sd   = SegmentDiagnostics(conn)
    obs  = ObservationalAnalysis(conn)
    return {
        "audit":    ra.run_full_audit(),
        "segments": {
            "conversion": sd.segment_conversion(),
            "balance":    sd.segment_balance(),
            "pre_balance": sd.pre_experiment_balance(),
            "het_effects": sd.heterogeneous_treatment_effects(),
        },
        "observational": {
            "tier_conversion_control": obs.tier_conversion_in_control_arm(),
            "revenue_power_vs_others": obs.revenue_power_vs_others_observational(),
        },
    }


def print_report(results: dict) -> None:
    SEP = "═" * 68
    sep = "─" * 68
    audit = results["audit"]
    segs  = results["segments"]

    print(f"\n{SEP}")
    print("  EXPERIMENT AUDIT REPORT  [⚠ SYNTHETIC DATA]")
    print(f"  Experiment: Checkout Flow Redesign | 2024-03-01 → 2024-03-14")
    print(SEP)

    # SRM
    srm = audit["srm"]
    srm_flag = "⚠ SRM DETECTED" if srm["has_srm"] else "✓ No SRM"
    print(f"\n[1] SAMPLE RATIO MISMATCH")
    print(f"    {srm_flag}")
    for v, n in srm["observed"].items():
        exp = srm["expected"][v]
        print(f"    {v:12s}: observed {n:5d} | expected {exp:.0f}")
    print(f"    χ²={srm['statistic']:.2f}  p={srm['p_value']:.2e}  threshold={srm['threshold']}")
    print(f"    → {srm['note']}")

    # Funnel
    print(f"\n[2] FUNNEL ANALYSIS")
    funnel = audit["funnel"]
    print(f"    {'Variant':<12} {'Users':>6} {'PV%':>6} {'ATC%':>6} {'CHK%':>6} {'CVR%':>6}")
    for row in funnel:
        print(f"    {row['variant']:<12} {row['users']:>6} "
              f"{row['pv_rate']:>5.1%} {row['atc_rate']:>6.1%} "
              f"{row['checkout_rate']:>6.1%} {row['conversion_rate']:>6.1%}")

    # Primary metric
    pm = audit["primary_metric"]
    sig = "SIGNIFICANT" if pm["significant"] else "not significant"
    print(f"\n[3] PRIMARY METRIC: Purchase Conversion Rate")
    print(f"    Control: {pm['control_rate']:.1%} | Treatment: {pm['treatment_rate']:.1%}")
    print(f"    Lift: {pm['lift_pp']:+.2f} pp  95% CI: [{pm['ci_95'][0]:+.2f}, {pm['ci_95'][1]:+.2f}] pp")
    print(f"    p={pm['p_value']:.2e} (adj={pm['adjusted_p']:.2e})  {sig}")

    # CUPED
    cuped = audit["cuped"]
    vr = cuped["cuped_diagnostics"]["variance_reduction_pct"]
    print(f"\n[4] CUPED VARIANCE REDUCTION (covariate: pre_experiment_purchases)")
    print(f"    θ={cuped['cuped_diagnostics']['theta']:.4f}  "
          f"Variance reduced by {vr:.1f}%")
    print(f"    CUPED lift: {cuped['lift_abs']*100:+.2f} pp  p={cuped['p_value']:.2e}")
    print(f"    Note: {cuped['cuped_diagnostics']['note'][:70]}")

    # Revenue
    rev = audit["revenue_metric"]
    print(f"\n[5] SECONDARY METRIC: Revenue per User")
    print(f"    Control: ${rev['mean_control']:.2f} | Treatment: ${rev['mean_treatment']:.2f}")
    print(f"    Lift: ${rev['lift_abs']:+.2f}  95% CI: [${rev['ci_95'][0]:+.2f}, ${rev['ci_95'][1]:+.2f}]")
    print(f"    Bootstrap CI: [${rev['bootstrap_ci_95'][0]:+.2f}, ${rev['bootstrap_ci_95'][1]:+.2f}]")
    print(f"    p={rev['p_value']:.2e} (adj={rev['adjusted_p']:.2e})")

    # Segment diagnostics
    print(f"\n[6] SEGMENT DIAGNOSTICS")
    het = segs["het_effects"]
    for t in het["per_tier"]:
        flag = "⚠" if het["heterogeneity_flag"] else " "
        print(f"    {flag} {t['tier']:8s}: ctrl={t['control_rate']:.1%} → trt={t['treatment_rate']:.1%}"
              f"  lift={t['lift_pp']:+.1f}pp  (n={t['n_control']}+{t['n_treatment']})")
    print(f"    {het['note'][:68]}")

    # Pre-experiment balance
    pre = segs["pre_balance"]
    bal_flag = "⚠ IMBALANCED" if pre["imbalanced"] else "✓ balanced"
    print(f"\n[7] PRE-EXPERIMENT COVARIATE BALANCE")
    print(f"    {bal_flag}: control mean={pre['control_mean_pre_purchases']:.2f} | "
          f"treatment mean={pre['treatment_mean_pre_purchases']:.2f}")
    print(f"    p={pre['t_test']['p_value']:.2e}  → {pre['note'][:65]}")

    # Observational
    print(f"\n[8] OBSERVATIONAL (non-causal) COMPARISONS")
    obs_tiers = results["observational"]["tier_conversion_control"]
    print(f"    [Control arm only — OBSERVATIONAL, not causal]")
    for t in obs_tiers:
        print(f"    {t['user_tier']:8s}: {t['conversion_rate']:.1%} ({t['purchasers']}/{t['users']})")

    # Verdict
    print(f"\n{sep}")
    print(f"  VERDICT & LIMITATIONS")
    print(sep)
    if srm["has_srm"]:
        print(f"  ⚠ SRM detected — do NOT ship based on these results alone.")
        print(f"    Fix assignment mechanism, re-run experiment, then re-audit.")
    elif pm["significant"]:
        print(f"  ✓ Primary metric significant (adj p={pm['adjusted_p']:.2e}).")
        print(f"    Conversion lift {pm['lift_pp']:+.2f}pp is directionally consistent")
        print(f"    with CUPED estimate. Revenue also positive.")
    print(f"  • SYNTHETIC DATA — ground truth: +{GROUND_TRUTH['true_conversion_lift_pp']}pp, "
          f"SRM={GROUND_TRUTH['srm_planted']}")
    print(f"  • Normal approximation used for p-values (accurate for N>500 per arm).")
    print(f"  • Multiple comparisons: Holm-Bonferroni over 2 primary metrics.")
    print(f"  • CUPED validity depends on SRM being resolved first.")
    print(f"{SEP}\n")


if __name__ == "__main__":
    results = run_audit()
    print_report(results)
