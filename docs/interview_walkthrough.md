# Interview Walkthrough — Experiment Audit Workbench

[⚠ SYNTHETIC DATA — results below are from a seeded random generator, not real user behavior]

---

## The Scenario

**Stakeholder:** Product analyst at a SaaS company.  
**Decision:** Ship the redesigned checkout flow to 100% of users, iterate, or hold?  
**Constraint:** Only 14 days of data; must decide before the next sprint.

---

## Q: Walk me through what you built and why.

The workbench audits an A/B experiment end-to-end, in the order a disciplined analyst would actually work:

1. **Validity first** — SRM check before any metric analysis. Metric estimates are meaningless if the assignment is broken.
2. **Funnel** — Understand *where* in the funnel the effect appears, not just the bottom-line conversion rate.
3. **Primary metric** — Two-proportion z-test with CI, corrected for multiple comparisons (Holm-Bonferroni over conversion + revenue).
4. **Variance reduction** — CUPED using pre-experiment purchases as a covariate to reduce noise without introducing bias.
5. **Segment diagnostics** — Heterogeneous effects by user tier; pre-experiment covariate balance check.
6. **Observational layer** — Explicitly labeled non-causal comparisons so a dashboard analyst isn't misled.

Each analysis layer has an explicit note about what can and cannot be concluded from it.

---

## Q: What is SRM and why does your threshold differ from a standard p < 0.05?

**Sample Ratio Mismatch (SRM)** is when the observed ratio of users across variants deviates from the intended ratio (here, 50/50). It's a data-quality signal, not a scientific hypothesis test.

The industry standard (Kohavi et al. 2020, *Trustworthy Online Controlled Experiments*) uses **p < 0.001**, not 0.05, because:
- False negatives (failing to detect a real SRM) are operationally costly — you'd ship a decision based on a corrupted experiment.
- Large experiments have huge power; real SRMs produce p ≈ 10⁻⁸ or lower.
- A "borderline" p = 0.03 SRM is almost certainly noise, not a bug, so p < 0.001 avoids unnecessary investigations.

In the synthetic data, the planted SRM gives χ² = 29.77, p ≈ 4.87 × 10⁻⁸ — unambiguous.

---

## Q: How does CUPED work and when would it fail?

CUPED regresses out a pre-experiment covariate X from the outcome Y:

```
Y_cuped = Y - θ · (X - E[X])    where    θ = Cov(Y, X) / Var(X)
```

**Why it's bias-free:** X is measured before the experiment, so it's independent of treatment assignment by design. Subtracting `θ · X` doesn't change the expected treatment effect; it only reduces variance.

**When it fails:**
1. **SRM** — If assignment is biased, X is *not* independent of treatment. CUPED's variance reduction estimate may be inflated, and the adjusted p-value is unreliable.
2. **Post-experiment covariate** — If X is measured during the experiment, it may be on the causal path and subtracting it introduces bias (a form of collider bias).
3. **Wrong covariate** — If Corr(Y, X) ≈ 0, θ ≈ 0 and CUPED gives no benefit.

Here, pre_experiment_purchases has low correlation with binary conversion (θ = 0.009), giving only ~0.9% variance reduction — which is accurate and honest to report.

---

## Q: Why separate randomized vs observational sections?

The critical failure mode in experiment analysis is **confusing observational comparisons with causal estimates**.

| | Randomized Section | Observational Section |
|---|---|---|
| Assignment | Randomly assigned (by the experiment) | Self-selected (user tier, region, etc.) |
| Comparison | Treatment vs. control within the experiment | Power vs. non-power users, control arm only |
| Interpretation | Causal (conditional on valid assignment) | Associational only |

A common mistake: "power users convert at 26% vs 11% for new users → the new checkout especially benefits power users." That's false. The 26% vs 11% gap exists because power users *are* higher-intent buyers, regardless of which variant they saw. The experiment can only speak to what changed *within* each group.

---

## Q: What are the limitations of this analysis?

1. **SRM is present** — Effect estimates are directionally consistent with ground truth (+8pp planted), but should not be used to make a ship decision. The assignment mechanism must be fixed and the experiment re-run.
2. **CUPED validity is compromised** — Because SRM means the covariate isn't balanced across arms, CUPED's bias-free property may not hold.
3. **Normal approximation** — P-values use a normal (not t) approximation. Valid for N > 500 per arm, which we have.
4. **Heterogeneous effects flagged** — Power users show a negative lift (−2.1pp) while new users show +11pp. This warrants investigation before a uniform rollout, even if the overall effect is positive.
5. **Single experiment window** — 14 days may miss novelty effects or seasonal variation.

---

## Q: What would you do next if the SRM were resolved?

1. Re-run the experiment with a fixed assignment mechanism.
2. Verify CUPED covariate balance after re-run.
3. Investigate the power-user negative lift — is it real or an artifact of the previous SRM?
4. If lift is confirmed, consider a staged rollout to new/regular users first.

---

## Ground Truth (Synthetic Data)

| Parameter | Planted Value | Recovered Value |
|---|---|---|
| Nominal split | 50/50 | — |
| Actual split | 45/55 (control/treatment) | 44/56 |
| SRM | Yes | Detected (p = 4.87e-08) |
| True conversion lift | +8.0 pp | +8.05 pp |
| Revenue lift per user | ~$4.20 | $3.53 (95% CI: $1.95–$5.12) |
