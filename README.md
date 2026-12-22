# Experiment Audit Workbench

> ⚠️ **Synthetic data** — not real user behavior or business results. Ground truth is planted; results match by design.

A systematic A/B experiment audit pipeline that separates validity checks from effect estimation, randomized inference from observational comparisons, and primary metrics from exploratory segment analysis.

---

## Stakeholder & Decision

**Who:** Product analyst deciding whether to ship a redesigned checkout flow.  
**Decision:** Ship to 100% / iterate / hold — based on validity checks, effect size, and segment behavior.  
**Experiment:** Checkout Flow Redesign | 2024-03-01 → 2024-03-14 | N = 2,000 users

---

## Audit Structure

The report runs checks in the order a disciplined analyst would:

```
[1] SRM Check          → validity gate (p < 0.001 threshold, Kohavi et al.)
[2] Funnel Analysis    → where in the funnel does the effect appear?
[3] Primary Metric     → z-test, 95% CI, Holm-Bonferroni correction
[4] CUPED              → variance reduction via pre-experiment covariate
[5] Revenue Metric     → Welch t-test + non-parametric bootstrap CI
[6] Segment Diagnostics → heterogeneous effects by user tier
[7] Pre-Experiment Balance → covariate balance check (independent SRM confirmation)
[8] Observational Layer → explicitly labeled non-causal comparisons
```

**Demo output:**
```
[1] ⚠ SRM DETECTED   χ²=29.77  p=4.87e-08
[3] Lift: +8.05 pp  95% CI: [+4.73, +11.38]  SIGNIFICANT (adj p=7.56e-06)
Verdict: ⚠ Do NOT ship — fix assignment mechanism and re-run.
Ground truth: +8.0pp planted, SRM planted=True
```

---

## Key Design Decisions

| Decision | Why |
|---|---|
| SRM threshold p < 0.001, not 0.05 | Industry standard (Kohavi et al.): SRM is a data-quality signal; false negatives are operationally costly |
| SQL for metric calculations | Auditable, reviewable by analysts who don't read Python; queries as named constants in `queries.py` |
| CUPED on pre-experiment purchases | Bias-free variance reduction; θ computed on pooled data; explicitly noted as invalid when SRM present |
| Observational section explicitly labeled | Prevents confusing `power_users convert at 26%` (self-selection) with a treatment effect |
| Bootstrap CI alongside parametric | Non-parametric robustness check for right-skewed revenue distribution |

---

## Running It

```bash
# Requires Python 3.10+ with numpy
PYTHONPATH=. python3 src/demo.py
```

No virtual environment needed — only numpy and stdlib.

---

## Tests

```bash
python3 -m unittest discover tests/ -v
# 104 tests
```

| File | What it tests |
|---|---|
| `test_srm.py` | SRM detection, 3-variant, threshold boundary, planted SRM |
| `test_inference.py` | z-test CI coverage, bootstrap concordance, CUPED variance reduction, Holm-Bonferroni |
| `test_funnel.py` | SQL funnel monotonicity, revenue correctness, segment coverage |
| `test_segment.py` | Pre-experiment imbalance detected, observational causal labels, HTE flag |
| `test_edge_cases.py` | Empty events, constant-value groups, edge p-values, full audit smoke test |

---

## Project Structure

```
src/
  data/generator.py          # 2000 users, biased assignment (45/55 actual split), planted +8pp lift
  sql/
    loader.py                # In-memory SQLite; query() → list[dict]
    queries.py               # Named SQL constants (FUNNEL_BY_VARIANT, SEGMENT_CONVERSION, ...)
  stats/
    inference.py             # SRM (chi² from scratch), z-test, Welch t-test, bootstrap, Holm-Bonferroni
    cuped.py                 # CUPED: Y_cuped = Y - θ(X - E[X]), θ on pooled data
  analysis/
    randomized.py            # RandomizedAnalysis: causal estimates from the experiment
    segment_diagnostics.py   # Segment balance, HTE, pre-experiment covariate balance
    observational.py         # ObservationalAnalysis: explicitly non-causal comparisons
  demo.py
docs/interview_walkthrough.md
showcase/index.html          # Static GitHub Pages-compatible visual walkthrough
```

---

## Interview Notes

- **Why separate randomized vs observational?** The most common analysis mistake is treating a segment comparison (power vs. new users) as a treatment effect. The code makes this impossible to confuse — different classes, different labels.
- **Why implement chi-square from scratch?** No scipy dependency. The regularized incomplete gamma function (Numerical Recipes) is ~30 lines and avoids a heavy import for a single test.
- **What's the verdict on this experiment?** SRM detected → do not ship. The directional effect is consistent (+8pp, revenue positive), but the assignment bug means power users are over-represented in treatment, inflating both the conversion lift and the pre-experiment engagement difference.
