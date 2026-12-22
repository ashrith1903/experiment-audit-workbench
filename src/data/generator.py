"""
Synthetic A/B experiment data generator.
[SYNTHETIC DATA — not real user behavior or business results]

Stakeholder: product analyst / growth team at a SaaS company deciding
whether to ship a redesigned checkout flow to 100% of users.
Decision inputs: did the test run correctly (SRM), did conversion improve,
are there heterogeneous effects by user segment, can we trust the revenue lift?

Planted ground truth (documented here, NOT exposed to the analysis modules):
  - Nominal split: 50/50
  - Actual split: 45/55 (control/treatment) — planted SRM
  - True conversion lift: +8 percentage points (control 12%, treatment 20%)
  - True revenue lift per user: ~$4.20
  - Pre-experiment balance: power users are over-represented in treatment
    (a consequence of the biased assignment process)
"""
from __future__ import annotations
import json
import math
import random
from pathlib import Path

SEED = 42
N_USERS = 2000
EXPERIMENT_START = "2024-03-01"
EXPERIMENT_END   = "2024-03-14"

# True fractions (SRM planted: treatment gets 55%)
TRUE_CONTROL_FRAC   = 0.45
TRUE_TREATMENT_FRAC = 0.55

# True conversion rates
TRUE_CONTROL_CONVERSION   = 0.12
TRUE_TREATMENT_CONVERSION = 0.20

GROUND_TRUTH = {
    "n_users": N_USERS,
    "nominal_split": "50/50",
    "actual_control_frac": TRUE_CONTROL_FRAC,
    "actual_treatment_frac": TRUE_TREATMENT_FRAC,
    "srm_planted": True,
    "true_conversion_lift_pp": 8.0,
    "true_revenue_lift_per_user": 4.20,
    "note": "Assignment bug caused treatment over-representation. "
            "Power users disproportionately assigned to treatment.",
}


def _days_between(start: str, end: str) -> int:
    from datetime import date
    s = date.fromisoformat(start)
    e = date.fromisoformat(end)
    return (e - s).days


def generate(output_dir: str | Path | None = None) -> dict[str, list[dict]]:
    """
    Returns dict with keys: 'users', 'assignments', 'events'.
    If output_dir is given, also writes CSV files there.
    """
    rng = random.Random(SEED)
    days = _days_between(EXPERIMENT_START, EXPERIMENT_END)

    # ── Users ────────────────────────────────────────────────────────────────
    tiers = ["new", "regular", "power"]
    tier_weights = [0.40, 0.45, 0.15]
    tier_prior_purchases = {"new": 0.5, "regular": 2.1, "power": 5.8}

    users: list[dict] = []
    for uid in range(1, N_USERS + 1):
        tier = rng.choices(tiers, weights=tier_weights)[0]
        lam = tier_prior_purchases[tier]
        # Poisson via sum of exponentials (stdlib only)
        pre_purchases = sum(1 for _ in range(30) if rng.random() < lam / 30)
        users.append({
            "user_id": uid,
            "user_tier": tier,
            "region": rng.choices(["NA", "EU", "APAC"], weights=[0.50, 0.30, 0.20])[0],
            "days_since_signup": int(rng.expovariate(1 / 180)),
            "pre_experiment_purchases": pre_purchases,
        })

    # ── Assignment ───────────────────────────────────────────────────────────
    # Biased assignment: power users are more likely to get treatment
    # (simulates a cookie-based assignment bug that over-assigns heavy users)
    assignments: list[dict] = []
    rng_assign = random.Random(SEED + 1)

    def assign_seconds() -> int:
        return int(rng_assign.uniform(0, days * 86400))

    for u in users:
        # Power users get a tilted coin: 65% chance treatment
        if u["user_tier"] == "power":
            variant = "treatment" if rng_assign.random() < 0.65 else "control"
        else:
            # Regular/new users: 53% treatment (mild bias from the bug)
            variant = "treatment" if rng_assign.random() < 0.53 else "control"

        ts_offset = assign_seconds()
        h, rem = divmod(ts_offset, 3600)
        m, s = divmod(rem, 60)
        day_offset = ts_offset // 86400
        from datetime import date, timedelta
        assigned_date = date.fromisoformat(EXPERIMENT_START) + timedelta(days=day_offset)
        assignments.append({
            "user_id": u["user_id"],
            "variant": variant,
            "assignment_timestamp": f"{assigned_date}T{h%24:02d}:{m:02d}:{s:02d}Z",
            "pre_experiment_purchases": u["pre_experiment_purchases"],
        })

    variant_map = {a["user_id"]: a["variant"] for a in assignments}

    # ── Events ───────────────────────────────────────────────────────────────
    # Funnel: page_view → add_to_cart → checkout_started → purchase
    # True conversion rates differ by variant.
    control_purchase_rate   = TRUE_CONTROL_CONVERSION
    treatment_purchase_rate = TRUE_TREATMENT_CONVERSION

    rng_events = random.Random(SEED + 2)
    events: list[dict] = []
    event_id = 1

    def ts_after_assign(uid: int) -> str:
        a = next(a for a in assignments if a["user_id"] == uid)
        from datetime import datetime, timedelta
        base = datetime.fromisoformat(a["assignment_timestamp"].rstrip("Z"))
        offset_h = rng_events.uniform(0.5, 72)
        t = base + timedelta(hours=offset_h)
        exp_end = datetime.fromisoformat(EXPERIMENT_END + "T23:59:59")
        if t > exp_end:
            t = exp_end
        return t.strftime("%Y-%m-%dT%H:%M:%SZ")

    for u in users:
        uid = u["user_id"]
        variant = variant_map[uid]
        purchase_rate = treatment_purchase_rate if variant == "treatment" else control_purchase_rate

        # Page view: everyone gets at least one
        n_pv = rng_events.randint(1, 12)
        for _ in range(n_pv):
            events.append({"event_id": event_id, "user_id": uid,
                           "event_type": "page_view", "timestamp": ts_after_assign(uid),
                           "metadata_json": "{}"})
            event_id += 1

        # Add to cart: 35% control, 42% treatment
        atc_rate = 0.42 if variant == "treatment" else 0.35
        if rng_events.random() < atc_rate:
            events.append({"event_id": event_id, "user_id": uid,
                           "event_type": "add_to_cart", "timestamp": ts_after_assign(uid),
                           "metadata_json": "{}"})
            event_id += 1

            # Checkout started: 70% of add_to_cart
            if rng_events.random() < 0.70:
                events.append({"event_id": event_id, "user_id": uid,
                               "event_type": "checkout_started",
                               "timestamp": ts_after_assign(uid), "metadata_json": "{}"})
                event_id += 1

        # Purchase: drawn directly from true conversion rate (not strictly funnel-gated
        # so the funnel and top-line rates are consistent but not perfectly nested)
        if rng_events.random() < purchase_rate:
            # Revenue: log-normal, mean≈42, sigma=0.4
            mu_log = math.log(42) - 0.5 * 0.4**2
            u_std = rng_events.gauss(0, 1)
            revenue = round(math.exp(mu_log + 0.4 * u_std), 2)
            events.append({"event_id": event_id, "user_id": uid,
                           "event_type": "purchase", "timestamp": ts_after_assign(uid),
                           "metadata_json": json.dumps({"revenue": revenue})})
            event_id += 1

    if output_dir:
        import csv
        p = Path(output_dir)
        p.mkdir(parents=True, exist_ok=True)

        def write_csv(name: str, rows: list[dict]) -> None:
            if not rows:
                return
            with open(p / name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(rows)

        write_csv("users.csv", users)
        write_csv("assignments.csv", assignments)
        write_csv("events.csv", events)

    return {"users": users, "assignments": assignments, "events": events}
