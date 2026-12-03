"""Policy comparison & recommendation for a customer profile.

Score (0-100) = weighted mix of
  affordability  - premium vs budget
  coverage       - sum insured adequacy for age, PED waiting (if relevant), co-pay at your age, room cap, CSR, network
  clause safety  - hidden-clause severity, weighted by how relevant each clause is to YOU (age, health, sex, region)
  fairness       - ML audit of the policy's own premiums on a 4000-person population: same risk should cost the same
"""
import numpy as np
import pandas as pd
from .clauses import analyze, risk_score
from .data_gen import generate
from .fairness import add_age_group, group_gaps
from .policies import POLICIES

WEIGHTS = dict(affordability=.30, coverage=.25, clause_safety=.25, fairness=.20)
_POP = None


def policy_fairness(policy):
    """ML fairness audit of a policy's rating: worst group gap in excess loading (same risk, different price)."""
    global _POP
    if _POP is None:
        _POP = add_age_group(generate(4000, seed=7))
    d = _POP.assign(premium=policy.premium_for(_POP))
    gaps = group_gaps(d, "premium", ["sex", "region", "income_band", "age_group"])
    score = float(np.clip(100 - 400 * np.mean(list(gaps.values())) - 200 * max(gaps.values()), 0, 100))
    return score, gaps


def _relevance(tag, p):
    match = dict(all=True, senior=p["age"] >= 55, female=p["sex"] == "Female", rural=p["region"] == "Rural",
                 pre_existing=bool(p["pre_existing"]) or p["age"] >= 45)[tag]
    return 1.0 if tag == "all" else (2.0 if match else .4)


def score_policy(pol, p, w=WEIGHTS):
    prem = pol.premium(p["age"], p["sex"], p["bmi"], p["smoker"], p["pre_existing"], p["region"])
    ratio = prem / p["budget"]
    afford = float(np.clip((1.5 - ratio) / .8 * 100, 0, 100))

    need = 500000 if p["age"] < 35 else 1000000 if p["age"] < 50 else 1500000
    parts = [(30, min(100, pol.sum_insured / need * 100)),
             (15, 100 - (pol.copay_pct * 3 if p["age"] >= pol.copay_from_age else 0)),
             (10, 40 if pol.room_rent_capped else 100),
             (10, np.clip((pol.claim_settlement_ratio - 80) / 18 * 100, 0, 100)),
             (10, min(100, pol.network_hospitals / 10000 * 100))]
    if p["pre_existing"]:
        parts.append((25, max(0, 100 - pol.ped_wait_months * 100 / 48)))
    coverage = sum(a * b for a, b in parts) / sum(a for a, _ in parts)

    flags = analyze(pol.clauses)
    flags["relevant_severity"] = [r.severity * _relevance(r.affects, p) for r in flags.itertuples()]
    clause = float(np.clip(100 - 2 * flags.relevant_severity.sum(), 0, 100))
    fair, gaps = policy_fairness(pol)

    total = (w["affordability"] * afford + w["coverage"] * coverage
             + w["clause_safety"] * clause + w["fairness"] * fair)
    top = flags.sort_values("relevant_severity", ascending=False).head(2)
    return dict(policy=pol.name, annual_premium=round(prem), premium_vs_budget=ratio, affordability=afford,
                coverage=coverage, clause_safety=clause, fairness=fair, total=total,
                hidden_clause_risk=risk_score(flags), n_flags=len(flags),
                top_clauses=list(top.category), gaps=gaps, flags=flags)


def recommend(profile, weights=WEIGHTS):
    res = sorted((score_policy(p, profile, weights) for p in POLICIES), key=lambda r: -r["total"])
    best = res[0]
    why = [f"Estimated premium Rs {best['annual_premium']:,}/yr ({best['premium_vs_budget']:.0%} of your budget)."]
    if best["top_clauses"]:
        why.append("Watch out for: " + "; ".join(best["top_clauses"]) + ".")
    else:
        why.append("No significant hidden clauses found.")
    why.append(f"Fairness score {best['fairness']:.0f}/100 (same-risk price gap across sex/region/income/age groups is small)."
               if best["fairness"] >= 70 else f"Fairness score {best['fairness']:.0f}/100 - some group-based price differences remain.")
    return res, why
