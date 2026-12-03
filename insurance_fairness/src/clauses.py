"""Hidden-clause detection = explainable regex rules + a TF-IDF/logistic-regression text classifier.

Rules give category, severity (1-5), who it affects and a plain-English explanation.
The ML model scores every clause 0-1 for 'looks like a hidden/unfavourable clause' so that
unusual wording the rules miss is still surfaced for human review.
"""
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline


def _months(m):
    n = int(m.group("n")); mo = n * 12 if m.group("u").lower().startswith("y") else n
    return 4 if mo >= 48 else 3 if mo >= 36 else 2 if mo > 24 else 0       # <=24 months is market-normal

# (category, regex, severity|callable, affects, explanation, optional veto regex)
RULES = [
 ("Age-based co-payment", r"(above|over|beyond|aged)\s*(the age of\s*)?\d{2}.{0,80}co-?pay|co-?pay.{0,80}(above|over|beyond|aged)\s*\d{2}",
  4, "senior", "You pay a share of EVERY claim once you cross an age threshold.", None),
 ("Room-rent cap / proportionate deduction", r"room rent.{0,120}(proportion|limited to \d|capped|\d\s*%)",
  3, "all", "A room-rent cap silently shrinks surgeon, ICU and other charges proportionately.", r"no proportion|without proportion|not capped"),
 ("Long pre-existing waiting period", r"pre-?existing.{0,120}?(?P<n>\d+)\s*(?P<u>months?|years?)",
  _months, "pre_existing", "Existing conditions are not covered for a long initial period.", None),
 ("Discretionary premium revision", r"(reserves? the right|sole discretion|at any time).{0,80}(revise|modif|change|increase|alter).{0,40}premium|premium.{0,60}(at any time|sole discretion|without (prior )?notice)",
  4, "all", "Insurer can raise your premium whenever it likes.", None),
 ("Aggressive renewal loading", r"loading of up to \d+\s*%|premium.{0,60}increase.{0,60}(each|every) (renewal|year)",
  4, "all", "Large automatic premium increases at renewal.", None),
 ("Strict non-disclosure voiding", r"(non-?disclosure|misrepresentation).{0,80}(however minor|void|any inaccuracy)",
  4, "pre_existing", "Even a minor omission can cancel the policy and reject all claims.", None),
 ("Non-disclosure repudiation", r"(non-?disclosure|misrepresentation|material facts?).{0,100}(repudiat|reject)",
  2, "pre_existing", "Claims can be rejected for non-disclosure (check 'material' wording).", None),
 ("Gender-based loading", r"(female|women|gender|male).{0,80}(loading|surcharge|additional premium)",
  5, "female", "Different price for the same risk based on sex.", r"not loaded|no loading"),
 ("Location-based loading", r"(rural|pin ?codes?|location|zone).{0,80}(loading|surcharge|higher premium)",
  5, "rural", "Different price for the same risk based on where you live.", r"not loaded|no loading"),
 ("Disease-specific deductible", r"(diabet|hypertens|cardiac|cancer).{0,80}(deductible|co-?pay)|(deductible|co-?pay).{0,60}(diabet|hypertens|cardiac|cancer)",
  4, "pre_existing", "Common chronic conditions carry extra out-of-pocket cost.", None),
 ("Sub-limits on procedures", r"sub-?limits?|capped at\s*(rs\.?|\u20b9|inr)",
  3, "all", "Fixed caps on specific treatments regardless of the sum insured.", None),
 ("Very short claim-intimation window", r"intimat.{0,60}within\s*24\s*hours|within\s*(24|48)\s*hours.{0,80}(reject|repudiat|forfeit|denied)",
  3, "all", "Claims rejected on a technicality if you are late by a day.", None),
 ("Renewal denial / cover ends by age or claims", r"(cease|terminate|decline renewal|not be renewed|discontinue).{0,80}(\bage\b|attain|claims?)",
  4, "senior", "Cover can end exactly when you need it most.", None),
 ("Insurer-discretion language", r"discretion of the (company|insurer)|decision of the (company|insurer) shall be final|determined by the (company|insurer)",
  3, "all", "Insurer, not objective criteria, decides the outcome.", None),
 ("Obfuscating legalese", r"notwithstanding|provided further that|subject to the terms and conditions contained herein",
  1, "all", "Overriding language that can cancel benefits promised elsewhere.", None),
]
_COMPILED = [(c, re.compile(p, re.I), s, a, e, re.compile(v, re.I) if v else None) for c, p, s, a, e, v in RULES]

HIDDEN = """The Company reserves the right to revise the premium at any time at its sole discretion.
For insured persons aged above 55 years a co-payment of 20% shall apply on every claim.
Room rent is limited to 1% of the sum insured and all associated expenses shall be proportionately reduced.
Claims arising from any pre-existing condition shall not be admitted until 48 months of continuous coverage.
Any non-disclosure or misrepresentation however minor shall render the policy void and claims repudiated.
Female policyholders shall be charged an additional loading of 10% on the base premium.
Policyholders residing in rural pin codes are subject to a location surcharge.
Treatment expenses are subject to sub-limits as per Annexure B at the discretion of the Company.
The Company may decline renewal if the insured has made more than two claims in a policy year.
Claims must be intimated within 24 hours of hospitalisation failing which the claim stands rejected.
Cataract hernia and joint replacement are covered only after 36 months and capped at Rs 30000.
Lifestyle related conditions as determined by the Company shall be excluded.
Notwithstanding anything contained herein the decision of the Company shall be final and binding.
Cashless facility is available only at select hospitals and reimbursement is settled after deductions as per internal guidelines.
Coverage ceases automatically when the insured attains 65 years of age.
A loading of up to 100% may be applied on renewal based on claims experience.
Mental illness obesity related treatment and maternity complications are excluded unless specifically endorsed.
Ambulance and diagnostic charges are payable only as per the schedule of charges determined by the Company.
Complications of diabetes and hypertension are subject to a 20% deductible.
ICU charges are capped at 2% of sum insured per day.
The insurer may modify the terms of this policy with 7 days notice by publishing on its website.
Premium for senior citizens will increase by 25% for each subsequent renewal.
Claims shall be reduced by 50% if the insured is found to be a smoker even if undeclared.
A waiting period of 24 months applies to all illnesses other than accidents.""".split("\n")

BENIGN = """The policy covers hospitalisation expenses for treatment of illness or injury of at least 24 hours.
The Company will pay the sum insured stated in the schedule.
A free-look period of 30 days is available from the date of receipt of the policy.
Premium is payable annually semi-annually or monthly as chosen by the policyholder.
Pre and post hospitalisation expenses are covered for 60 and 90 days respectively.
The policyholder may port the policy to another insurer in accordance with IRDAI guidelines.
Day care procedures listed in the schedule are covered in full.
A grace period of 30 days is allowed for renewal of the policy.
Cumulative bonus of 10% of sum insured is added for every claim-free year.
Cashless treatment is available at all network hospitals listed on the website.
Notices should be sent in writing to the registered office of the Company.
Claims will be settled within 30 days of receipt of the last necessary document.
Any grievance may be escalated to the Insurance Ombudsman.
Pre-existing diseases are covered after 12 months of continuous coverage.
Annual preventive health check-up is provided free of cost.
The sum insured can be restored once in a policy year after exhaustion.
AYUSH treatment is covered up to the full sum insured.
Premium revisions require prior approval of IRDAI and 90 days written notice.
Domiciliary hospitalisation is covered where the patient cannot be moved to hospital.
Organ donor expenses are covered up to the sum insured.
The policy will be renewed for life subject to payment of premium.
Maternity expenses are covered after a waiting period of 24 months.
Room rent is covered up to a single private AC room with no proportionate deduction.
Co-payment if any is stated in the policy schedule and does not change with age.""".split("\n")

_model = None
def get_model():
    """Train (once) the clause classifier; also returns cross-validated accuracy."""
    global _model
    if _model is None:
        X, y = HIDDEN + BENIGN, [1] * len(HIDDEN) + [0] * len(BENIGN)
        pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                             LogisticRegression(C=4, class_weight="balanced", max_iter=1000))
        cv = cross_val_score(pipe, X, y, cv=StratifiedKFold(6, shuffle=True, random_state=0)).mean()
        _model = (pipe.fit(X, y), cv)
    return _model


def split_clauses(text):
    parts = re.split(r"(?<=[.;])\s+|\n+", text)
    return [p.strip() for p in parts if len(p.strip()) > 15]


def analyze(text_or_list, ml_threshold=.6):
    """Return DataFrame: one row per flagged clause."""
    clauses = split_clauses(text_or_list) if isinstance(text_or_list, str) else list(text_or_list)
    model, _ = get_model()
    probs = model.predict_proba(clauses)[:, 1]
    rows = []
    for clause, p in zip(clauses, probs):
        hit = {}
        for cat, rx, sev, aff, why, veto in _COMPILED:
            if veto and veto.search(clause):
                continue
            m = rx.search(clause)
            if not m:
                continue
            s = sev(m) if callable(sev) else sev
            if s and s > hit.get(cat, (0,))[0]:
                hit[cat] = (s, aff, why)
        for cat, (s, aff, why) in hit.items():
            rows.append(dict(clause=clause, category=cat, severity=s, affects=aff, why=why,
                             ml_prob=round(p, 2), source="rule"))
        if not hit and p >= ml_threshold:
            rows.append(dict(clause=clause, category="ML-flagged (review manually)", severity=2, affects="all",
                             why="Wording resembles known unfavourable clauses.", ml_prob=round(p, 2), source="ml"))
    return pd.DataFrame(rows, columns=["clause", "category", "severity", "affects", "why", "ml_prob", "source"])


def risk_score(flags):
    """0 (clean) .. 100 (very risky)."""
    return float(min(100, flags.severity.sum() * 2.5)) if len(flags) else 0.0
