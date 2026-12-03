"""Synthetic insurance-premium dataset with *deliberately planted* bias.

`true_risk_cost` is the actuarially justified cost. Premiums = that cost x unjustified
loadings (sex, region, income, age>=55), so we can check whether the ML audit
recovers the planted bias. Real data: put a CSV at data/premiums.csv (see load_data).
"""
import numpy as np
import pandas as pd
from pathlib import Path


def generate(n=6000, seed=42):
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 71, n)
    sex = rng.choice(["Male", "Female"], n)
    region = rng.choice(["Urban", "Semi-urban", "Rural"], n, p=[.45, .30, .25])
    inc_p = {"Urban": [.2, .45, .35], "Semi-urban": [.4, .4, .2], "Rural": [.6, .32, .08]}
    income = np.array([rng.choice(["Low", "Mid", "High"], p=inc_p[r]) for r in region])
    bmi = np.clip(rng.normal(26, 4.5, n), 16, 45).round(1)
    p_smoke = np.where(sex == "Male", .28, .08) * np.where(income == "Low", 1.3, 1.0)
    smoker = (rng.random(n) < p_smoke).astype(int)
    p_ped = 1 / (1 + np.exp(-(-4.2 + .045 * age + .06 * (bmi - 25))))
    ped = (rng.random(n) < p_ped).astype(int)
    children = rng.integers(0, 4, n)

    risk = (8000 + 220 * (age - 18) + 450 * np.clip(bmi - 25, 0, None)
            + 14000 * smoker + 9000 * ped + 1200 * children)
    bias = (.08 * (sex == "Female") + .07 * (region == "Rural") + .04 * (region == "Semi-urban")
            + .10 * (income == "Low") + .12 * (age >= 55))          # planted unfairness
    premium = risk * (1 + bias) * rng.lognormal(0, .05, n)

    return pd.DataFrame(dict(age=age, sex=sex, bmi=bmi, smoker=smoker, pre_existing=ped,
                             children=children, region=region, income_band=income,
                             premium=premium.round(0), true_risk_cost=risk.round(0)))


def load_data(path="data/premiums.csv"):
    """Real CSV if present (needs age, sex, bmi, smoker, children, region, premium|charges),
    otherwise synthetic data."""
    p = Path(path)
    if not p.exists():
        return generate(), "synthetic"
    df = pd.read_csv(p).rename(columns={"charges": "premium"})
    df["smoker"] = df["smoker"].map({"yes": 1, "no": 0}).fillna(df["smoker"]).astype(int)
    if "pre_existing" not in df:
        df["pre_existing"] = 0
    return df, str(p)
