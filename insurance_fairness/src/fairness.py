"""ML fairness audit of premiums across demographic groups.

 1. LEGIT MODEL   log-linear GLM on legitimate risk factors only -> 'expected' premium
 2. EXCESS LOADING premium / expected (centred); averaged per group with 95% CI
 3. DISPARATE IMPACT share of each group NOT in the top-25% premium band vs best-off group (4/5 rule)
 4. BLACK-BOX MODEL gradient boosting on ALL features + permutation importance
                    + COUNTERFACTUAL test (change only the protected attribute)
 5. PROXY CHECK    can protected attributes be predicted from "legit" risk factors?
 6. MITIGATION     fair model without protected attributes, revenue-neutral
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, mean_absolute_error

RISK = ["age", "bmi", "smoker", "pre_existing", "children"]
REFERENCE = {"sex": "Male", "region": "Urban", "income_band": "High"}   # counterfactual targets


def add_age_group(df):
    df = df.copy()
    df["age_group"] = pd.cut(df.age, [17, 29, 44, 54, 120],
                             labels=["18-29", "30-44", "45-54", "55+"]).astype(str)
    return df


def excess_loading(df, prem="premium"):
    """Premium relative to what legitimate risk factors predict (centred at 0)."""
    m = LinearRegression().fit(df[RISK], np.log(df[prem]))
    ratio = df[prem] / np.exp(m.predict(df[RISK]))
    return ratio / ratio.mean() - 1


def group_table(df, col, prem="premium", excess="excess"):
    thr = df[prem].quantile(.75)
    d = df.assign(_fav=(df[prem] <= thr).astype(float))
    t = d.groupby(col).agg(n=(prem, "size"), mean_premium=(prem, "mean"),
                           fav_rate=("_fav", "mean"), excess=(excess, "mean"),
                           se=(excess, "sem"))
    t["DI_ratio"] = t.fav_rate / t.fav_rate.max()
    t["ci_low"], t["ci_high"] = t.excess - 1.96 * t.se, t.excess + 1.96 * t.se

    def flag(r):
        f = []
        if r.DI_ratio < .8: f.append("DI<0.8")
        if r.ci_low > .02: f.append("OVERCHARGED")
        if r.ci_high < -.02: f.append("UNDERCHARGED")
        return ", ".join(f) or "ok"
    t["flag"] = t.apply(flag, axis=1)
    return t.drop(columns="se")


def group_gaps(df, prem, sens):
    """Max-min of mean excess loading per protected attribute (used to score policies)."""
    e = excess_loading(df, prem)
    return {s: float(e.groupby(df[s]).mean().agg(lambda x: x.max() - x.min())) for s in sens}


def _blackbox(cats):
    pre = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), cats)],
                            remainder="passthrough")
    return Pipeline([("p", pre), ("m", HistGradientBoostingRegressor(max_iter=250, random_state=0))])


def audit(df, sens=("sex", "region", "income_band", "age_group")):
    df = add_age_group(df)
    sens = [s for s in sens if s in df.columns]
    cats = [s for s in sens if s != "age_group"]
    out = {"sens": sens}

    df["excess"] = excess_loading(df)
    out["tables"] = {s: group_table(df, s) for s in sens}

    feats = RISK + cats
    tr, te = train_test_split(df, test_size=.25, random_state=1)
    bb = _blackbox(cats).fit(tr[feats], np.log(tr.premium))
    pred = np.exp(bb.predict(te[feats]))
    out["model"] = dict(R2=r2_score(te.premium, pred), MAE=mean_absolute_error(te.premium, pred))
    imp = permutation_importance(bb, te[feats], np.log(te.premium), n_repeats=5, random_state=0)
    out["importance"] = pd.Series(imp.importances_mean, index=feats).sort_values()
    rows = []
    for c in cats:
        ref = REFERENCE.get(c)
        mask = te[c] != ref
        if ref is None or mask.sum() == 0:
            continue
        cf = te.loc[mask, feats].copy(); cf[c] = ref
        chg = np.exp(bb.predict(cf)) / np.exp(bb.predict(te.loc[mask, feats])) - 1
        rows.append(dict(attribute=c, change_to=ref, people=int(mask.sum()), mean_premium_change=chg.mean()))
    out["counterfactual"] = pd.DataFrame(rows)

    prox = []
    for c in cats:
        base = df[c].value_counts(normalize=True).max()
        acc = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
                              df[RISK], df[c], cv=5).mean()
        prox.append(dict(attribute=c, baseline_acc=base, acc_from_risk_factors=acc, proxy_lift=acc - base))
    out["proxy"] = pd.DataFrame(prox)

    fair = Pipeline([("p", ColumnTransformer([("a", SplineTransformer(n_knots=4, degree=2), ["age"])],
                                             remainder="passthrough")), ("r", Ridge(alpha=1.0))])
    fair.fit(df[RISK], np.log(df.premium))
    fp = np.exp(fair.predict(df[RISK]))
    df["fair_premium"] = fp * df.premium.mean() / fp.mean()          # revenue neutral
    df["excess_fair"] = excess_loading(df, "fair_premium")
    out["tables_fair"] = {s: group_table(df, s, "fair_premium", "excess_fair") for s in sens}
    out["overcharge"] = {s: (df.premium - df.fair_premium).groupby(df[s]).mean().round(0) for s in sens}
    gap = lambda tabs: {s: float(t.excess.max() - t.excess.min()) for s, t in tabs.items()}
    out["gap_before"], out["gap_after"] = gap(out["tables"]), gap(out["tables_fair"])

    if "true_risk_cost" in df:                                       # validation vs planted truth
        val, r = [], df.premium / df.true_risk_cost
        for s in sens:
            est = out["tables"][s].excess
            tru = r.groupby(df[s]).mean() / r.mean() - 1
            val += [dict(attribute=s, group=g, estimated_excess=est[g], true_excess=tru[g]) for g in est.index]
        out["validation"] = pd.DataFrame(val)
        out["truth_mae"] = dict(actual=mean_absolute_error(df.true_risk_cost, df.premium),
                                fair=mean_absolute_error(df.true_risk_cost, df.fair_premium))
    out["df"] = df
    return out
