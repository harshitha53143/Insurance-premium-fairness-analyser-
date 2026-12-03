"""Builds a single self-contained HTML report (charts embedded as base64)."""
import base64, io, html
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _img(fig):
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=110, bbox_inches="tight"); plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}" style="max-width:100%">'


def _tbl(df, fmt=None):
    return df.to_html(float_format=lambda x: f"{x:,.3f}", classes="t", border=0, escape=True) if fmt is None else df.to_html(classes="t", border=0, escape=True)


def chart_excess(a):
    sens = a["sens"]; fig, axs = plt.subplots(1, len(sens), figsize=(4 * len(sens), 3.4), sharey=True)
    for ax, s in zip(np.atleast_1d(axs), sens):
        t, f = a["tables"][s], a["tables_fair"][s]
        x = np.arange(len(t)); err = [t.excess - t.ci_low, t.ci_high - t.excess]
        ax.bar(x - .2, t.excess * 100, .4, yerr=np.array(err) * 100, color=["#c0392b" if v > .02 else "#2e86c1" if v < -.02 else "#7f8c8d" for v in t.excess], label="current")
        ax.bar(x + .2, f.excess.reindex(t.index) * 100, .4, color="#27ae60", label="after mitigation")
        ax.set_xticks(x); ax.set_xticklabels(t.index, fontsize=8); ax.set_title(s, fontsize=10); ax.axhline(0, color="k", lw=.6)
    np.atleast_1d(axs)[0].set_ylabel("excess loading vs risk-justified premium (%)"); np.atleast_1d(axs)[0].legend(fontsize=7)
    fig.tight_layout(); return _img(fig)


def chart_importance(a):
    fig, ax = plt.subplots(figsize=(5, 3.2)); imp = a["importance"]
    ax.barh(imp.index, imp.values, color=["#c0392b" if i in a["sens"] else "#34495e" for i in imp.index])
    ax.set_title("Permutation importance (red = protected attribute)", fontsize=9); fig.tight_layout(); return _img(fig)


def chart_scores(res, title):
    keys = ["affordability", "coverage", "clause_safety", "fairness", "total"]
    fig, ax = plt.subplots(figsize=(6.5, 2.8)); w = .8 / len(res)
    for i, r in enumerate(res):
        ax.bar(np.arange(len(keys)) + i * w, [r[k] for k in keys], w, label=r["policy"])
    ax.set_xticks(np.arange(len(keys)) + w); ax.set_xticklabels(keys, fontsize=8); ax.set_ylim(0, 105)
    ax.set_title(title, fontsize=9); ax.legend(fontsize=7, ncol=3, loc="lower center"); fig.tight_layout(); return _img(fig)


CSS = """body{font-family:system-ui,sans-serif;max-width:1100px;margin:30px auto;padding:0 16px;color:#222;line-height:1.5}
h1{margin-bottom:0}h2{border-bottom:2px solid #ddd;padding-bottom:4px;margin-top:38px}
table.t{border-collapse:collapse;font-size:12.5px;margin:8px 0}table.t td,table.t th{padding:4px 9px;border-bottom:1px solid #e5e5e5;text-align:right}
table.t th{background:#f4f6f8}.box{background:#f4f6f8;border-left:4px solid #2e86c1;padding:8px 14px;margin:10px 0}
.warn{border-color:#c0392b;background:#fdf0ee}.ok{border-color:#27ae60;background:#eef8f1}small{color:#666}"""


def build(a, source, policy_flags, cv_acc, personas, path):
    h = [f"<html><head><meta charset='utf-8'><title>Insurance Premium Fairness Report</title><style>{CSS}</style></head><body>",
         "<h1>Insurance Premium Fairness Report</h1>", f"<small>Data source: {source} &middot; {len(a['df']):,} customers</small>"]

    # ---- 1 audit
    flagged = [(s, g, r.flag) for s, t in a["tables"].items() for g, r in t.iterrows() if r.flag != "ok"]
    h.append("<h2>1. Are premiums fair across groups?</h2>")
    h.append(f"<div class='box {'warn' if flagged else 'ok'}'><b>{len(flagged)} group(s) flagged.</b> "
             + "; ".join(f"{s}={g} ({f})" for s, g, f in flagged) + "</div>")
    h.append("<p>Excess loading = how much more (+) or less (&minus;) a group pays than a model using <i>only</i> legitimate risk factors "
             "(age, BMI, smoking, pre-existing condition, children) predicts. DI_ratio is the disparate-impact ratio "
             "(share of the group NOT in the top-25% premium band, relative to the best-off group; &lt; 0.8 breaches the 4/5 rule).</p>")
    h.append(chart_excess(a))
    for s, t in a["tables"].items():
        h.append(f"<h3>By {s}</h3>" + _tbl(t.round(3)))
    # ---- 2 ML
    h.append("<h2>2. What does the black-box ML pricing model do?</h2>")
    m = a["model"]
    h.append(f"<p>Gradient-boosting model trained on all features (incl. protected ones): R&sup2; = {m['R2']:.3f}, MAE = Rs {m['MAE']:,.0f}.</p>")
    h.append(chart_importance(a))
    h.append("<h3>Counterfactual test - change ONLY the protected attribute, keep risk identical</h3>" + _tbl(a["counterfactual"].round(3)))
    h.append("<h3>Proxy check - can protected attributes be guessed from 'legitimate' factors?</h3>" + _tbl(a["proxy"].round(3))
             + "<small>A positive lift means risk factors leak the protected attribute, so simply deleting it may not remove bias.</small>")
    # ---- 3 mitigation
    h.append("<h2>3. Mitigation: fair model without protected attributes</h2>")
    gb, ga = a["gap_before"], a["gap_after"]
    h.append(_tbl(pd.DataFrame({"gap_before (max-min excess)": gb, "gap_after": ga}).round(4)))
    h.append("<h3>Average overcharge vs fair premium (Rs per customer)</h3>"
             + _tbl(pd.concat({s: v for s, v in a["overcharge"].items()}).to_frame("overcharge_Rs"), fmt="x"))
    if "validation" in a:
        h.append("<h3>Validation against the planted ground truth (synthetic data)</h3>" + _tbl(a["validation"].round(3))
                 + "<small>The audit recovers the planted sex/region/income loadings closely. Age-group bias is only partly recovered, "
                   "because age is also a legitimate risk factor and the GLM absorbs part of any age loading.</small>")
    # ---- 4 clauses
    h.append("<h2>4. Hidden clause detection</h2>")
    h.append(f"<p>Rule engine (explainable) + TF-IDF/logistic-regression classifier (cross-validated accuracy on the small demo set: {cv_acc:.0%}; "
             "treat ML-only flags as 'please review').</p>")
    for name, fl in policy_flags.items():
        h.append(f"<h3>{html.escape(name)} - {len(fl)} flag(s), risk score {min(100, fl.severity.sum() * 2.5) if len(fl) else 0:.0f}/100</h3>")
        h.append(_tbl(fl[["category", "severity", "affects", "ml_prob", "source", "clause"]], fmt="x") if len(fl) else "<p>No flags.</p>")
    # ---- 5 recommendation
    h.append("<h2>5. Policy comparison &amp; recommendation by customer profile</h2>")
    for title, prof, res, why in personas:
        h.append(f"<h3>{html.escape(title)}</h3><small>{prof}</small>")
        tab = pd.DataFrame([{k: r[k] for k in ["policy", "annual_premium", "affordability", "coverage", "clause_safety", "fairness", "total"]} for r in res]).set_index("policy")
        h.append(_tbl(tab.round(1)) + chart_scores(res, "score components")
                 + f"<div class='box ok'><b>Recommended: {res[0]['policy']}</b><br>" + "<br>".join(why) + "</div>")
    h.append("<hr><small>Educational prototype. Policies, prices and data are fictional/synthetic. Not financial, legal or actuarial advice.</small></body></html>")
    open(path, "w", encoding="utf-8").write("\n".join(h))
