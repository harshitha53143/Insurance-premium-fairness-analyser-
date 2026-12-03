"""Optional interactive UI:  pip install streamlit && streamlit run app.py"""
import pandas as pd, streamlit as st
from src.data_gen import load_data
from src.fairness import audit
from src.clauses import analyze, risk_score
from src.policies import POLICIES
from src.recommender import recommend

st.set_page_config(page_title="Insurance Fairness Lab", layout="wide")
st.title("Insurance Premium Fairness Lab")
t1, t2, t3 = st.tabs(["Fairness audit", "Hidden-clause scanner", "Compare & recommend"])

with t1:
    @st.cache_data
    def run(): return audit(load_data()[0])
    a = run()
    attr = st.selectbox("Protected attribute", a["sens"])
    st.dataframe(a["tables"][attr].round(3))
    st.bar_chart(a["tables"][attr].excess)
    st.subheader("Counterfactual test"); st.dataframe(a["counterfactual"].round(3))
    st.subheader("Gap before vs after mitigation")
    st.dataframe(pd.DataFrame({"before": a["gap_before"], "after": a["gap_after"]}).round(4))

with t2:
    txt = st.text_area("Paste policy wording", height=250)
    if txt:
        fl = analyze(txt); st.metric("Hidden-clause risk", f"{risk_score(fl):.0f}/100"); st.dataframe(fl)

with t3:
    c = st.columns(6)
    p = dict(age=c[0].number_input("Age", 18, 80, 40), sex=c[1].selectbox("Sex", ["Male", "Female"]),
             bmi=c[2].number_input("BMI", 15.0, 45.0, 25.0), smoker=int(c[3].checkbox("Smoker")),
             pre_existing=int(c[4].checkbox("Pre-existing condition")),
             region=c[5].selectbox("Region", ["Urban", "Semi-urban", "Rural"]), budget=st.number_input("Annual budget (Rs)", 5000, 200000, 25000))
    w = {k: st.slider(k, 0, 100, int(v * 100)) / 100 for k, v in dict(affordability=.3, coverage=.25, clause_safety=.25, fairness=.2).items()}
    s = sum(w.values()) or 1; w = {k: v / s for k, v in w.items()}
    res, why = recommend(p, w)
    st.success(f"Recommended: {res[0]['policy']}"); st.write("\n".join("- " + x for x in why))
    st.dataframe(pd.DataFrame([{k: r[k] for k in ["policy", "annual_premium", "affordability", "coverage", "clause_safety", "fairness", "total"]} for r in res]).round(1))
    for r in res:
        with st.expander(f"Flags: {r['policy']}"): st.dataframe(r["flags"].drop(columns=["relevant_severity"], errors="ignore"))
