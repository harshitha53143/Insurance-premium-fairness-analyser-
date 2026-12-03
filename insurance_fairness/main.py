"""End-to-end run:  python main.py            (demo)
                   python main.py --age 58 --sex Female --bmi 29 --ped --region Rural --budget 40000
                   python main.py --policy-file my_policy.txt     (hidden-clause scan of any policy text)
                   python main.py --data data/premiums.csv         (audit a real premium dataset)"""
import argparse, pathlib
import pandas as pd
from src.data_gen import load_data
from src.fairness import audit
from src.clauses import analyze, get_model, risk_score
from src.policies import POLICIES
from src.recommender import recommend
from src import report

pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 80)
ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/premiums.csv")
ap.add_argument("--policy-file")
ap.add_argument("--age", type=int); ap.add_argument("--sex", choices=["Male", "Female"], default="Male")
ap.add_argument("--bmi", type=float, default=25); ap.add_argument("--smoker", action="store_true")
ap.add_argument("--ped", action="store_true", help="has pre-existing condition")
ap.add_argument("--region", choices=["Urban", "Semi-urban", "Rural"], default="Urban")
ap.add_argument("--budget", type=float, default=25000)
args = ap.parse_args()

if args.policy_file:
    fl = analyze(pathlib.Path(args.policy_file).read_text())
    print(fl[["category", "severity", "affects", "source", "clause"]].to_string() if len(fl) else "No flags")
    print(f"\nHidden-clause risk score: {risk_score(fl):.0f}/100"); raise SystemExit

df, source = load_data(args.data)
print(f"[1/4] Auditing {len(df):,} premiums ({source}) ...")
a = audit(df)
for s, t in a["tables"].items():
    print(f"\n-- {s}\n", t[["n", "mean_premium", "DI_ratio", "excess", "flag"]].round(3).to_string())
print("\nCounterfactual:\n", a["counterfactual"].round(3).to_string())

print("\n[2/4] Scanning policies for hidden clauses ...")
cv = get_model()[1]
flags = {p.name: analyze(p.clauses) for p in POLICIES}
for n, f in flags.items():
    print(f"  {n:22s} {len(f):2d} flags, risk {risk_score(f):5.1f}/100")

print("\n[3/4] Comparing policies ...")
people = [("Young, healthy, tight budget", dict(age=25, sex="Male", bmi=23, smoker=0, pre_existing=0, region="Urban", budget=8000)),
          ("Healthy 28-year-old", dict(age=28, sex="Male", bmi=23, smoker=0, pre_existing=0, region="Urban", budget=15000)),
          ("58-year-old rural woman with diabetes", dict(age=58, sex="Female", bmi=29, smoker=0, pre_existing=1, region="Rural", budget=40000)),
          ("40-year-old smoker with pre-existing condition", dict(age=40, sex="Female", bmi=31, smoker=1, pre_existing=1, region="Semi-urban", budget=30000))]
if args.age:
    people.append(("YOUR PROFILE", dict(age=args.age, sex=args.sex, bmi=args.bmi, smoker=int(args.smoker),
                                         pre_existing=int(args.ped), region=args.region, budget=args.budget)))
out = []
for title, p in people:
    res, why = recommend(p)
    print(f"  {title:48s} -> {res[0]['policy']}  (scores: " + ", ".join(f"{r['policy'].split()[0]} {r['total']:.0f}" for r in res) + ")")
    out.append((title, ", ".join(f"{k}={v}" for k, v in p.items()), res, why))

print("\n[4/4] Writing outputs/report.html")
pathlib.Path("outputs").mkdir(exist_ok=True)
report.build(a, source, flags, cv, out, "outputs/report.html")
a["df"].to_csv("outputs/premiums_with_fair_estimates.csv", index=False)
print("Done.")
