# Insurance Premium Fairness Lab

Audits whether insurance premiums are fair **between demographic groups** using machine learning,
detects hidden unfavourable clauses in policy wording, compares policies and recommends the best one for a customer.

## Run
```
pip install -r requirements.txt
python main.py                                  # full demo -> outputs/report.html
python main.py --age 58 --sex Female --bmi 29 --ped --region Rural --budget 40000
python main.py --policy-file sample_policy.txt  # hidden-clause scan of any policy text
python main.py --data data/premiums.csv         # audit your own data (age,sex,bmi,smoker,children,region,premium)
streamlit run app.py                            # optional UI
```

## Modules
| file | purpose |
|---|---|
| `src/data_gen.py` | synthetic data with *planted* bias (sex, region, income, age>=55) + real-CSV loader |
| `src/fairness.py` | legit-factor GLM -> excess loading per group (95% CI), disparate-impact ratio, gradient-boosting black box, permutation importance, counterfactual test, proxy check, mitigation, validation vs truth |
| `src/clauses.py` | 15 explainable regex rules (category, severity, who is affected) + TF-IDF/logistic classifier |
| `src/policies.py` | 3 fictional policies: terms, rating function, wording |
| `src/recommender.py` | score = affordability + coverage + clause safety (weighted by relevance to your age/health/sex/region) + fairness (ML audit of the policy's own pricing) |
| `src/report.py` | HTML report with charts |

## Fairness definitions used
* **Excess loading**: premium / premium justified by risk factors only (conditional fairness - same risk, same price).
* **Disparate impact ratio**: favourable-outcome rate vs best-off group; < 0.8 fails the 4/5 rule.
* **Counterfactual fairness**: premium change when only the protected attribute is flipped.
* **Proxy leakage**: protected attribute predictable from allowed features.

## Limitations (read these)
* Data and policies are synthetic/fictional. Real-world use needs real data and legal/actuarial review.
* Which factors are "legitimate" is a policy choice (here: age, BMI, smoking, pre-existing condition, children). Age is legitimate but its non-linear excess is only partly detectable.
* The clause classifier is trained on ~48 hand-written sentences (CV accuracy ~0.69): the regex rules carry the detection; ML flags are "please review". Train it on labelled real clauses for production.
* Fairness-by-unawareness (dropping protected attributes) is shown with its proxy-leakage caveat; it is not a complete fix.
