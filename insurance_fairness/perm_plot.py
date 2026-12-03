import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from src.data_gen import load_data

df = load_data()[0]
print(list(df.columns))          # check these names in the terminal

# --- adjust these two lines if the printout shows different names ---
target = [c for c in df.columns if "premium" in c.lower()][0]
protected = ["sex", "region", "income"]
# ---------------------------------------------------------------------

X = df.drop(columns=[c for c in df.columns
                     if c == target or "fair" in c.lower() or "premium" in c.lower()])
for c in X.select_dtypes(include=["object", "category"]).columns:
    X[c] = X[c].astype("category").cat.codes

y = df[target]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

gbm = HistGradientBoostingRegressor(random_state=42).fit(X_train, y_train)
r = permutation_importance(gbm, X_test, y_test, n_repeats=10, random_state=42)

order = r.importances_mean.argsort()
names = X_test.columns[order]
colors = ["red" if any(p in n.lower() for p in protected) else "steelblue" for n in names]

plt.figure(figsize=(7, 4))
plt.barh(names, r.importances_mean[order], color=colors)
plt.xlabel("Permutation importance")
plt.tight_layout()
plt.savefig("fig_perm_importance.png", dpi=300)
print("saved fig_perm_importance.png")