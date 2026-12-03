import matplotlib.pyplot as plt
from src.data_gen import load_data

df = load_data()[0]
print(len(df), list(df.columns))      # should show 6000 rows

# --- adjust these if the printout shows different column names ---
cols = {"Age (years)": "age", "BMI": "bmi", "Premium (Rs)": "premium"}
sex_col = "sex"
# ------------------------------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, (label, col) in zip(axes, cols.items()):
    for g, colour in zip(sorted(df[sex_col].unique()), ["tab:red", "tab:blue"]):
        ax.hist(df.loc[df[sex_col] == g, col], bins=30, alpha=0.55,
                color=colour, label=str(g))
    ax.set_xlabel(label)
    ax.set_ylabel("Number of policyholders")
axes[0].legend(title="Sex")
plt.tight_layout()
plt.savefig("fig_distributions.png", dpi=300)
print("saved fig_distributions.png")