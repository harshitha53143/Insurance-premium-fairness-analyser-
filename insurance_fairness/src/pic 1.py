"""
IPFA architecture flowchart (Insurance Premium Fairness Analyzer).

Run:    python ipfa_flowchart.py
Needs:  pip install matplotlib
Output: ipfa_flowchart.png (300 dpi) and ipfa_flowchart.pdf
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "Liberation Serif", "DejaVu Serif"]

fig, ax = plt.subplots(figsize=(7.7, 10.8))
ax.set_xlim(0, 10)
ax.set_ylim(-0.4, 14.2)
ax.axis("off")


def box(cx, cy, w, h, text, fontsize=13):
    """Rounded rectangle centred at (cx, cy) with centred text."""
    patch = FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0,rounding_size=0.18",
        linewidth=1.6, edgecolor="black", facecolor="white",
    )
    ax.add_patch(patch)
    ax.text(cx, cy, text, ha="center", va="center",
            fontsize=fontsize, linespacing=1.5)


def arrow(x, y_start, y_end):
    """Vertical downward arrow."""
    ax.add_patch(FancyArrowPatch(
        (x, y_start), (x, y_end),
        arrowstyle="-|>", mutation_scale=18, linewidth=1.6, color="black",
    ))


W = 7.4          # width of the full-width boxes
CX = 5.0         # centre line

# ---- main pipeline ---------------------------------------------------------
box(CX, 13.3, W, 1.0, "Insurance dataset (CSV / synthetic)")
box(CX, 11.7, W, 1.0, "Preprocessing & 80:20 split")
box(CX, 10.1, W, 1.0, "Premium models: GLM + gradient boosting")
box(CX, 8.0, W, 2.1,
    "Fairness analyzer\n"
    "excess loading | disparate impact\n"
    "counterfactual test | proxy (Cramer’s V)\n"
    "conditional regression")
box(CX, 6.0, W, 1.0, "Mitigation: fair model w/o protected attrs")

# ---- two parallel modules --------------------------------------------------
box(2.7, 4.0, 4.2, 1.5,
    "Hidden-clause detector\n15 rules + TF-IDF/LR")
box(7.3, 4.0, 4.2, 1.5,
    "Policy rating audit\n(same-risk price gaps)")

# ---- outputs ---------------------------------------------------------------
box(CX, 2.1, W, 1.0, "Recommender (age, health, sex, region, budget)")
box(CX, 0.5, W, 1.0, "Fairness report + best-policy ranking")

# ---- arrows ----------------------------------------------------------------
arrow(CX, 12.8, 12.2)   # dataset -> preprocessing
arrow(CX, 11.2, 10.6)   # preprocessing -> models
arrow(CX, 9.6, 9.05)    # models -> fairness analyzer
arrow(CX, 6.95, 6.5)    # fairness analyzer -> mitigation
arrow(CX, 5.5, 4.75)    # mitigation -> (gap between the two modules)
arrow(2.7, 3.25, 2.6)   # clause detector -> recommender
arrow(7.3, 3.25, 2.6)   # rating audit -> recommender
arrow(CX, 1.6, 1.0)     # recommender -> report

plt.tight_layout()
plt.savefig("ipfa_flowchart.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.savefig("ipfa_flowchart.pdf", bbox_inches="tight")
plt.show()