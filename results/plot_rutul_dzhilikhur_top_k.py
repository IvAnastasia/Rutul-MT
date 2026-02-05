"""
Create a bar chart from rutul_dzhilikhur_top_k comparison data.
Saves PDF and PNG to results/ for inclusion in LaTeX.
"""

import os
import matplotlib.pyplot as plt
import numpy as np

# Data from rutul_dzhilikhur_top_k_comparison.tex
k = np.array([3, 5, 7])
bleu = np.array([58.68, 61.91, 22.73])
chrf = np.array([77.02, 79.66, 41.63])
cer = np.array([0.19, 0.17, 0.45])

out_dir = os.path.dirname(os.path.abspath(__file__))
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))

x = np.arange(len(k))
width = 0.35

# Left: BLEU and chrF (higher is better)
bars1 = ax1.bar(x - width / 2, bleu, width, label="BLEU", color="steelblue")
bars2 = ax1.bar(x + width / 2, chrf, width, label="chrF", color="coral")
ax1.set_xlabel("Top-$k$ few-shot context")
ax1.set_ylabel("Score")
ax1.set_title("BLEU & chrF $\\uparrow$")
ax1.set_xticks(x)
ax1.set_xticklabels([f"$k$={i}" for i in k])
ax1.legend()
ax1.set_ylim(0, 100)

# Right: CER (lower is better)
bars3 = ax2.bar(x, cer, width=0.5, color="seagreen", edgecolor="darkgreen")
ax2.set_xlabel("Top-$k$ few-shot context")
ax2.set_ylabel("CER")
ax2.set_title("CER $\\downarrow$")
ax2.set_xticks(x)
ax2.set_xticklabels([f"$k$={i}" for i in k])
ax2.set_ylim(0, 0.6)

fig.suptitle("GPT-4o-mini Rutul $\\to$ Dzhilikhur: effect of top-$k$ context", fontsize=11)
plt.tight_layout()

base = os.path.join(out_dir, "rutul_dzhilikhur_top_k_comparison")
plt.savefig(base + ".pdf", bbox_inches="tight")
plt.savefig(base + ".png", bbox_inches="tight", dpi=150)
print(f"Saved {base}.pdf and {base}.png")
plt.close()
