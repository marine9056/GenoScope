import pandas as pd
import numpy as np
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.feature_selection import SelectKBest, f_classif

# ----------------------------
# LOAD MERGED DATASET
# ----------------------------
print("Loading merged dataset...")

data = pd.read_csv("../processed/merged_dataset.csv", index_col=0)

print("Dataset shape:", data.shape)
print("\nDisease distribution:")
print(data["disease"].value_counts())

# ----------------------------
# SPLIT FEATURES AND LABELS
# ----------------------------
X = data.drop(columns=["disease"])
y = data["disease"]

print("\nTotal probes before selection:", X.shape[1])

# ----------------------------
# ANOVA F-TEST FEATURE SELECTION
# ----------------------------
print("\nRunning ANOVA F-test feature selection...")

k = 200
selector = SelectKBest(score_func=f_classif, k=k)
X_selected = selector.fit_transform(X, y)

selected_genes = X.columns[selector.get_support()]
f_scores       = selector.scores_[selector.get_support()]
p_values       = selector.pvalues_[selector.get_support()]

print("Selected probes:", len(selected_genes))
print("Probes with p < 0.05:", (p_values < 0.05).sum())

# ----------------------------
# BUILD RANKED RESULTS TABLE
# ----------------------------
anova_results = pd.DataFrame({
    "probe":   selected_genes,
    "f_score": f_scores,
    "p_value": p_values
}).sort_values("f_score", ascending=False).reset_index(drop=True)

print("\nTop 10 most significant probes:")
print(anova_results.head(10).to_string(index=False))

# ----------------------------
# BUILD SELECTED DATASET
# ----------------------------
selected_df = pd.DataFrame(
    X_selected,
    columns=selected_genes,
    index=X.index
)
selected_df["disease"] = y.values

print("\nSelected dataset shape:", selected_df.shape)

# ----------------------------
# SAVE OUTPUTS
# ----------------------------
os.makedirs("../processed", exist_ok=True)
os.makedirs("../results",   exist_ok=True)
os.makedirs("../figures",   exist_ok=True)

selected_df.to_csv("../processed/top200_genes_dataset.csv")
pd.Series(selected_genes).to_csv("../processed/top200_gene_list.csv", index=False)
anova_results.to_csv("../results/anova_results.csv", index=False)

print("\nFiles saved:")
print("  processed/top200_genes_dataset.csv")
print("  processed/top200_gene_list.csv")
print("  results/anova_results.csv")

# ----------------------------
# PLOT TOP 20 PROBES
# ----------------------------
print("\nGenerating figure...")

top20 = anova_results.head(20)

plt.figure(figsize=(12, 6))
plt.barh(top20["probe"][::-1], top20["f_score"][::-1], color="steelblue")
plt.xlabel("ANOVA F-Score", fontsize=12)
plt.ylabel("Probe ID", fontsize=12)
plt.title(
    "Top 20 Disease-Discriminative Probes\nGenoScope — Autoimmune Risk Analysis",
    fontsize=13
)
plt.tight_layout()
plt.savefig("../figures/top20_anova_probes.png", dpi=150)
plt.close()

print("  figures/top20_anova_probes.png")

print("\nFeature selection complete!")
print("\nSummary:")
print("  Input probes   :", X.shape[1])
print("  Selected probes:", len(selected_genes))
print("  Total samples  :", X.shape[0])
print("  Ready for model training")
