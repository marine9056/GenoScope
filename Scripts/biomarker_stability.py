import pandas as pd
import numpy as np
import pickle
import shap
import os
import warnings
warnings.filterwarnings('ignore')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.ensemble        import RandomForestClassifier
from sklearn.preprocessing   import LabelEncoder
from sklearn.model_selection import StratifiedKFold

# ----------------------------
# LOAD DATA
# ----------------------------
print("Loading dataset...")

data = pd.read_csv(
    "../processed/top200_genes_dataset.csv",
    index_col=0
)

X = data.drop(columns=["disease"]).copy()
y = data["disease"].copy()

print("Dataset shape:", X.shape)
print("Disease distribution:")
print(y.value_counts())

# ----------------------------
# ENCODE LABELS
# ----------------------------
encoder  = LabelEncoder()
y_encoded = encoder.fit_transform(y)

ra_index = list(encoder.classes_).index("RA")
print("\nRA class index:", ra_index)

# ----------------------------
# CROSS VALIDATION SETUP
# ----------------------------
cv        = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
top_n     = 20

fold_top_probes  = []
fold_shap_scores = []
fold_accuracies  = []

print("\nRunning 5-fold cross-validation with SHAP...")
print("This may take 2-3 minutes...")

# ----------------------------
# CROSS VALIDATION LOOP
# ----------------------------
for fold, (train_idx, test_idx) in enumerate(cv.split(X, y_encoded)):

    print(f"\n  Fold {fold + 1}/5")

    X_train = X.iloc[train_idx]
    X_test  = X.iloc[test_idx]
    y_train = y_encoded[train_idx]
    y_test  = y_encoded[test_idx]

    # train model
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        random_state=42,
        class_weight="balanced"
    )
    model.fit(X_train, y_train)

    # accuracy on test fold
    accuracy = model.score(X_test, y_test)
    fold_accuracies.append(accuracy)
    print(f"    Fold accuracy: {accuracy:.3f}")

    # compute SHAP on test fold
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    # handle new and old SHAP format
    if isinstance(shap_values, list):
        shap_ra = shap_values[ra_index]
    elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        shap_ra = shap_values[:, :, ra_index]
    else:
        shap_ra = shap_values

    # mean absolute SHAP for this fold
    mean_shap = np.abs(shap_ra).mean(axis=0)

    shap_series = pd.Series(mean_shap, index=X.columns)
    shap_series = shap_series.sort_values(ascending=False)

    # top N probes for this fold
    top_probes = shap_series.head(top_n).index.tolist()
    fold_top_probes.append(set(top_probes))

    # store scores
    fold_shap_scores.append(shap_series)

    print(f"    Top 5 probes: {top_probes[:5]}")

print("\nCross-validation complete.")
print(f"Mean fold accuracy: {np.mean(fold_accuracies):.3f}")

# ----------------------------
# STABILITY ANALYSIS
# count how many folds each
# probe appears in top 20
# ----------------------------
print("\nCalculating biomarker stability scores...")

all_probes = X.columns.tolist()

stability_counts = {}
for probe in all_probes:
    count = sum(1 for fold_set in fold_top_probes if probe in fold_set)
    stability_counts[probe] = count

stability_df = pd.DataFrame({
    "probe"          : list(stability_counts.keys()),
    "folds_in_top20" : list(stability_counts.values())
}).sort_values("folds_in_top20", ascending=False).reset_index(drop=True)

# calculate mean SHAP across all folds
mean_shap_all = pd.concat(fold_shap_scores, axis=1).mean(axis=1)
stability_df["mean_shap_across_folds"] = stability_df["probe"].map(mean_shap_all)

# stability score 0-1
stability_df["stability_score"] = stability_df["folds_in_top20"] / 5.0

# classify stability
def classify_stability(score):
    if score == 1.0:
        return "Highly Stable"
    elif score >= 0.8:
        return "Stable"
    elif score >= 0.6:
        return "Moderate"
    else:
        return "Unstable"

stability_df["stability_class"] = stability_df["stability_score"].apply(
    classify_stability
)

# ----------------------------
# CANDIDATE BIOMARKERS
# probes in 4 or 5 folds
# ----------------------------
candidate_biomarkers = stability_df[
    stability_df["folds_in_top20"] >= 4
].copy()

print(f"\nTotal probes analysed : {len(stability_df)}")
print(f"Highly stable (5/5)   : {(stability_df['folds_in_top20'] == 5).sum()}")
print(f"Stable (4/5)          : {(stability_df['folds_in_top20'] == 4).sum()}")
print(f"Candidate biomarkers  : {len(candidate_biomarkers)}")

print("\nTop 20 most stable probes:")
print(stability_df.head(20).to_string(index=False))

print("\nCandidate biomarkers (4+ folds):")
print(candidate_biomarkers.to_string(index=False))

# ----------------------------
# JACCARD SIMILARITY
# between fold pairs
# ----------------------------
print("\nJaccard Similarity between folds:")

jaccard_matrix = np.zeros((5, 5))

for i in range(5):
    for j in range(5):
        intersection = len(fold_top_probes[i] & fold_top_probes[j])
        union        = len(fold_top_probes[i] | fold_top_probes[j])
        jaccard_matrix[i][j] = intersection / union if union > 0 else 0

jaccard_df = pd.DataFrame(
    jaccard_matrix,
    index  =[f"Fold {i+1}" for i in range(5)],
    columns=[f"Fold {i+1}" for i in range(5)]
)

print(jaccard_df.round(3).to_string())

mean_jaccard = jaccard_matrix[
    np.triu_indices(5, k=1)
].mean()

print(f"\nMean Jaccard similarity: {mean_jaccard:.3f}")
print("(Score > 0.3 indicates good biomarker consistency)")

# ----------------------------
# SAVE OUTPUTS
# ----------------------------
os.makedirs("../results", exist_ok=True)
os.makedirs("../figures", exist_ok=True)

stability_df.to_csv(
    "../results/stability_all_probes.csv",
    index=False
)
candidate_biomarkers.to_csv(
    "../results/stable_biomarkers.csv",
    index=False
)
jaccard_df.to_csv(
    "../results/jaccard_similarity.csv"
)

# fold details
fold_detail = pd.DataFrame({
    f"Fold_{i+1}_top20": list(fold_top_probes[i])
    for i in range(5)
})
fold_detail.to_csv(
    "../results/stability_per_fold.csv",
    index=False
)

print("\nFiles saved:")
print("  results/stability_all_probes.csv")
print("  results/stable_biomarkers.csv")
print("  results/jaccard_similarity.csv")
print("  results/stability_per_fold.csv")

# ----------------------------
# FIGURE 1 — STABILITY BAR PLOT
# ----------------------------
print("\nGenerating figures...")

top30 = stability_df.head(30)

color_map = {
    "Highly Stable" : "darkgreen",
    "Stable"        : "steelblue",
    "Moderate"      : "orange",
    "Unstable"      : "lightgray"
}

bar_colors = top30["stability_class"].map(color_map).tolist()

fig, ax = plt.subplots(figsize=(10, 10))

ax.barh(
    top30["probe"][::-1],
    top30["folds_in_top20"][::-1],
    color=bar_colors[::-1],
    edgecolor="white"
)

ax.set_xlabel("Number of Folds in Top 20 (out of 5)", fontsize=12)
ax.set_ylabel("Probe ID", fontsize=12)
ax.set_xlim(0, 5.5)
ax.axvline(x=4, color="red", linestyle="--",
           alpha=0.7, label="Biomarker threshold (4/5)")
ax.set_xticks(range(6))

from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor="darkgreen", label="Highly Stable (5/5)"),
    Patch(facecolor="steelblue", label="Stable (4/5)"),
    Patch(facecolor="orange",    label="Moderate (3/5)"),
    Patch(facecolor="lightgray", label="Unstable (<3/5)")
]
ax.legend(handles=legend_elements, loc="lower right")

ax.set_title(
    "Biomarker Stability Analysis — Top 30 Probes\n"
    "GenoScope — Cross-Validation Fold Consistency",
    fontsize=13
)
plt.tight_layout()
plt.savefig("../figures/biomarker_stability.png", dpi=150)
plt.close()
print("  figures/biomarker_stability.png")

# ----------------------------
# FIGURE 2 — JACCARD HEATMAP
# ----------------------------
fig, ax = plt.subplots(figsize=(7, 6))

im = ax.imshow(
    jaccard_matrix,
    cmap="YlOrRd",
    vmin=0,
    vmax=1
)

ax.set_xticks(range(5))
ax.set_yticks(range(5))
ax.set_xticklabels([f"Fold {i+1}" for i in range(5)])
ax.set_yticklabels([f"Fold {i+1}" for i in range(5)])

for i in range(5):
    for j in range(5):
        ax.text(
            j, i,
            f"{jaccard_matrix[i][j]:.2f}",
            ha="center", va="center",
            fontsize=11,
            color="black"
        )

plt.colorbar(im, ax=ax, label="Jaccard Similarity")
ax.set_title(
    "Jaccard Similarity Between Folds\n"
    "GenoScope — Top 20 Probe Overlap",
    fontsize=13
)
plt.tight_layout()
plt.savefig("../figures/jaccard_heatmap.png", dpi=150)
plt.close()
print("  figures/jaccard_heatmap.png")

# ----------------------------
# FIGURE 3 — STABILITY SCATTER
# stability score vs mean SHAP
# ----------------------------
fig, ax = plt.subplots(figsize=(10, 6))

scatter_colors = stability_df["stability_class"].map(color_map)

ax.scatter(
    stability_df["mean_shap_across_folds"],
    stability_df["stability_score"],
    c=scatter_colors,
    alpha=0.7,
    s=60,
    edgecolors="white"
)

# label top 10 candidates
for _, row in candidate_biomarkers.head(10).iterrows():
    ax.annotate(
        row["probe"],
        (row["mean_shap_across_folds"], row["stability_score"]),
        fontsize=7,
        xytext=(5, 3),
        textcoords="offset points"
    )

ax.axhline(y=0.8, color="red", linestyle="--",
           alpha=0.6, label="Biomarker threshold")
ax.set_xlabel("Mean SHAP Value Across Folds", fontsize=12)
ax.set_ylabel("Stability Score (folds/5)",    fontsize=12)
ax.set_title(
    "Stability Score vs SHAP Importance\n"
    "GenoScope — Candidate Biomarker Identification",
    fontsize=13
)
ax.legend(handles=legend_elements + [
    plt.Line2D([0], [0], color="red",
               linestyle="--", label="Biomarker threshold")
], loc="upper left", fontsize=8)

plt.tight_layout()
plt.savefig("../figures/stability_vs_shap.png", dpi=150)
plt.close()
print("  figures/stability_vs_shap.png")

# ----------------------------
# FINAL SUMMARY
# ----------------------------
print("\n" + "="*50)
print("BIOMARKER STABILITY ANALYSIS COMPLETE")
print("="*50)
print(f"\nTotal probes tested     : {len(stability_df)}")
print(f"Candidate biomarkers    : {len(candidate_biomarkers)}")
print(f"Mean Jaccard similarity : {mean_jaccard:.3f}")
print(f"Mean CV accuracy        : {np.mean(fold_accuracies):.3f}")

print("\nFinal candidate biomarkers:")
for _, row in candidate_biomarkers.iterrows():
    print(
        f"  {row['probe']:20s}  "
        f"folds: {int(row['folds_in_top20'])}/5  "
        f"stability: {row['stability_score']:.1f}  "
        f"class: {row['stability_class']}"
    )

print("\nFiles saved:")
print("  results/stability_all_probes.csv")
print("  results/stable_biomarkers.csv")
print("  results/jaccard_similarity.csv")
print("  results/stability_per_fold.csv")
print("  figures/biomarker_stability.png")
print("  figures/jaccard_heatmap.png")
print("  figures/stability_vs_shap.png")
print("\nGenoScope pipeline complete!")
print("Next step: GitHub push")

