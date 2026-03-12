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
# LOAD MODEL AND ENCODER
# ----------------------------
print("\nLoading trained models...")

with open("../models/random_forest.pkl", "rb") as f:
    model = pickle.load(f)

with open("../models/label_encoder.pkl", "rb") as f:
    encoder = pickle.load(f)

print("Model loaded  : Random Forest")
print("Classes       :", list(encoder.classes_))

ra_index = list(encoder.classes_).index("RA")
print("RA class index:", ra_index)

# ----------------------------
# COMPUTE SHAP VALUES
# ----------------------------
print("\nComputing SHAP values...")
print("This may take 30-60 seconds...")

explainer   = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

print("Raw SHAP type :", type(shap_values))

# ----------------------------
# HANDLE OLD AND NEW SHAP
# Old: list of arrays (n_samples, n_features)
# New: single array (n_samples, n_features, n_classes)
# ----------------------------
if isinstance(shap_values, list):
    # old SHAP format
    print("SHAP format   : list (old version)")
    shap_ra = shap_values[ra_index]

elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
    # new SHAP format (n_samples, n_features, n_classes)
    print("SHAP format   : 3D array (new version)")
    shap_ra = shap_values[:, :, ra_index]

elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 2:
    # binary or already extracted
    print("SHAP format   : 2D array")
    shap_ra = shap_values

else:
    raise ValueError(f"Unexpected SHAP format: {type(shap_values)}, shape: {np.array(shap_values).shape}")

print("SHAP RA shape :", shap_ra.shape)
print("Expected shape: (61, 200)")

# ----------------------------
# GLOBAL GENE IMPORTANCE
# ----------------------------
print("\nCalculating global gene importance...")

mean_abs_shap = np.abs(shap_ra).mean(axis=0)

importance_df = pd.DataFrame({
    "probe"        : X.columns,
    "mean_abs_shap": mean_abs_shap
}).sort_values(
    "mean_abs_shap",
    ascending=False
).reset_index(drop=True)

importance_df["rank"] = importance_df.index + 1

print("\nTop 20 most important probes:")
print(importance_df.head(20).to_string(index=False))

# ----------------------------
# SAVE OUTPUTS
# ----------------------------
os.makedirs("../results", exist_ok=True)
os.makedirs("../figures", exist_ok=True)

importance_df.to_csv(
    "../results/shap_gene_importance.csv",
    index=False
)

shap_per_patient = pd.DataFrame(
    shap_ra,
    index=X.index,
    columns=X.columns
)
shap_per_patient["true_disease"] = y.values
shap_per_patient.to_csv("../results/shap_per_patient.csv")

print("\nSaved: results/shap_gene_importance.csv")
print("Saved: results/shap_per_patient.csv")

# ----------------------------
# FIGURE 1 — SHAP SUMMARY PLOT
# ----------------------------
print("\nGenerating figures...")

plt.figure()
shap.summary_plot(
    shap_ra,
    X,
    show=False,
    max_display=20
)
plt.title(
    "SHAP Summary — Gene Effect on RA Risk\n"
    "GenoScope — Autoimmune Risk Analysis",
    fontsize=12
)
plt.tight_layout()
plt.savefig(
    "../figures/shap_summary_plot.png",
    bbox_inches="tight",
    dpi=150
)
plt.close()
print("  figures/shap_summary_plot.png")

# ----------------------------
# FIGURE 2 — TOP 20 BAR PLOT
# ----------------------------
top20 = importance_df.head(20)

fig, ax = plt.subplots(figsize=(10, 7))
ax.barh(
    top20["probe"][::-1],
    top20["mean_abs_shap"][::-1],
    color="steelblue",
    edgecolor="white"
)
ax.set_xlabel("Mean |SHAP Value| — Impact on RA Risk", fontsize=12)
ax.set_ylabel("Probe ID", fontsize=12)
ax.set_title(
    "Top 20 Probes Driving RA Risk Prediction\n"
    "GenoScope — Explainable Genomic Risk",
    fontsize=13
)
plt.tight_layout()
plt.savefig("../figures/shap_bar_plot.png", dpi=150)
plt.close()
print("  figures/shap_bar_plot.png")

# ----------------------------
# FIGURE 3 — SHAP HEATMAP
# ----------------------------
top20_probes = importance_df.head(20)["probe"].tolist()

shap_heatmap = pd.DataFrame(
    shap_ra,
    index=X.index,
    columns=X.columns
)[top20_probes]

sort_order   = y.map({"Healthy": 0, "OA": 1, "RA": 2})
shap_heatmap = shap_heatmap.iloc[sort_order.argsort()]
y_sorted     = y.iloc[sort_order.argsort()]

fig, ax = plt.subplots(figsize=(14, 8))
im = ax.imshow(
    shap_heatmap.values,
    aspect="auto",
    cmap="RdBu_r",
    vmin=-0.15,
    vmax=0.15
)

ax.set_xticks(range(len(top20_probes)))
ax.set_xticklabels(top20_probes, rotation=90, fontsize=8)
ax.set_yticks(range(len(shap_heatmap)))
ax.set_yticklabels(
    [f"{s} ({d})" for s, d in
     zip(shap_heatmap.index, y_sorted.values)],
    fontsize=7
)

healthy_count = (y_sorted == "Healthy").sum()
oa_count      = (y_sorted == "OA").sum()
ax.axhline(y=healthy_count - 0.5,            color="black", linewidth=1.5)
ax.axhline(y=healthy_count + oa_count - 0.5, color="black", linewidth=1.5)

plt.colorbar(im, ax=ax, label="SHAP Value")
ax.set_title(
    "SHAP Heatmap — Patients × Top 20 Risk Probes\n"
    "GenoScope — Autoimmune Risk Interpretation",
    fontsize=13
)
ax.set_xlabel("Probe ID",       fontsize=11)
ax.set_ylabel("Patient Sample", fontsize=11)
plt.tight_layout()
plt.savefig("../figures/shap_heatmap.png", dpi=150)
plt.close()
print("  figures/shap_heatmap.png")

# ----------------------------
# FIGURE 4 — SINGLE PATIENT
# highest risk RA sample
# ----------------------------
ra_mask    = y == "RA"
ra_X       = X[ra_mask]
ra_risk    = model.predict_proba(ra_X)[:, ra_index]
top_idx    = ra_risk.argmax()
top_sample = ra_X.index[top_idx]
top_score  = ra_risk.max()

sample_loc  = X.index.get_loc(top_sample)
sample_shap = pd.DataFrame({
    "probe"     : X.columns,
    "shap_value": shap_ra[sample_loc]
}).sort_values("shap_value", ascending=False)

plot_sample = pd.concat([
    sample_shap.head(10),
    sample_shap.tail(10)
])

colors = [
    "red" if v > 0 else "royalblue"
    for v in plot_sample["shap_value"]
]

fig, ax = plt.subplots(figsize=(10, 7))
ax.barh(
    plot_sample["probe"][::-1],
    plot_sample["shap_value"][::-1],
    color=colors[::-1],
    edgecolor="white"
)
ax.axvline(x=0, color="black", linewidth=0.8)
ax.set_xlabel("SHAP Value", fontsize=12)
ax.set_title(
    f"Single Patient Explanation — {top_sample}\n"
    f"True Disease: RA  |  Risk Score: {top_score:.3f}\n"
    "Red = increases RA risk  |  Blue = decreases RA risk",
    fontsize=11
)
plt.tight_layout()
plt.savefig("../figures/shap_sample_explanation.png", dpi=150)
plt.close()
print("  figures/shap_sample_explanation.png")

# ----------------------------
# FINAL SUMMARY
# ----------------------------
print("\nSHAP Analysis Complete!")
print("\nTop 10 candidate biomarker probes:")
print(
    importance_df.head(10)[
        ["rank", "probe", "mean_abs_shap"]
    ].to_string(index=False)
)
print("\nFiles saved:")
print("  results/shap_gene_importance.csv")
print("  results/shap_per_patient.csv")
print("  figures/shap_summary_plot.png")
print("  figures/shap_bar_plot.png")
print("  figures/shap_heatmap.png")
print("  figures/shap_sample_explanation.png")
print("\nReady for biomarker stability analysis")

