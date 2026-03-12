import pandas as pd
import numpy as np
import os
import pickle
import warnings
warnings.filterwarnings('ignore')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import RandomForestClassifier
from sklearn.svm             import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing   import LabelEncoder
from sklearn.metrics         import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score
)

# ----------------------------
# LOAD DATASET
# ----------------------------
print("Loading selected gene dataset...")

data = pd.read_csv("../processed/top200_genes_dataset.csv", index_col=0)

print("Dataset shape:", data.shape)
print("\nDisease distribution:")
print(data["disease"].value_counts())

# ----------------------------
# SPLIT FEATURES AND LABELS
# ----------------------------
X = data.drop(columns=["disease"]).copy()
y = data["disease"].copy()

print("\nFeature matrix:", X.shape)
print("Labels:", y.shape)

# ----------------------------
# ENCODE LABELS
# ----------------------------
print("\nEncoding disease labels...")

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

print("Classes:")
for i, cls in enumerate(encoder.classes_):
    print(f"  {cls} → {i}")

# ----------------------------
# CROSS VALIDATION SETUP
# 5-fold is correct for 61 samples
# ----------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ----------------------------
# DEFINE 3 MODELS
# ----------------------------
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        C=0.1,
        random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        random_state=42,
        class_weight="balanced"
    ),
    "SVM": SVC(
        kernel="linear",
        probability=True,
        random_state=42,
        C=0.1
    )
}

# ----------------------------
# TRAIN AND CROSS VALIDATE
# ----------------------------
os.makedirs("../results", exist_ok=True)
os.makedirs("../figures", exist_ok=True)
os.makedirs("../models",  exist_ok=True)

cv_results = {}

for name, model in models.items():

    print(f"\n--- {name} ---")

    scores = cross_val_score(
        model, X, y_encoded,
        cv=cv, scoring="accuracy"
    )

    print("CV scores  :", scores.round(3))
    print("Mean       :", scores.mean().round(3))
    print("Std        :", scores.std().round(3))

    cv_results[name] = {
        "mean": scores.mean().round(3),
        "std" : scores.std().round(3)
    }

# ----------------------------
# TRAIN FINAL MODELS ON ALL DATA
# ----------------------------
print("\nTraining final models on full dataset...")

trained_models = {}

for name, model in models.items():
    model.fit(X, y_encoded)
    trained_models[name] = model
    print(f"  {name} trained")

# ----------------------------
# RISK SCORING PER PATIENT
# GenoScope unique feature
# probability of RA per patient
# ----------------------------
print("\n--- Generating Per-Patient Risk Scores ---")

ra_index = list(encoder.classes_).index("RA")

risk_table = pd.DataFrame(index=X.index)
risk_table["true_disease"] = y.values

for name, model in trained_models.items():
    col = name.lower().replace(" ", "_")
    risk_table[f"{col}_risk_score"] = \
        model.predict_proba(X)[:, ra_index].round(4)
    risk_table[f"{col}_prediction"] = \
        encoder.inverse_transform(model.predict(X))

def risk_level(score):
    if score >= 0.7:
        return "High Risk"
    elif score >= 0.4:
        return "Moderate Risk"
    else:
        return "Low Risk"

risk_table["risk_level"] = \
    risk_table["random_forest_risk_score"].apply(risk_level)

print("\nSample Risk Scores (first 10):")
print(risk_table.head(10).to_string())

# ----------------------------
# SAVE RISK SCORES AND RESULTS
# ----------------------------
risk_table.to_csv("../results/patient_risk_scores.csv")

comparison_df = pd.DataFrame({
    "model"        : list(cv_results.keys()),
    "mean_accuracy": [v["mean"] for v in cv_results.values()],
    "std_accuracy" : [v["std"]  for v in cv_results.values()]
})
comparison_df.to_csv("../results/model_comparison.csv", index=False)

# save models
for name, model in trained_models.items():
    fname = name.lower().replace(" ", "_")
    with open(f"../models/{fname}.pkl", "wb") as f:
        pickle.dump(model, f)

with open("../models/label_encoder.pkl", "wb") as f:
    pickle.dump(encoder, f)

print("\nModels saved to models/")

# ----------------------------
# FIGURE 1 — CONFUSION MATRICES
# ----------------------------
print("\nGenerating figures...")

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, (name, model) in zip(axes, trained_models.items()):
    ConfusionMatrixDisplay(
        confusion_matrix(y_encoded, model.predict(X)),
        display_labels=encoder.classes_
    ).plot(ax=ax, colorbar=False)
    ax.set_title(name, fontsize=11)

plt.suptitle(
    "Confusion Matrices — GenoScope Autoimmune Risk Model",
    fontsize=13
)
plt.tight_layout()
plt.savefig("../figures/confusion_matrices.png", dpi=150)
plt.close()

# ----------------------------
# FIGURE 2 — RISK SCORE DISTRIBUTION
# ----------------------------
fig, ax = plt.subplots(figsize=(12, 5))

colors = {"Healthy": "green", "OA": "orange", "RA": "red"}

for disease in ["Healthy", "OA", "RA"]:
    subset = risk_table[risk_table["true_disease"] == disease]
    ax.scatter(
        range(len(subset)),
        subset["random_forest_risk_score"],
        label=disease,
        color=colors[disease],
        alpha=0.8,
        s=70
    )

ax.axhline(
    y=0.7, color="red",
    linestyle="--", alpha=0.5,
    label="High Risk threshold (0.7)"
)
ax.axhline(
    y=0.4, color="orange",
    linestyle="--", alpha=0.5,
    label="Moderate Risk threshold (0.4)"
)
ax.set_xlabel("Sample Index", fontsize=12)
ax.set_ylabel("RA Risk Score",  fontsize=12)
ax.set_title(
    "Per-Patient Autoimmune Risk Scores\n"
    "GenoScope — Random Forest Model",
    fontsize=13
)
ax.legend()
plt.tight_layout()
plt.savefig("../figures/risk_score_distribution.png", dpi=150)
plt.close()

# ----------------------------
# FIGURE 3 — MODEL COMPARISON
# ----------------------------
fig, ax = plt.subplots(figsize=(8, 5))

names  = list(cv_results.keys())
means  = [v["mean"] for v in cv_results.values()]
stds   = [v["std"]  for v in cv_results.values()]
colors = ["steelblue", "darkorange", "mediumseagreen"]

bars = ax.bar(names, means, yerr=stds,
              color=colors, capsize=6, width=0.4)

for bar, mean in zip(bars, means):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.04,
        f"{mean:.3f}",
        ha="center", fontsize=11
    )

ax.set_ylabel("Cross-Validation Accuracy", fontsize=12)
ax.set_title(
    "Model Performance Comparison\n"
    "GenoScope — 5-Fold Cross Validation",
    fontsize=13
)
ax.set_ylim(0, 1.15)
plt.tight_layout()
plt.savefig("../figures/model_comparison.png", dpi=150)
plt.close()

print("  figures/confusion_matrices.png")
print("  figures/risk_score_distribution.png")
print("  figures/model_comparison.png")

print("\nModel training complete!")
print("\nFinal Summary:")
for name, res in cv_results.items():
    print(f"  {name:25s} accuracy: {res['mean']} ± {res['std']}")
print(f"\n  Risk scores generated for {len(risk_table)} patients")
print("  Ready for SHAP interpretation")
