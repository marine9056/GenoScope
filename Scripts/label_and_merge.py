import pandas as pd
import os

# ----------------------------
# LOAD PROCESSED DATASETS
# ----------------------------
print("Loading processed datasets...")

gse12021 = pd.read_csv("../processed/gse12021_clean.csv", index_col=0).copy()
gse55235 = pd.read_csv("../processed/gse55235_clean.csv", index_col=0).copy()

print("GSE12021 samples:", len(gse12021))
print("GSE55235 samples:", len(gse55235))

# ----------------------------
# LABEL GSE55235
# 10 Healthy, 10 OA, 10 RA
# ----------------------------
print("\nLabeling GSE55235...")

gse55235_labels = (
    ["Healthy"] * 10 +
    ["OA"] * 10 +
    ["RA"] * 10
)

gse55235 = gse55235.copy()
gse55235["disease"] = gse55235_labels

print("GSE55235 label counts:")
print(gse55235["disease"].value_counts())

# ----------------------------
# LABEL GSE12021
# 10 Healthy, 10 OA, 11 RA
# ----------------------------
print("\nLabeling GSE12021...")

total_12021 = len(gse12021)
print("Total samples in GSE12021:", total_12021)

gse12021_labels = (
    ["Healthy"] * 10 +
    ["OA"] * 10 +
    ["RA"] * (total_12021 - 20)
)

gse12021 = gse12021.copy()
gse12021["disease"] = gse12021_labels

print("GSE12021 label counts:")
print(gse12021["disease"].value_counts())

# ----------------------------
# SAVE LABELED DATASETS
# ----------------------------
gse55235.to_csv("../processed/gse55235_labeled.csv")
gse12021.to_csv("../processed/gse12021_labeled.csv")

print("\nLabeled datasets saved.")

# ----------------------------
# MERGE BOTH DATASETS
# Keep only common probes
# Handle disease column separately
# ----------------------------
print("\nMerging datasets...")

# separate features and labels
gse12021_features = gse12021.drop(columns=["disease"]).copy()
gse55235_features = gse55235.drop(columns=["disease"]).copy()

gse12021_labels_series = gse12021["disease"].copy()
gse55235_labels_series = gse55235["disease"].copy()

# find common probes
common_probes = gse12021_features.columns.intersection(gse55235_features.columns)
print("Common probes between datasets:", len(common_probes))

# filter to common probes only
gse12021_features = gse12021_features[common_probes]
gse55235_features = gse55235_features[common_probes]

# merge features
merged_features = pd.concat([gse12021_features, gse55235_features], axis=0)

# merge labels
merged_labels = pd.concat([gse12021_labels_series, gse55235_labels_series], axis=0)

# combine into final dataset
merged = merged_features.copy()
merged["disease"] = merged_labels.values

merged.index.name = "sample_id"

print("\nMerged dataset shape:", merged.shape)
print("\nDisease distribution:")
print(merged["disease"].value_counts())

# ----------------------------
# SAVE MERGED DATASET
# ----------------------------
merged.to_csv("../processed/merged_dataset.csv")

print("\nFiles saved:")
print("  processed/gse55235_labeled.csv")
print("  processed/gse12021_labeled.csv")
print("  processed/merged_dataset.csv")
print("\nLabeling and merging complete!")