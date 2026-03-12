import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
import os


# ----------------------------
# FUNCTION: Extract GEO matrix
# ----------------------------
def load_geo_matrix(filepath):

    start = None
    end = None

    with open(filepath) as f:
        lines = f.readlines()

    for i, line in enumerate(lines):

        if "!series_matrix_table_begin" in line:
            start = i + 1

        if "!series_matrix_table_end" in line:
            end = i
            break

    df = pd.read_csv(
        filepath,
        sep="\t",
        skiprows=start,
        nrows=end-start
    )

    return df


# ----------------------------
# FUNCTION: Clean dataset
# ----------------------------
def clean_dataset(df):

    print("Original shape:", df.shape)

    # set probe id
    df = df.set_index("ID_REF")

    # convert numeric
    df = df.apply(pd.to_numeric, errors="coerce")

    # missing values
    df = df.fillna(df.mean())

    # log transform
    df = np.log2(df + 1)

    # transpose so samples are rows
    df = df.T

    print("After transpose:", df.shape)

    return df


# ----------------------------
# FUNCTION: Normalize
# ----------------------------
def normalize_dataset(df):

    scaler = StandardScaler()

    scaled = scaler.fit_transform(df)

    scaled = pd.DataFrame(
        scaled,
        index=df.index,
        columns=df.columns
    )

    return scaled


# ----------------------------
# FUNCTION: Remove low variance genes
# ----------------------------
def remove_low_variance(df):

    selector = VarianceThreshold(threshold=0.01)

    filtered = selector.fit_transform(df)

    selected_genes = df.columns[selector.get_support()]

    filtered = pd.DataFrame(
        filtered,
        index=df.index,
        columns=selected_genes
    )

    print("After variance filter:", filtered.shape)

    return filtered


# ----------------------------
# LOAD DATASETS
# ----------------------------
print("Loading datasets...")

gse12021 = load_geo_matrix("../data/GSE12021-GPL96_series_matrix.txt")
gse55235 = load_geo_matrix("../data/GSE55235_series_matrix.txt")

# ----------------------------
# CLEAN DATA
# ----------------------------
print("\nCleaning GSE12021")
gse12021 = clean_dataset(gse12021)

print("\nCleaning GSE55235")
gse55235 = clean_dataset(gse55235)


# ----------------------------
# NORMALIZE
# ----------------------------
print("\nNormalizing datasets")

gse12021 = normalize_dataset(gse12021)
gse55235 = normalize_dataset(gse55235)


# ----------------------------
# REMOVE LOW VARIANCE GENES
# ----------------------------
print("\nRemoving low variance genes")

gse12021 = remove_low_variance(gse12021)
gse55235 = remove_low_variance(gse55235)


# ----------------------------
# SAVE CLEAN DATA
# ----------------------------
os.makedirs("../processed", exist_ok=True)
gse12021.to_csv("../processed/gse12021_clean.csv")
gse55235.to_csv("../processed/gse55235_clean.csv")
print("\nPreprocessing complete!")

print("Saved files:")
print("processed/gse12021_clean.csv")
print("processed/gse55235_clean.csv")