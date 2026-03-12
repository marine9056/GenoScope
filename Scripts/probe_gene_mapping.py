import pandas as pd
import numpy as np
import os
import requests
import warnings
warnings.filterwarnings('ignore')

# ----------------------------
# DOWNLOAD GPL96 ANNOTATION
# Using GEO API direct download
# ----------------------------
print("="*55)
print("GenoScope — Probe to Gene Mapping")
print("Platform: GPL96 Affymetrix Human Genome U133A")
print("="*55)

annotation_path = "../data/GPL96_annotation.txt"
os.makedirs("../data", exist_ok=True)

if os.path.exists(annotation_path):
    print("\nAnnotation file already exists — skipping download.")
else:
    print("\nDownloading GPL96 annotation from NCBI GEO...")
    print("File size ~12MB, this may take 1-2 minutes...")

    url = (
        "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi"
        "?acc=GPL96&targ=self&view=full&form=text"
    )

    try:
        response = requests.get(url, stream=True, timeout=180)
        response.raise_for_status()

        with open(annotation_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)

        print("Download complete.")

    except Exception as e:
        print(f"\nDownload failed: {e}")
        print("\nManual download instructions:")
        print("1. Open this URL in your browser:")
        print("   https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL96&targ=self&view=full&form=text")
        print("2. Save the page as: GenoScope/data/GPL96_annotation.txt")
        print("3. Re-run this script")
        exit(1)

# ----------------------------
# PARSE ANNOTATION FILE
# ----------------------------
print("\nParsing annotation file...")

probes     = []
gene_syms  = []
gene_names = []
entrez_ids = []

in_table = False
headers  = []
sym_col  = name_col = entrez_col = None

with open(annotation_path, "r", encoding="utf-8", errors="replace") as f:
    for line in f:
        line = line.strip()

        if line.startswith("!platform_table_begin"):
            in_table = True
            continue

        if line.startswith("!platform_table_end"):
            break

        if not in_table:
            continue

        parts = line.split("\t")

        # parse header row
        if not headers:
            headers = parts
            print(f"Annotation columns: {len(headers)}")

            for i, h in enumerate(headers):
                h_lower = h.lower().strip()
                if h_lower in ["gene symbol", "gene_symbol"]:
                    sym_col = i
                if h_lower in ["gene title", "gene_title"]:
                    name_col = i
                if "entrez" in h_lower:
                    entrez_col = i

            print(f"  Gene Symbol column : {sym_col} → {headers[sym_col] if sym_col is not None else 'NOT FOUND'}")
            print(f"  Gene Title column  : {name_col} → {headers[name_col] if name_col is not None else 'NOT FOUND'}")
            continue

        if len(parts) < 2:
            continue

        probe_id = parts[0].strip()

        # gene symbol
        sym = ""
        if sym_col is not None and sym_col < len(parts):
            sym = parts[sym_col].strip()

        # gene name
        name = ""
        if name_col is not None and name_col < len(parts):
            name = parts[name_col].strip()

        # entrez id
        entrez = ""
        if entrez_col is not None and entrez_col < len(parts):
            entrez = parts[entrez_col].strip()

        probes.append(probe_id)
        gene_syms.append(sym if sym not in ["", "---"] else "")
        gene_names.append(name)
        entrez_ids.append(entrez)

# ----------------------------
# BUILD ANNOTATION DATAFRAME
# ----------------------------
annotation_df = pd.DataFrame({
    "probe"      : probes,
    "gene_symbol": gene_syms,
    "gene_name"  : gene_names,
    "entrez_id"  : entrez_ids
})

annotation_df = annotation_df[annotation_df["probe"] != ""]
annotation_df = annotation_df.drop_duplicates(subset="probe")

print(f"\nTotal probes in annotation : {len(annotation_df)}")
print(f"Probes with gene symbols   : {(annotation_df['gene_symbol'] != '').sum()}")

# ----------------------------
# LOAD YOUR RESULTS
# ----------------------------
print("\nLoading candidate biomarkers...")

biomarkers = pd.read_csv("../results/stable_biomarkers.csv")
top200     = pd.read_csv("../results/shap_gene_importance.csv")

print(f"Candidate biomarkers : {len(biomarkers)}")
print(f"Top 200 probes       : {len(top200)}")

# ----------------------------
# MAP PROBES TO GENES
# ----------------------------
print("\nMapping probe IDs to gene symbols...")

probe_to_symbol = dict(zip(annotation_df["probe"], annotation_df["gene_symbol"]))
probe_to_name   = dict(zip(annotation_df["probe"], annotation_df["gene_name"]))
probe_to_entrez = dict(zip(annotation_df["probe"], annotation_df["entrez_id"]))

biomarkers["gene_symbol"] = biomarkers["probe"].map(probe_to_symbol).fillna("Unknown")
biomarkers["gene_name"]   = biomarkers["probe"].map(probe_to_name).fillna("Unknown")
biomarkers["entrez_id"]   = biomarkers["probe"].map(probe_to_entrez).fillna("")

top200["gene_symbol"] = top200["probe"].map(probe_to_symbol).fillna("Unknown")
top200["gene_name"]   = top200["probe"].map(probe_to_name).fillna("Unknown")
top200["entrez_id"]   = top200["probe"].map(probe_to_entrez).fillna("")

# ----------------------------
# PRINT FINAL BIOMARKER TABLE
# ----------------------------
print("\n" + "="*65)
print("FINAL CANDIDATE BIOMARKERS WITH GENE ANNOTATIONS")
print("="*65)

display_cols = [
    "probe", "gene_symbol", "gene_name",
    "folds_in_top20", "stability_score", "stability_class"
]
print(biomarkers[display_cols].to_string(index=False))

# ----------------------------
# SAVE ANNOTATED RESULTS
# ----------------------------
os.makedirs("../results", exist_ok=True)

biomarkers.to_csv("../results/biomarkers_annotated.csv", index=False)
top200.to_csv("../results/top200_annotated.csv",         index=False)

print("\nFiles saved:")
print("  results/biomarkers_annotated.csv")
print("  results/top200_annotated.csv")

# ----------------------------
# FINAL SUMMARY
# ----------------------------
print("\n" + "="*65)
print("GENOSCOPE — FINAL BIOMARKER SUMMARY")
print("="*65)

print("\nHighly Stable Biomarkers (5/5 folds):")
for _, row in biomarkers[biomarkers["stability_class"] == "Highly Stable"].iterrows():
    sym = row["gene_symbol"] if row["gene_symbol"] not in ["", "Unknown"] else "Unmapped"
    print(f"  {row['probe']:20s} → {sym:15s} | {str(row['gene_name'])[:45]}")

print("\nStable Biomarkers (4/5 folds):")
for _, row in biomarkers[biomarkers["stability_class"] == "Stable"].iterrows():
    sym = row["gene_symbol"] if row["gene_symbol"] not in ["", "Unknown"] else "Unmapped"
    print(f"  {row['probe']:20s} → {sym:15s} | {str(row['gene_name'])[:45]}")

print("\nNext step: Pathway enrichment analysis")
