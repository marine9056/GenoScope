import pandas as pd
import numpy as np
import requests
import json
import time
import os
import warnings
warnings.filterwarnings('ignore')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ----------------------------
# LOAD ANNOTATED BIOMARKERS
# ----------------------------
print("="*60)
print("GenoScope — Pathway Enrichment Analysis")
print("Tool: Enrichr API")
print("="*60)

biomarkers = pd.read_csv("../results/biomarkers_annotated.csv")

print(f"\nLoaded {len(biomarkers)} candidate biomarkers")

# ----------------------------
# CLEAN GENE SYMBOLS
# handle entries like
# "HLA-DRB1 /// HLA-DRB1"
# ----------------------------
def clean_gene_symbol(sym):
    if pd.isna(sym) or sym in ["Unknown", ""]:
        return []
    # split on /// separator
    parts = [s.strip() for s in str(sym).split("///")]
    # take unique, non-empty
    seen = set()
    clean = []
    for p in parts:
        p = p.strip()
        if p and p not in seen and p != "Unknown":
            seen.add(p)
            clean.append(p)
    return clean

all_genes = []
for _, row in biomarkers.iterrows():
    all_genes.extend(clean_gene_symbol(row["gene_symbol"]))

# deduplicate
gene_list = list(dict.fromkeys(all_genes))

print("\nGene symbols for enrichment:")
for g in gene_list:
    print(f"  {g}")

print(f"\nTotal unique genes: {len(gene_list)}")

# ----------------------------
# ENRICHR API FUNCTIONS
# ----------------------------
ENRICHR_BASE = "https://maayanlab.cloud/Enrichr"

def enrichr_add_list(genes):
    """Submit gene list and get userListId."""
    genes_str = "\n".join(genes)
    payload   = {
        "list"       : (None, genes_str),
        "description": (None, "GenoScope RA biomarkers")
    }
    response = requests.post(
        f"{ENRICHR_BASE}/addList",
        files=payload,
        timeout=30
    )
    response.raise_for_status()
    data = response.json()
    return data["userListId"]

def enrichr_get_results(user_list_id, gene_set_library):
    """Get enrichment results for a given library."""
    url = (
        f"{ENRICHR_BASE}/enrich"
        f"?userListId={user_list_id}"
        f"&backgroundType={gene_set_library}"
    )
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    data = response.json()
    return data.get(gene_set_library, [])

def parse_enrichr_results(results, library_name):
    """Convert raw Enrichr results to dataframe."""
    if not results:
        return pd.DataFrame()

    rows = []
    for r in results:
        # Enrichr result format:
        # [rank, term, p_val, z_score, combined_score,
        #  overlapping_genes, adj_p_val, ...]
        rows.append({
            "rank"             : r[0],
            "term"             : r[1],
            "p_value"          : r[2],
            "z_score"          : r[3],
            "combined_score"   : r[4],
            "overlapping_genes": ", ".join(r[5]),
            "adj_p_value"      : r[6],
            "library"          : library_name
        })

    df = pd.DataFrame(rows)
    df = df.sort_values("adj_p_value").reset_index(drop=True)
    return df

# ----------------------------
# DATABASES TO QUERY
# ----------------------------
libraries = {
    "KEGG_2021_Human"                   : "KEGG Pathways",
    "GO_Biological_Process_2023"        : "GO Biological Process",
    "Reactome_2022"                     : "Reactome",
    "WikiPathway_2023_Human"            : "WikiPathways",
    "MSigDB_Hallmark_2020"              : "MSigDB Hallmarks"
}

# ----------------------------
# SUBMIT GENE LIST TO ENRICHR
# ----------------------------
print("\nSubmitting gene list to Enrichr...")

try:
    user_list_id = enrichr_add_list(gene_list)
    print(f"Gene list submitted. ID: {user_list_id}")
except Exception as e:
    print(f"Enrichr submission failed: {e}")
    print("Check your internet connection and try again.")
    exit(1)

time.sleep(1)

# ----------------------------
# QUERY EACH DATABASE
# ----------------------------
os.makedirs("../results", exist_ok=True)
os.makedirs("../figures", exist_ok=True)

all_results   = {}
summary_rows  = []

for library, display_name in libraries.items():

    print(f"\nQuerying {display_name}...")

    try:
        raw     = enrichr_get_results(user_list_id, library)
        df      = parse_enrichr_results(raw, display_name)

        if df.empty:
            print(f"  No results returned for {display_name}")
            continue

        # filter significant results
        sig_df  = df[df["adj_p_value"] < 0.05].copy()

        print(f"  Total pathways     : {len(df)}")
        print(f"  Significant (p<0.05): {len(sig_df)}")

        if not sig_df.empty:
            print(f"  Top 3 pathways:")
            for _, row in sig_df.head(3).iterrows():
                print(
                    f"    {row['term'][:55]:55s} "
                    f"adj_p={row['adj_p_value']:.4f}"
                )

        # save full results
        fname = library.replace(" ", "_")
        df.to_csv(f"../results/enrichment_{fname}.csv", index=False)

        all_results[library]  = df
        summary_rows.append({
            "database"            : display_name,
            "total_pathways"      : len(df),
            "significant_pathways": len(sig_df),
            "top_pathway"         : df.iloc[0]["term"] if not df.empty else "",
            "top_adj_p"           : df.iloc[0]["adj_p_value"] if not df.empty else 1.0
        })

        time.sleep(0.5)

    except Exception as e:
        print(f"  Error querying {display_name}: {e}")
        continue

# ----------------------------
# SAVE SUMMARY
# ----------------------------
summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv("../results/enrichment_summary.csv", index=False)

print("\n\nEnrichment Summary:")
print(summary_df.to_string(index=False))

# ----------------------------
# COMBINED SIGNIFICANT RESULTS
# ----------------------------
all_sig = []
for library, df in all_results.items():
    sig = df[df["adj_p_value"] < 0.05].head(10)
    all_sig.append(sig)

if all_sig:
    combined_sig = pd.concat(all_sig).sort_values("adj_p_value")
    combined_sig.to_csv("../results/enrichment_significant_all.csv", index=False)
    print(f"\nTotal significant pathways across all databases: {len(combined_sig)}")

# ----------------------------
# FIGURE 1 — KEGG BAR PLOT
# ----------------------------
print("\nGenerating figures...")

kegg_key = "KEGG_2021_Human"
if kegg_key in all_results:
    kegg_df = all_results[kegg_key]
    plot_df = kegg_df.head(15).copy()
    plot_df = plot_df.sort_values("combined_score", ascending=True)

    colors = [
        "darkred" if p < 0.05 else "steelblue"
        for p in plot_df["adj_p_value"]
    ]

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(
        plot_df["term"],
        plot_df["combined_score"],
        color=colors,
        edgecolor="white"
    )
    ax.set_xlabel("Combined Score", fontsize=12)
    ax.set_title(
        "KEGG Pathway Enrichment\n"
        "GenoScope — RA Candidate Biomarkers",
        fontsize=13
    )

    from matplotlib.patches import Patch
    legend = [
        Patch(facecolor="darkred",  label="Significant (adj p < 0.05)"),
        Patch(facecolor="steelblue", label="Not significant")
    ]
    ax.legend(handles=legend, loc="lower right")
    plt.tight_layout()
    plt.savefig("../figures/enrichment_KEGG.png", dpi=150)
    plt.close()
    print("  figures/enrichment_KEGG.png")

# ----------------------------
# FIGURE 2 — GO BP BAR PLOT
# ----------------------------
go_key = "GO_Biological_Process_2023"
if go_key in all_results:
    go_df   = all_results[go_key]
    plot_df = go_df.head(15).copy()
    plot_df = plot_df.sort_values("combined_score", ascending=True)

    colors = [
        "darkgreen" if p < 0.05 else "lightgreen"
        for p in plot_df["adj_p_value"]
    ]

    fig, ax = plt.subplots(figsize=(11, 7))
    ax.barh(
        plot_df["term"],
        plot_df["combined_score"],
        color=colors,
        edgecolor="white"
    )
    ax.set_xlabel("Combined Score", fontsize=12)
    ax.set_title(
        "GO Biological Process Enrichment\n"
        "GenoScope — RA Candidate Biomarkers",
        fontsize=13
    )
    plt.tight_layout()
    plt.savefig("../figures/enrichment_GO_BP.png", dpi=150)
    plt.close()
    print("  figures/enrichment_GO_BP.png")

# ----------------------------
# FIGURE 3 — DOTPLOT
# top results across databases
# ----------------------------
dot_rows = []
for library, display_name in libraries.items():
    if library in all_results:
        top5 = all_results[library].head(5)
        for _, row in top5.iterrows():
            dot_rows.append({
                "term"          : row["term"][:50],
                "database"      : display_name,
                "adj_p_value"   : row["adj_p_value"],
                "combined_score": row["combined_score"],
                "neg_log_p"     : -np.log10(max(row["adj_p_value"], 1e-10))
            })

if dot_rows:
    dot_df  = pd.DataFrame(dot_rows)
    top_dot = dot_df.sort_values("neg_log_p", ascending=False).head(25)

    fig, ax = plt.subplots(figsize=(12, 9))

    db_colors = {
        "KEGG Pathways"        : "red",
        "GO Biological Process": "green",
        "Reactome"             : "blue",
        "WikiPathways"         : "purple",
        "MSigDB Hallmarks"     : "orange"
    }

    for db in top_dot["database"].unique():
        subset = top_dot[top_dot["database"] == db]
        ax.scatter(
            subset["combined_score"],
            subset["term"],
            s=subset["neg_log_p"] * 20,
            c=db_colors.get(db, "gray"),
            alpha=0.8,
            label=db,
            edgecolors="white"
        )

    ax.set_xlabel("Combined Score", fontsize=12)
    ax.set_title(
        "Pathway Enrichment Dotplot — Top Results Across Databases\n"
        "GenoScope — RA Candidate Biomarkers",
        fontsize=13
    )
    ax.legend(
        loc="lower right",
        fontsize=8,
        title="Database"
    )
    plt.tight_layout()
    plt.savefig("../figures/enrichment_dotplot.png", dpi=150)
    plt.close()
    print("  figures/enrichment_dotplot.png")

# ----------------------------
# FINAL BIOLOGICAL SUMMARY
# ----------------------------
print("\n" + "="*60)
print("GENOSCOPE — BIOLOGICAL INTERPRETATION SUMMARY")
print("="*60)

print("\nCandidate Biomarker Genes:")
for g in gene_list:
    print(f"  {g}")

print("\nKey pathway findings:")
for library, df in all_results.items():
    display = libraries[library]
    sig     = df[df["adj_p_value"] < 0.05]
    if not sig.empty:
        print(f"\n  {display}:")
        for _, row in sig.head(5).iterrows():
            print(
                f"    • {row['term'][:55]:55s} "
                f"adj_p={row['adj_p_value']:.4f}  "
                f"genes={row['overlapping_genes']}"
            )

print("\n" + "="*60)
print("FILES SAVED")
print("="*60)
print("  results/enrichment_summary.csv")
print("  results/enrichment_significant_all.csv")
print("  results/enrichment_KEGG_2021_Human.csv")
print("  results/enrichment_GO_Biological_Process_2023.csv")
print("  results/enrichment_Reactome_2022.csv")
print("  figures/enrichment_KEGG.png")
print("  figures/enrichment_GO_BP.png")
print("  figures/enrichment_dotplot.png")
print("\nGenoScope analysis pipeline complete!")
print("Next step: GitHub push with README")
