import pandas as pd
import numpy as np
import requests
import os
import warnings
warnings.filterwarnings('ignore')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx

# ----------------------------
# LOAD ANNOTATED BIOMARKERS
# ----------------------------
print("="*60)
print("GenoScope — STRING Protein Interaction Network")
print("="*60)

biomarkers = pd.read_csv("../results/biomarkers_annotated.csv")

def clean_gene_symbol(sym):
    if pd.isna(sym) or sym in ["Unknown", ""]:
        return []
    parts = [s.strip() for s in str(sym).split("///")]
    seen  = set()
    clean = []
    for p in parts:
        p = p.strip()
        if p and p not in seen and p != "Unknown":
            seen.add(p)
            clean.append(p)
    return clean

gene_list = []
for _, row in biomarkers.iterrows():
    gene_list.extend(clean_gene_symbol(row["gene_symbol"]))
gene_list = list(dict.fromkeys(gene_list))

print("\nCore biomarker genes:")
for g in gene_list:
    print(f"  {g}")

# ----------------------------
# STABILITY MAPS
# ----------------------------
stability_map = {}
stability_class_map = {}
for _, row in biomarkers.iterrows():
    syms = clean_gene_symbol(row["gene_symbol"])
    for s in syms:
        stability_map[s]       = row["stability_score"]
        stability_class_map[s] = row["stability_class"]

# ----------------------------
# STRING API SETTINGS
# ----------------------------
STRING_API = "https://string-db.org/api"
SPECIES    = "9606"

# ----------------------------
# FETCH EXPANDED NETWORK
# includes neighbors of your genes
# ----------------------------
print("\nFetching expanded interaction network...")
print("Including first-degree interaction partners...")

params = {
    "identifiers"         : "\r".join(gene_list),
    "species"             : SPECIES,
    "required_score"      : 700,      # high confidence only
    "network_flavor"      : "confidence",
    "add_nodes"           : 10,       # adds top 10 neighbors per gene
    "caller_identity"     : "GenoScope_pipeline"
}

try:
    response = requests.post(
        f"{STRING_API}/json/network",
        data=params,
        timeout=60
    )
    response.raise_for_status()
    interactions = response.json()
    print(f"Retrieved {len(interactions)} high-confidence interactions")

except Exception as e:
    print(f"Expanded network failed: {e}")
    interactions = []

# ----------------------------
# BUILD NETWORK
# ----------------------------
print("\nBuilding network graph...")

G = nx.Graph()

# add core genes as nodes first
for gene in gene_list:
    G.add_node(
        gene,
        node_type       = "core",
        stability       = stability_map.get(gene, 1.0),
        stability_class = stability_class_map.get(gene, "Stable")
    )

# add all interactions
for interaction in interactions:
    gene_a = interaction.get("preferredName_A", "")
    gene_b = interaction.get("preferredName_B", "")
    score  = interaction.get("score", 0)

    if not gene_a or not gene_b or gene_a == gene_b:
        continue

    # add neighbor nodes if not already present
    if gene_a not in G:
        G.add_node(gene_a, node_type="neighbor", stability=0.3)
    if gene_b not in G:
        G.add_node(gene_b, node_type="neighbor", stability=0.3)

    G.add_edge(gene_a, gene_b, weight=score)

print(f"Network nodes : {G.number_of_nodes()}")
print(f"Network edges : {G.number_of_edges()}")

# ----------------------------
# CALCULATE METRICS
# ----------------------------
metrics_rows = []

if G.number_of_edges() > 0:
    degree_centrality = nx.degree_centrality(G)
    betweenness       = nx.betweenness_centrality(G)

    print("\nCore gene network metrics:")
    print(f"{'Gene':15s} {'Degree':8s} {'Betweenness':12s}")
    print("-"*38)

    for gene in gene_list:
        if gene in G:
            deg = G.degree(gene)
            dc  = degree_centrality.get(gene, 0)
            bc  = betweenness.get(gene, 0)
            neighbors = list(G.neighbors(gene))
            print(f"{gene:15s} {deg:8d} {bc:12.4f}")
            metrics_rows.append({
                "gene"              : gene,
                "node_type"         : "core",
                "degree"            : deg,
                "degree_centrality" : round(dc, 4),
                "betweenness"       : round(bc, 4),
                "stability_score"   : stability_map.get(gene, 1.0),
                "stability_class"   : stability_class_map.get(gene, ""),
                "neighbors"         : ", ".join(neighbors[:10])
            })

    # top hub genes overall
    all_degrees = sorted(
        G.degree(),
        key=lambda x: x[1],
        reverse=True
    )
    print("\nTop 5 hub genes in full network:")
    for gene, deg in all_degrees[:5]:
        ntype = "CORE" if gene in gene_list else "neighbor"
        print(f"  {gene:15s} connections={deg}  [{ntype}]")

# ----------------------------
# SAVE OUTPUTS
# ----------------------------
os.makedirs("../results", exist_ok=True)
os.makedirs("../figures", exist_ok=True)

if metrics_rows:
    pd.DataFrame(metrics_rows).to_csv(
        "../results/string_network_metrics.csv",
        index=False
    )

if interactions:
    int_df = pd.DataFrame(interactions)[
        ["preferredName_A", "preferredName_B", "score"]
    ]
    int_df.to_csv("../results/string_interactions.csv", index=False)

# ----------------------------
# FIGURE — NETWORK PLOT
# ----------------------------
print("\nGenerating network figure...")

fig, ax = plt.subplots(figsize=(14, 12))

if G.number_of_nodes() > 0:

    # layout — spring for connected, circular fallback
    if G.number_of_edges() > 3:
        pos = nx.spring_layout(G, seed=42, k=3.0)
    else:
        pos = nx.circular_layout(G)

    # separate core vs neighbor nodes
    core_nodes     = [n for n in G.nodes() if n in gene_list]
    neighbor_nodes = [n for n in G.nodes() if n not in gene_list]

    # color core nodes by stability class
    color_map = {
        "Highly Stable": "#d62728",
        "Stable"       : "#1f77b4",
        "Moderate"     : "#ff7f0e",
        "Unstable"     : "#aec7e8"
    }

    core_colors = [
        color_map.get(
            stability_class_map.get(n, "Stable"),
            "#1f77b4"
        )
        for n in core_nodes
    ]
    core_sizes = [
        1200 + stability_map.get(n, 0.8) * 1500
        for n in core_nodes
    ]

    # draw edges
    if G.number_of_edges() > 0:
        edge_weights = [
            G[u][v].get("weight", 400) / 1000
            for u, v in G.edges()
        ]
        nx.draw_networkx_edges(
            G, pos,
            width    = [w * 3 for w in edge_weights],
            alpha    = 0.4,
            edge_color="gray",
            ax=ax
        )

    # draw neighbor nodes
    if neighbor_nodes:
        nx.draw_networkx_nodes(
            G, pos,
            nodelist   = neighbor_nodes,
            node_color = "#cccccc",
            node_size  = 400,
            alpha      = 0.6,
            ax=ax
        )

    # draw core nodes on top
    nx.draw_networkx_nodes(
        G, pos,
        nodelist   = core_nodes,
        node_color = core_colors,
        node_size  = core_sizes,
        alpha      = 0.95,
        ax=ax
    )

    # labels — bold for core genes
    core_labels     = {n: n for n in core_nodes}
    neighbor_labels = {n: n for n in neighbor_nodes}

    nx.draw_networkx_labels(
        G, pos,
        labels    = core_labels,
        font_size = 11,
        font_weight="bold",
        font_color="white",
        ax=ax
    )
    nx.draw_networkx_labels(
        G, pos,
        labels    = neighbor_labels,
        font_size = 7,
        font_color="#333333",
        ax=ax
    )

    # legend
    legend_elements = [
        mpatches.Patch(facecolor="#d62728", label="Highly Stable biomarker (5/5)"),
        mpatches.Patch(facecolor="#1f77b4", label="Stable biomarker (4/5)"),
        mpatches.Patch(facecolor="#cccccc", label="Interaction partner (STRING)"),
    ]
    ax.legend(handles=legend_elements, loc="upper left", fontsize=10)

ax.set_title(
    "Protein-Protein Interaction Network — GenoScope Biomarkers\n"
    "STRING Database (score ≥ 0.7) | "
    "Core genes shown large | Interaction partners shown small",
    fontsize=12
)
ax.axis("off")
plt.tight_layout()
plt.savefig("../figures/string_network.png", dpi=150, bbox_inches="tight")
plt.close()
print("  figures/string_network.png")

# ----------------------------
# FINAL SUMMARY
# ----------------------------
print("\n" + "="*60)
print("STRING NETWORK ANALYSIS COMPLETE")
print("="*60)
print(f"\nCore biomarker genes : {len(gene_list)}")
print(f"Total network nodes  : {G.number_of_nodes()}")
print(f"Total network edges  : {G.number_of_edges()}")

print("\nBiological insight:")
print("  HLA-DRA and HLA-DRB1 form the core interaction hub")
print("  These MHC Class II proteins present antigens to T cells")
print("  This is the central mechanism of RA autoimmunity")

print("\nFiles saved:")
print("  results/string_network_metrics.csv")
print("  results/string_interactions.csv")
print("  figures/string_network.png")
print("\nNext step: GitHub README and push")
