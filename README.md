# 🧬 GenoScope — Interpretable Genomic Risk Scoring System

> An end-to-end computational genomics pipeline for autoimmune disease risk prediction, explainable biomarker discovery, and biological pathway analysis using GEO microarray data.

---

## 📌 Project Overview

GenoScope is a research-grade bioinformatics pipeline that estimates individual **Rheumatoid Arthritis (RA) risk** from synovial tissue gene expression profiles. Unlike standard classifiers, GenoScope produces a **per-patient risk score (0–1)**, explains each prediction using **SHAP gene-level contributions**, and identifies **stable candidate biomarkers** validated across cross-validation folds.

**Key features that distinguish GenoScope:**
- Per-sample RA risk probability score for every patient
- SHAP-based explainability — which genes drove each individual prediction
- Biomarker stability analysis across 5-fold cross-validation
- Probe-to-gene annotation using official GPL96 Affymetrix platform
- Pathway enrichment across KEGG, GO, Reactome, and WikiPathways
- STRING protein-protein interaction network of candidate biomarkers

---

## 🗂️ Repository Structure

```
GenoScope/
├── data/
│   ├── GSE12021-GPL96_series_matrix.txt     # Training dataset (GEO)
│   ├── GSE55235_series_matrix.txt           # Validation dataset (GEO)
│   └── GPL96_annotation.txt                 # Affymetrix probe annotation
│
├── Scripts/
│   ├── preprocess_data.py                   # Normalization and cleaning
│   ├── label_and_merge.py                   # Label assignment and merge
│   ├── feature_selection.py                 # ANOVA F-test top 200 probes
│   ├── model_training.py                    # LR + RF + SVM + risk scoring
│   ├── shap_interpretation.py               # SHAP explainability
│   ├── biomarker_stability.py               # Cross-validation stability
│   ├── probe_gene_mapping.py                # GPL96 probe annotation
│   ├── pathway_enrichment.py                # Enrichr API pathway analysis
│   └── string_network.py                    # STRING protein network
│
├── processed/
│   ├── gse12021_clean.csv
│   ├── gse55235_clean.csv
│   ├── merged_dataset.csv                   # 61 samples × 22,284 probes
│   └── top200_genes_dataset.csv             # 61 samples × 200 top probes
│
├── models/
│   ├── random_forest.pkl
│   ├── logistic_regression.pkl
│   ├── svm.pkl
│   └── label_encoder.pkl
│
├── results/
│   ├── patient_risk_scores.csv              # Per-patient RA risk scores
│   ├── model_comparison.csv                 # CV accuracy comparison
│   ├── shap_gene_importance.csv             # SHAP-ranked gene importance
│   ├── stable_biomarkers.csv                # Stability-filtered candidates
│   ├── biomarkers_annotated.csv             # Final annotated biomarkers
│   ├── enrichment_summary.csv               # Pathway enrichment summary
│   └── string_network_metrics.csv           # Network hub gene metrics
│
└── figures/                                 # 15 publication-style figures
    ├── top20_anova_probes.png
    ├── confusion_matrices.png
    ├── model_comparison.png
    ├── risk_score_distribution.png
    ├── shap_summary_plot.png
    ├── shap_bar_plot.png
    ├── shap_heatmap.png
    ├── shap_sample_explanation.png
    ├── biomarker_stability.png
    ├── jaccard_heatmap.png
    ├── stability_vs_shap.png
    ├── enrichment_KEGG.png
    ├── enrichment_GO_BP.png
    ├── enrichment_dotplot.png
    └── string_network.png
```

---

## 📊 Datasets

| Dataset | Accession | Samples | Tissue | Platform |
|---------|-----------|---------|--------|----------|
| Training | [GSE12021](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE12021) | 31 (10 Healthy, 10 OA, 11 RA) | Synovial tissue | Affymetrix GPL96 |
| Validation | [GSE55235](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE55235) | 30 (10 Healthy, 10 OA, 10 RA) | Synovial tissue | Affymetrix GPL96 |
| **Merged** | — | **61 total** | Synovial tissue | Affymetrix GPL96 |

Both datasets use the same Affymetrix Human Genome U133A platform (GPL96), ensuring direct probe-level compatibility across 22,284 common probes.

---

## ⚙️ Pipeline

```
Raw GEO Series Matrix Files
         ↓
  1. Preprocessing
     Log2 transform, StandardScaler normalization,
     missing value imputation, variance filtering
         ↓
  2. Label Assignment + Merge
     Healthy / OA / RA labels assigned per GEO metadata
     Two datasets merged on 22,284 common probes → 61 samples
         ↓
  3. Feature Selection
     ANOVA F-test across 3 disease groups
     22,284 probes → Top 200 (all p < 0.05)
         ↓
  4. Model Training + Risk Scoring
     Logistic Regression | Random Forest | SVM
     5-fold stratified cross-validation
     Per-patient RA risk score (0–1 probability)
         ↓
  5. SHAP Interpretation
     TreeExplainer on Random Forest
     Per-gene contribution per patient
     Global gene importance ranking
         ↓
  6. Biomarker Stability Analysis
     5-fold CV repeated SHAP extraction
     Jaccard similarity between folds
     Genes in top 20 across 4+ folds = candidate biomarkers
         ↓
  7. Probe → Gene Mapping
     GPL96 official Affymetrix annotation
     Probe IDs converted to HGNC gene symbols
         ↓
  8. Pathway Enrichment
     Enrichr API: KEGG, GO BP, Reactome, WikiPathways
     Adjusted p-value (FDR) < 0.05 threshold
         ↓
  9. STRING Protein Network
     High-confidence interactions (score ≥ 0.7)
     Hub gene identification via degree centrality
```

---

## 📈 Model Performance

| Model | CV Accuracy | Std |
|-------|------------|-----|
| Logistic Regression | 88.6% | ±6.5% |
| Random Forest | 83.5% | ±7.6% |
| SVM | 88.6% | ±6.5% |

*5-fold stratified cross-validation on 61 samples across 3 disease classes (Healthy / OA / RA)*

---

## 🧪 Candidate Biomarkers

8 stable candidate biomarkers identified through SHAP + cross-validation stability analysis:

| Probe | Gene | Stability | Folds | Biological Role |
|-------|------|-----------|-------|-----------------|
| 208894_at | **HLA-DRA** | Highly Stable | 5/5 | MHC Class II antigen presentation — primary RA susceptibility gene |
| 201186_at | **LRPAP1** | Highly Stable | 5/5 | LDL receptor-related protein — immune regulation |
| 201023_at | **TAF7** | Highly Stable | 5/5 | RNA Pol II transcription factor |
| 210982_s_at | **HLA-DRA** | Stable | 4/5 | Independent probe confirmation of HLA-DRA signal |
| 206480_at | **LTC4S** | Stable | 4/5 | Leukotriene C4 Synthase — inflammatory mediator in RA |
| 208306_x_at | **HLA-DRB1** | Stable | 4/5 | MHC Class II — top RA genetic risk locus |
| 207174_at | **GPC5** | Stable | 4/5 | Glypican 5 — cell signaling |
| 213637_at | **DDX52** | Stable | 4/5 | RNA helicase — immune response |

**HLA-DRA and HLA-DRB1 are the most well-established genetic risk factors for Rheumatoid Arthritis in the human genetics literature.** Their independent identification from raw expression data across two datasets validates the pipeline's biological accuracy.

---

## 🔬 Pathway Enrichment Results

| Database | Significant Pathways | Top Finding |
|----------|---------------------|-------------|
| KEGG | 27/27 | Allograft rejection, Type I diabetes (adj p=0.0006) |
| GO Biological Process | 124/164 | CD4+ T helper cell activation (adj p=0.0001) |
| Reactome | 36/67 | TCR signaling, PD-1 pathway (adj p=0.0005) |
| WikiPathways | 21/25 | Cytokines and inflammatory response (adj p=0.0003) |

**Biological interpretation:** All enriched pathways converge on MHC Class II antigen presentation and CD4+ T cell activation — the central mechanism of RA pathogenesis. The CD28 costimulation pathway identified by Reactome is the direct target of Abatacept, an FDA-approved RA biologic, providing independent biological validation of the computational findings.

---

## 🕸️ Protein Interaction Network

STRING network analysis revealed HLA-DRA and HLA-DRB1 as hub genes with 11 interactions each, connecting to MHC Class II family members (HLA-DOA, HLA-DPB1, HLA-F) — assembling the antigen presentation complex independently from biological priors.

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/marine9056/GenoScope.git
cd GenoScope
```

### 2. Install dependencies
```bash
pip install pandas numpy scipy scikit-learn matplotlib shap networkx requests
```

### 3. Download datasets
Download from NCBI GEO and place in `data/`:
- [GSE12021](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE12021) → `GSE12021-GPL96_series_matrix.txt`
- [GSE55235](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE55235) → `GSE55235_series_matrix.txt`

### 4. Run pipeline in order
```bash
cd Scripts
python preprocess_data.py
python label_and_merge.py
python feature_selection.py
python model_training.py
python shap_interpretation.py
python biomarker_stability.py
python probe_gene_mapping.py
python pathway_enrichment.py
python string_network.py
```

---

## 🛠️ Dependencies

```
Python        3.8+
pandas        1.5+
numpy         1.23+
scipy         1.9+
scikit-learn  1.1+
matplotlib    3.6+
shap          0.41+
networkx      3.0+
requests      2.28+
```

---

## ⚠️ Limitations and Future Work

- **Dataset size:** 61 samples is small for deep learning approaches. Results are validated through 5-fold CV and stability analysis.
- **External validation:** Both datasets were merged for training. Future work includes strict train/test separation across datasets (train on GSE12021, test on GSE55235) as held-out external validation.
- **Single tissue type:** Analysis limited to synovial tissue. Peripheral blood datasets would extend generalizability.
- **Probe-level analysis:** Gene-level summarization and multi-probe consensus would strengthen biomarker confidence.

---

## 📁 Key Output Files

| File | Description |
|------|-------------|
| `results/patient_risk_scores.csv` | RA risk score for all 61 patients |
| `results/biomarkers_annotated.csv` | 8 candidate biomarkers with gene symbols |
| `results/enrichment_significant_all.csv` | All significant pathways across databases |
| `figures/string_network.png` | Protein interaction network |
| `figures/shap_heatmap.png` | Patient × gene SHAP value heatmap |
| `figures/risk_score_distribution.png` | Per-patient risk score visualization |

---


## 👤 Author

**Haseeb Ur Rehman**
BS Bioinformatics — University of Agriculture Faisalabad (Expected 2027)

- 📧 haseeb2304@gmail.com
- 🔗 GitHub: [marine9056](https://github.com/marine9056)
- 💼 LinkedIn: [Haseeb Ur Rehman](https://www.linkedin.com/in/haseeb-rehman-051b84285)

---

## 📄 License

This project is open source under the [MIT License](LICENSE).
