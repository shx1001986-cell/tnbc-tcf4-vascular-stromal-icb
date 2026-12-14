# bHLH *TCF4* Vascular–Stromal Program in Triple-Negative Breast Cancer (TNBC)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](requirements.txt)

Official reproducible code and de-identified source data repository accompanying the manuscript:

> **bHLH *TCF4* vascular–stromal program associates with neoadjuvant immunotherapy nonresponse in triple-negative breast cancer**  
> Hongxin Su¹, Yuan Pan², Yongbin Lu³, and Fei Su⁴\*  
> ¹Department of Radiation Oncology, The First Hospital of Lanzhou University, Lanzhou 730000, Gansu, China  
> ²The First Clinical Medical College, Lanzhou University, Lanzhou 730000, Gansu, China  
> ³School of Basic Medical Sciences, Lanzhou University, Lanzhou 730000, Gansu, China  
> ⁴Department of Medical Oncology, The First Hospital of Lanzhou University, Lanzhou 730000, Gansu, China  
> \*Correspondence: Fei Su (`sufei19881216@163.com`)

---

## 1. Quick Start: 5-Second Reviewer Replication (No External Downloads Required)

All primary I-SPY2 clinical interaction models, proliferation-adjusted models, PARPi + platinum negative controls, *CSF1*-ablated sensitivity analyses, exact Firth penalized logistic regression models (`EPV < 10`), bulk M2–CD8 Spearman correlations, and **strictly fold-internal 5-fold stratified OOF-CV** (`seed = 42`, `ddof = 1`) can be reproduced directly from the included patient-level file `data/Supplementary_Data_ISPY2_PatientLevel_v4.csv`:

```bash
pip install -r requirements.txt
python reproduce_key_results.py
```

Expected verified output (zero numerical drift against Table 1, Table 2, and Supplementary Tables S3–S5):

| Endpoint / Audit | Cohort (`n`) | Replicated Estimate | Key P Value |
|---|---|---|---|
| **Lead Primary (`TCF4-Niche × IO`)** | TNBC Pooled IO vs. Paclitaxel (`n = 152`) | `OR_int = 3.98 [1.55–10.23]` | `Wald P_int = 0.0042` |
| **Proliferation-Adjusted (`+MKI67` / `+Mitotic_Score`)** | TNBC (`n = 152`) | `OR_int = 3.98 / 3.98` | `P_int = 0.0041 / 0.0044` |
| **Low-EPV Firth Regression (`+All 5 Benchmarks`)** | TNBC (`n = 152`, `EPV = 5.7`) | `Firth OR_int = 4.16 [1.69–12.35]` | `PLRT P_int = 0.0012` |
| **PARPi + Platinum Negative Control** | TNBC Veliparib+Carbo vs. Paclitaxel (`n = 124`) | `OR_int = 1.17 [0.50–2.74]` | `Wald P_int = 0.7185` |
| **All HER2− Divergent Wnt Control (`TCF7L2 × IO`)** | All HER2− (`n = 348`) | `OR_int = 0.51 [0.31–0.85]` | `Wald P_int = 0.0095` |
| ***CSF1*-Ablated 5-Gene Sensitivity (`Niche_noCSF1`)** | TNBC (`n = 152`) | `OR_int = 4.67 [1.75–12.51]` | `Wald P_int = 0.0021` |
| **Strictly Fold-Internal 5-Fold OOF-CV (Standalone Niche)** | TNBC IO (`n = 50`) / HER2− IO (`n = 140`) | `OOF AUC = 0.7549 / 0.6960` | Uses `raw_*` + `cv5_fold_*` |
| **Bulk M2_TAM vs. CD8_T Coupling** | TNBC IO (`n = 50`) / Primary (`n = 152`) | `Spearman ρ = +0.451 / +0.452` | `P = 0.0010 / 5.2 × 10⁻⁹` |

---

## 2. Repository Structure

```text
.
├── README.md                         # Overview, replication guide, and data accessions
├── LICENSE                           # MIT License
├── CITATION.cff                      # Standardized citation metadata (GitHub & Zenodo)
├── requirements.txt                  # Verified Python package versions
├── reproduce_key_results.py          # 5-second standalone Table 2 / Firth / OOF-CV verifier
├── data/
│   ├── DATA_DICTIONARY.md            # Column-level documentation for all CSV/XLSX tables
│   ├── Supplementary_Data_ISPY2_PatientLevel_v4.csv  # De-identified n=841 HER2- I-SPY2 table (incl. raw 6-gene expr & 5-fold CV indices)
│   ├── Supplementary_Table_S0_ISPY2_Baseline.csv     # 7-cohort attrition flow & 10-arm I-SPY2 baseline
│   ├── Supplementary_Data_D14_Descriptive_Stats.csv  # Descriptive summary statistics
│   ├── Supplementary_Tables_npjBC.xlsx               # Complete 8-sheet Supplementary Tables workbook (S0–S7)
│   ├── v4_unified_scrna_cancer_de.csv                # Unified linear-CP10K cancer-epithelial DE (Fig. 2c & Fig. 6a)
│   ├── v4_extended64_table2_fdr.csv                  # Complete m=64 extended BH-FDR interaction registry
│   ├── w5_unified_ddof1_master_table.csv             # Unified ddof=1 I-SPY2 master statistical table
│   └── ...                                           # Summary CSVs for ChIP-seq, scRNA-seq, Visium, RPPA, survival
├── results/
│   ├── v4_audit_metrics.json         # Final locked statistical audit metrics snapshot
│   └── revision_summary.json         # Fold-internal OOF-CV, Firth, calibration, DCA & 6-gene locking metrics
└── scripts/
    ├── 01_bioinfo/                   # End-to-end multi-omics analysis scripts (01 through 26)
    └── v4_closure/                   # Final closure audit & publication figure scripts
```

---

## 3. Public Source Datasets (Full-Pipeline Replication)

Raw bulk matrices, single-cell objects, spatial Visium slides, and ChIP-seq BED files are not redistributed here due to repository size limits and original host terms; all are publicly accessible under the following accessions:

| Cohort / Modality | Public Repository | Accession / Identifier | Sample Scope |
|---|---|---|---|
| **METABRIC** (Bulk Microarray) | cBioPortal | `brca_metabric` | `n = 1,980` profiled (`320` TNBC; `319` OS > 0 mo) |
| **TCGA-BRCA PanCanAtlas** (RNA-seq) | cBioPortal | `brca_tcga_pan_can_atlas_2018` | `n = 1,082` profiled (`171` Basal; `169` OS > 0 mo) |
| **I-SPY2 Multi-Arm** (Agilent Microarray) | NCBI GEO | `GSE194040` (NCT01042379) | `988` arrays → `986` single-platform (`741` HER2−; `362` TNBC) |
| **I-SPY2 Matched RPPA** | NCBI GEO | `GSE196093` | `139` protein endpoints (`n = 182–252` TNBC) |
| **I-SPY2 Durvalumab + Olaparib** | NCBI GEO | `GSE173839` (NCT01042379) | `105` → `100` valid HER2− (`71` Durva+Olap, `29` Ctrl; `0/100` overlap) |
| **Wu et al. Primary TNBC scRNA-seq** | NCBI GEO | `GSE176078` | `42,512` cells across `10` primary TNBC tumors |
| **Wu et al. Primary TNBC 10x Visium** | Zenodo | `10.5281/zenodo.4739739` | `4` TNBC slides (`12,052` raw / `11,877` clean spots) |
| **Shiao et al. Pembro + RT scRNA-seq** | NCBI GEO | `GSE246613` (NCT03366844) | `514,495` cells (`35` primary TNBC tumors / `34` unique patients) |
| **Motif-Verified bHLH *TCF4* ChIP-seq** | ENCODE / ChIP-Atlas | `ENCSR922RFY`, `SRX1491250`, `SRX220960`, `SRX1491252` | `4` E-box-verified non-mammary datasets |
| **Cell-Line Proteomics & Drug/RT** | CCLE / ProCan / Yard / PharmacoDB | Nusinow 2020, Gonçalves 2022, Yard 2016, CTRPv2 | Breast/pan-cancer negative controls |

---

## 4. Computational Reproducibility Notes

- **Nomenclature Guardrail**: Programmatically separates bHLH ***TCF4*** (E2-2; Entrez GeneID `6925`, HGNC `11634`, UniProt `P15884`) from canonical Wnt effector ***TCF7L2*** (GeneID `6934`, HGNC `11641`, UniProt `Q9NQB0`), excluding cross-hybridizing Affymetrix probe `211702_s_at`.
- **Standardization & Seed**: All within-cohort Z-score standardizations and composite score re-standardizations use unbiased sample standard deviation (`ddof = 1`). All stochastic procedures (bootstrap CIs, 5-fold stratified OOF-CV splits, nested Ridge tuning, spatial permutations) are locked to `seed = 42`.
- **Firth Penalized Regression**: Implemented via an analytical Jeffreys-prior penalized-likelihood Newton–Raphson solver in Python (`NumPy`/`SciPy`, `scipy.optimize.brentq` for exact 95% profile-likelihood CIs and PLRT, verified against finite-difference gradients to `< 10⁻⁵`, matching R `logistf(pl=TRUE)`).
- **License**: Released under the [MIT License](LICENSE).
