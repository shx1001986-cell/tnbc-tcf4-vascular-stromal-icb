# bHLH *TCF4* Vascular–Stromal Program in Triple-Negative Breast Cancer (TNBC)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](requirements.txt)

[GitHub](https://github.com/shx1001986-cell/tnbc-tcf4-vascular-stromal-icb) | [![Zenodo v1.1.4](https://zenodo.org/badge/DOI/10.5281/zenodo.25569334.svg)](https://doi.org/10.5281/zenodo.25569334)

Release v1.1.4: update author metadata to 5-author roster and add dual affiliation for Hongxin Su. (Prior release extended replication to 18 checks, including the Table S8A separation audit and Table S8N cohort-relaxed analysis.)

The previous release added the Table S8A Keller_MP_x_IO separation and convergence audit with Firth inference and the Table S8N cohort-relaxed sensitivity model.

Official reproducible code and de-identified source data repository (**Release `v1.1.4`**) accompanying the manuscript:

> **bHLH *TCF4* vascular–stromal program associates with neoadjuvant immunotherapy nonresponse in triple-negative breast cancer**  
> Hongxin Su¹<sup>,</sup>²<sup>,†</sup>, Juanjuan Guo²<sup>,†</sup>, Xiaobin Zhang³<sup>,†</sup>, Qinqin Ma², and Jingru Yang⁴<sup>,\*</sup>  
> ¹Department of Radiation Oncology, The First Hospital of Lanzhou University, Lanzhou 730000, Gansu, China  
> ²The First Clinical Medical College, Lanzhou University, Lanzhou 730000, Gansu, China  
> ³Department of Breast Surgery, The First Hospital of Lanzhou University, Lanzhou 730000, Gansu, China  
> ⁴Department of Oncology, The First Hospital of Lanzhou University, Lanzhou 730000, Gansu, China  
> †These authors contributed equally: Hongxin Su, Juanjuan Guo, Xiaobin Zhang.  
> \*Correspondence: Jingru Yang (`ldyy_yangjr@lzu.edu.cn`)  
> **Funding:** National Natural Science Foundation of China (Grant No. 82460558); Wu Jieping Medical Foundation Clinical Research Special Fund (Grant No. 320.6750, 2022-21-61); Joint Research Foundation of Gansu Province (Grant No. 25JRRA1250); Intramural Research Fund of The First Hospital of Lanzhou University (Grant No. ldyyyn2025-226).

## 1. Quick Start: One-Click Standalone Replication (Zero External Downloads)

All 18 checks—covering primary I-SPY2 clinical interaction models, proliferation-adjusted models, low-EPV Firth penalized logistic regression, Keller symmetric dual-interaction (`Mitotic_Score × IO`), single-platform (`GPL20078`-only) sensitivity, within-sample single-sample rank scoring, PARPi + platinum negative controls, *CSF1*-ablated sensitivity, strictly fold-internal 5-fold stratified OOF-CV (`seed = 42`, `ddof = 1`), `Table_S0` MammaPrint Part A/Part B reconciliation, and `Table_S5` extended `m = 64` BH-FDR verification—can be reproduced directly from the included de-identified tables in `data/`:

```bash
pip install -r requirements.txt
python reproduce_key_results.py
```

Verified Python environment: `Python 3.12.13` (`NumPy 2.5.5`, `pandas 2.3.3`, `SciPy 1.18.1`, `statsmodels 0.15.0`, `scikit-learn 1.9.1`, `lifelines 0.30.3`, `anndata 0.13.5`, `openpyxl 3.1.5`).

Expected verified output (zero numerical drift against Table 1, Table 2, and Supplementary Tables S0–S8):

| Endpoint / Verification | Cohort (`n`) | Replicated Estimate | Key Statistic |
|---|---|---|---|
| **Lead Primary (`TCF4-Niche × IO`)** | TNBC Pooled IO vs. Paclitaxel (`n = 152`) | `OR_int = 3.98 [1.55–10.23]` | `Wald P_int = 0.0042` |
| **Proliferation-Adjusted (`+MKI67` / `+Mitotic_Score`)** | TNBC (`n = 152`) | `OR_int = 3.98 / 3.98` | `P_int = 0.0041 / 0.0044` |
| **Low-EPV Firth Regression (`+All 5 Benchmarks`)** | TNBC (`n = 152`, `EPV = 5.7`) | `Firth OR_int = 4.16 [1.69–12.35]` | `PLRT P_int = 0.0012` |
| **Keller Symmetric Interaction (`Mitotic_Score × IO`)** | TNBC (`n = 152`, `EPV = 8.5`) | `Firth OR_int = 4.36 [1.67–13.37]` | `PLRT P_int = 0.0020` |
| **Single-Platform Sensitivity (`GPL20078`-Only)** | TNBC (`n = 123`: `50` IO / `73` Ctrl) | `Firth OR_int = 3.59 [1.48–10.15]` | `PLRT P_int = 0.0036` |
| **Single-Sample Within-Sample Rank Score** | TNBC IO (`n = 50`) / Primary (`n = 152`) | `AUC = 0.761` | `Firth PLRT P_int = 0.0006` |
| **PARPi + Platinum Negative Control** | TNBC Veliparib+Carbo vs. Paclitaxel (`n = 124`) | `OR_int = 1.17 [0.50–2.74]` | `Wald P_int = 0.7185` |
| **All HER2− Divergent Wnt Control (`TCF7L2 × IO`)** | All HER2− (`n = 348`) | `OR_int = 0.51 [0.31–0.85]` | `Wald P_int = 0.0095` |
| ***CSF1*-Ablated 5-Gene Sensitivity (`Niche_noCSF1`)** | TNBC (`n = 152`) | `OR_int = 4.67 [1.75–12.51]` | `Wald P_int = 0.0021` |
| **Strictly Fold-Internal 5-Fold OOF-CV (Standalone Niche)** | TNBC IO (`n = 50`) / HER2− IO (`n = 140`) | `OOF AUC = 0.7549 / 0.6960` | Uses `raw_*` + `cv5_fold_*` |
| **Bulk M2_TAM vs. CD8_T Coupling** | TNBC IO (`n = 50`) / Primary (`n = 152`) | `Spearman ρ = +0.451 / +0.452` | `P = 0.0010 / 5.2 × 10⁻⁹` |
| **Table S0 MammaPrint & Table S5 BH-FDR Audits** | `n = 841` I-SPY2 / `m = 64` interactions | `Part A − Part B diff = 0` | `max |Δq| ≤ 10⁻⁶` |

## 2. Repository Structure

```text
.
├── README.md                                         # Overview, replication guide, and public accessions
├── LICENSE                                           # MIT License
├── CITATION.cff                                      # Standardized citation metadata (v1.1.4)
├── .gitattributes                                    # Preserve deposited byte sequences
├── SHA256SUMS.txt                                    # SHA-256 checksums for all data and script files
├── requirements.txt                                  # Verified Python 3.12.13 dependencies
├── reproduce_key_results.py                          # Standalone 18-check verification script
├── data/
│   ├── DATA_DICTIONARY.md                            # Column-level documentation for included tables
│   ├── Supplementary_Data_ISPY2_PatientLevel.csv     # De-identified n=841 HER2- I-SPY2 patient-level table
│   ├── ISPY2_Platform_And_SingleSampleRank.csv       # De-identified GPL platform & within-sample rank scores
│   ├── Supplementary_Data_Unified_scRNA_DE.csv       # Unified linear-CP10K cancer-epithelial DE table
│   ├── Supplementary_Table_S0_ISPY2_Baseline.csv     # 7-cohort attrition flow & 10-arm I-SPY2 baseline
│   ├── Supplementary_Data_D14_Descriptive_Stats.csv  # Descriptive summary statistics
│   ├── Supplementary_Tables_npjBC.xlsx               # Complete 9-sheet Supplementary Tables workbook (S0–S8R)
│   └── ...                                           # Derived summary CSVs for ChIP-seq, scRNA-seq, Visium, RPPA
├── results/                                          # Locked summary metric snapshots
└── scripts/                                          # End-to-end multi-omics analysis and sensitivity audit scripts
```

## 3. Public Source Datasets (Full-Pipeline Replication)

Raw bulk matrices, single-cell objects, spatial Visium slides, and ChIP-seq BED files are not redistributed here due to repository size limits and original host terms; all are publicly accessible under the following accessions:

| Cohort / Modality | Public Repository | Accession / Identifier | Sample Scope |
|---|---|---|---|
| **METABRIC** (Bulk Microarray) | cBioPortal | `brca_metabric` | `n = 1,980` profiled (`320` TNBC; `319` OS > 0 mo) |
| **TCGA-BRCA PanCanAtlas** (RNA-seq) | cBioPortal | `brca_tcga_pan_can_atlas_2018` | `n = 1,082` profiled (`171` Basal; `169` OS > 0 mo) |
| **I-SPY2 Multi-Arm** (Agilent Microarray) | NCBI GEO | `GSE194040` (NCT01042379) | `988` arrays → `986` single-platform (`741` HER2−; `362` TNBC) |
| **I-SPY2 Matched RPPA** | NCBI GEO | `GSE196093` | `139` protein endpoints (`n = 66–252` TNBC; `n = 152–252` for ≥95% completeness) |
| **I-SPY2 Durvalumab + Olaparib** | NCBI GEO | `GSE173839` (NCT01042379) | `105` → `100` valid HER2− (`71` Durva+Olap, `29` Ctrl; `0/100` overlap) |
| **Wu et al. Primary TNBC scRNA-seq** | NCBI GEO | `GSE176078` | `42,512` cells across `10` primary TNBC tumors |
| **Wu et al. Primary TNBC 10x Visium** | Zenodo | `10.5281/zenodo.4739739` | `4` TNBC slides (`12,052` raw / `11,877` clean spots) |
| **Shiao et al. Pembro + RT scRNA-seq** | NCBI GEO | `GSE246613` (NCT03366844) | `514,495` cells (`35` primary TNBC tumors / `34` unique patients) |
| **Motif-Verified bHLH *TCF4* ChIP-seq** | ENCODE / ChIP-Atlas | `ENCSR922RFY`, `SRX1491250`, `SRX220960`, `SRX1491252` | `4` E-box-verified non-mammary datasets |
| **Cell-Line Proteomics & Drug/RT** | CCLE / ProCan / Yard / PharmacoDB | Nusinow 2020, Gonçalves 2022, Yard 2016, CTRPv2 | Breast/pan-cancer negative controls |

## 4. Computational Reproducibility Notes

- **Nomenclature Guardrail**: Programmatically separates bHLH ***TCF4*** (E2-2; Entrez GeneID `6925`, HGNC `11634`, UniProt `P15884`) from canonical Wnt effector ***TCF7L2*** (GeneID `6934`, HGNC `11641`, UniProt `Q9NQB0`).
- **Standardization & Random Seeds**: All within-cohort Z-score standardizations and composite score re-standardizations in the locked manuscript pipeline use sample standard deviation with Bessel's correction (`ddof = 1`). Random seeds are fixed as follows: Visium 10,000× spatial spot-label permutation uses `seed = 2026`, whereas the 500-gene detection-matched spatial background null and all other stochastic procedures (bootstrap CIs, 5-fold stratified OOF-CV splits, nested Ridge tuning) use `seed = 42`.
- **Script Provenance & Legacy Archive**: Exploratory scripts under `scripts/01_bioinfo/` (early development drafts that occasionally used default `ddof = 0` or unharmonized parameters) are retained strictly as an archival record. All manuscript tables, figures, and supplementary workbooks are generated exclusively by the unified `ddof = 1` production pipeline (`20_unify_ddof1_and_fdr.py`, `run_v43_statistical_audits.py` through `run_v46_forensic_check.py`, and `update_excel_v46.py`).
- **Firth Penalized Regression**: Implemented via an analytical Jeffreys-prior penalized-likelihood Newton–Raphson solver in Python (`NumPy`/`SciPy`, `scipy.optimize.brentq` for penalized profile-likelihood 95% CIs and PLRT, verified against finite-difference gradients to `< 10⁻⁵`, matching R `logistf(pl=TRUE)`). Complete convergence, zero-Wald-fallback verification (`21/21` converged, `0` fallbacks), and uniform 64-test Firth BH-FDR audit for all `EPV < 10` models in Table S5 are reported in `Table_S8R`.
- **License**: Released under the [MIT License](LICENSE).


## Additional checks in v1.1.4

17. **Table S8A.** Refit all 12 Keller models. In the TNBC MP × IO model all four MP1 patients receiving IO had non-pCR. The conventional fit is expected to warn and fail convergence. Use the Firth estimate (OR 3.7574, profile 95% CI 1.5303–11.0658, PLRT P = 0.002835). The script checks full and constrained score residuals, both profile limits and fallback flags.
18. **Table S8N-1.** Allow cohort-specific baseline score slopes and treatment main effects while estimating one score × IO interaction in 152 patients. MLE OR 3.0879 (95% CI 1.1683–8.1620, P = 0.022994). Firth OR 2.7147 (95% CI 1.1558–7.3486, PLRT P = 0.020918). The pooled contrast remains observational.

The accompanying post hoc analysis compares six- and five-gene ranks and fits both component-by-treatment interactions in a cohort-adjusted logistic model. Its Wald P value is nominal. This analysis is outside the original BH families.

## Integrity

Run Python without optimization so assertions are active. From the extracted directory run `sha256sum -c SHA256SUMS.txt` or use an equivalent binary SHA-256 check. Each snapshot has its own manifest. The archive preserves source LF and CRLF endings. The repository disables automatic newline conversion to preserve these bytes. A DOI metadata commit on main follows the tagged snapshot after Zenodo assigns a version DOI.
