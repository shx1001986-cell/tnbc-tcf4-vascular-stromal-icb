# Data Dictionary

All files in `data/` contain exclusively de-identified patient-level scores or cohort-level summary statistics derived from publicly available datasets (cBioPortal, NCBI GEO, Zenodo, ENCODE, ChIP-Atlas, PharmacoDB).

## 1. `Supplementary_Data_ISPY2_PatientLevel.csv` (`n = 841` HER2− I-SPY2 patients)

| Column Group | Columns | Description |
|---|---|---|
| **Identifiers & Cohort** | `ResearchID`, `cohort`, `arm`, `arm_clean` | De-identified 6-digit I-SPY2 ResearchID (`0/100` overlap between `GSE194040` and `GSE173839`); `arm_clean` harmonizes 1 hyphenated `Paclitaxel + AMG-386` TNBC record (`ResearchID 228192`) into `Paclitaxel + AMG 386` (`n = 53`). |
| **Clinical & Endpoints** | `subtype`, `hr`, `her2`, `is_TNBC`, `pCR`, `non_pCR`, `mp_bin` | Receptor status (`her2 == 0` for all `n = 841`), binary pathological outcome (`non_pCR = 1 - pCR`), and MammaPrint high-risk class (`0 = MP1`, `1 = MP2`). |
| **Treatment Indicators** | `is_Durva`, `is_IO`, `is_Chemo_Ctrl`, `is_PARPi_Ctrl` | `is_Durva = 1` identifies the GSE173839 cohort including controls. `is_IO = 1` for Pembrolizumab (`n = 69`) or Durvalumab + Olaparib (`n = 71`); `is_Chemo_Ctrl = 1` for Paclitaxel controls (`n = 208`); `is_PARPi_Ctrl = 1` for Veliparib + Carboplatin (`n = 71`). |
| **Within-Cohort Standardized Signatures (`ddof = 1`)** | `TCF4_z`, `TCF7L2_z`, `TCF4_Niche_z`, `Niche_noTCF4_z`, `Niche_noCSF1_z`, `EMT_Score_z`, `CAF_Score_z`, `Endothelial_Score_z`, `CD274_z`, `TIS18_z`, `M2_TAM_z`, `CD8_T_z`, `M2_minus_CD8_z`, `MKI67_z`, `Mitotic_PAM50_z`, `Mitotic_10_z`, `Mitotic_Score_z` | Pre-specified equal-weight mean Z-scores computed strictly within each cohort (`GSE194040` HER2− `n = 741`; `GSE173839` valid HER2− `n = 100`) using unbiased sample SD (`ddof = 1`). |
| **Raw Unscaled 6-Gene Expression** | `raw_TCF4`, `raw_ZEB1`, `raw_SNAI2`, `raw_CSF1`, `raw_COL1A1`, `raw_FAP` | Raw unscaled Agilent log2 gene expression values from `GSE194040` / `GSE173839` enabling leak-free fold-internal OOF-CV replication. |
| **5-Fold Stratified OOF-CV Indices (`seed = 42`)** | `cv5_fold_TNBC_IO`, `cv5_fold_HER2neg_IO`, `cv5_fold_GSE173839_Durva` | Exact validation fold assignments (`1..5`) for TNBC Pooled IO (`n = 50`), All HER2− Pooled IO (`n = 140`), and GSE173839 Durvalumab+Olaparib (`n = 71`). |

## 2. Other Summary Tables in `data/`

- `Supplementary_Table_S0_ISPY2_Baseline.csv`: Complete 7-cohort REMARK attrition flow (Part A) and arm-by-arm baseline distributions across all 10 HER2− I-SPY2 arms (Part B).
- `Supplementary_Tables_npjBC.xlsx`: Nine worksheets, S0 through S8. S8A–S8R are sections within the ninth sheet. S8A contains the Keller audit, S8N the cohort-relaxed and three-way models, and S8R the 21 low-EPV Firth convergence records for S5.
- `v4_unified_scrna_cancer_de.csv`: Shared canonical linear-CP10K (`eps = 0.01`) differential expression source driving Fig. 2c and Fig. 6a across Layers 0, 1, 2, and 2p.
- `v4_extended64_table2_fdr.csv`: Complete `m = 64` extended BH-FDR interaction registry (including proliferation-adjusted and post-hoc MP2-only models).
- `w5_unified_ddof1_master_table.csv` & `w5_unified_fdr_families.csv`: Unified `ddof = 1` master statistical results and primary/extended BH-FDR families.
- `w5_competitor_emt_caf_benchmark.csv` & `w5_endothelial_validation.csv`: Head-to-head stromal competitor benchmarks and bulk/Visium endothelial validation tables.
- `three_branch_correlations.csv`, `survival_tnbc_audit.csv`, `w2_ispy2_rppa_corr.csv`: Tri-cohort bulk correlations, METABRIC/TCGA OS (`OS > 0` months) Cox audits, and matched RPPA correlations.
- `tcf4_chip_experiment_audit.csv` & `tcf4_chip_peaks_summary.csv`: Motif-verified bHLH *TCF4* (6925) ChIP-seq dataset screening and ±5 kb / ±50 kb peak summaries.
- `w2_scrna_pseudobulk_attribution.csv`, `w3_gse246613_umi_attribution.csv`, `w4_gse246613_clr_compositional_roc.csv`, `w4_gse246613_clr_paired_and_dedup34.csv`: Single-cell UMI attribution and strictly mutually exclusive 6-part CD45+ Aitchison CLR outputs.
- `w3_visium_spot_coloc.csv`, `w4_visium_10k_perm.csv`, `w4_visium_random_gene_null.csv`: 4-slide TNBC 10x Visium Clifford correlations, 10,000× within-region 1-ring permutations, and 500-gene matched null distributions.


## Additional source files and sensitivity fields

- `ISPY2_Platform_And_SingleSampleRank.csv` links ResearchID and cohort to array platform and Niche_SS_Rank_SharedGenes for the within-sample rank analysis.
- `Supplementary_Data_D14_Descriptive_Stats.csv` lists category, item, observation count, metric, value, source file and notes for descriptive summaries.
- `Supplementary_Data_Unified_scRNA_DE.csv` reports differential expression by cohort and gene, with expression formula, cell counts and sensitivity layers.
- `Niche_noTCF4_z` is the five-gene score omitting TCF4. Use it with `TCF4_z` for the exploratory component analysis.
- S8A columns M–Q record MLE convergence, separation notes, Firth full and constrained convergence, and Wald fallback. Ignore the nonconverged TNBC Keller_MP_x_IO MLE. Use columns H–J.
- S8N-1 row 323 reports the common interaction in J–O. P–T give fit flags and specification. Blank arm-specific cells indicate that only the common interaction is tabulated. The indicator is_Durva includes controls in GSE173839.
