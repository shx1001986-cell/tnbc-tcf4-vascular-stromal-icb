#!/usr/bin/env python3
"""
Module W5-2: Critical Pre-Submission Closure Analyses (npj Breast Cancer)
  Part 1. Competitor Benchmark in I-SPY2 Pooled TNBC (n=152) & All HER2- (n=348) [ddof=1, seed=42]:
          - EMT_Score (38-gene Hallmark EMT core from Module W2-2)
          - Pure CAF_Score (FAP, COL1A1, PDGFRB, ACTA2)
          - 5-gene TCF4-ablated Niche_noTCF4 (ZEB1, SNAI2, CSF1, COL1A1, FAP)
          Computes standalone interaction OR_int/P_int & IO AUC, joint multivariable
          interaction models (Spec A: Competitor + Competitor*IO; Spec B: Competitor main effect)
          with Wald P_int and nested LRT P (2-df & 1-df), and exact Sun-Xu DeLong tests
          comparing 6-gene TCF4-Niche vs 5-gene Niche_noTCF4 / EMT_Score / CAF_Score / TCF4.
          Output: data/processed/w5_competitor_emt_caf_benchmark.csv

  Part 2. Quantitative Vascular/Endothelial Validation (PECAM1, VWF, CDH5, KDR):
          - Tri-cohort bulk TNBC/Basal (METABRIC, TCGA, I-SPY2) Spearman r, P, BH-FDR
            for TCF4 (6925), TCF7L2 (6934), USP10 vs Endothelial_Score.
          - All 4 TNBC 10x Visium slides (CID44971, CID4465, 1142243F, 1160920F):
            Clifford-Richardson spatially adjusted Spearman r & P + 10,000x global and
            within-pathology-region 1-ring hexagonal permutation enrichment (Cohen's d & P)
            for TCF4+ and TCF7L2+ control spots.
          Output: data/processed/w5_endothelial_validation.csv

  Part 3. GSE246613 On-Treatment (PD1) pDC Intrinsic Type-I IFN / ISG Program:
          - Tests ISG15, IFI44L, IFIT1, IFIT3, MX1, IFNA1, IFNB1, composite ISG_Score, and TCF4
            in PD1 pDCs (LILRA4+ | CLEC4C+) comparing NR vs R at cell-level AND patient-level
            (all PD1 patients with >=1 pDC, plus sensitivity >=5 and >=10 pDCs).
          Output: data/processed/w5_pdc_isg_phenotype.csv
"""

from __future__ import annotations

import gzip
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import anndata as ad
import numpy as np
import pandas as pd
import requests
import statsmodels.api as sm
from scipy import stats
from scipy.io import mmread
from scipy.spatial import cKDTree
from scipy.stats import mannwhitneyu, spearmanr, t as student_t
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
RAW_EXT = RAW_DIR / "zenodo_4739739" / "extracted_tnbc"

CBIO_API = "https://www.cbioportal.org/api"

NICHE_GENES = ["TCF4", "ZEB1", "SNAI2", "CSF1", "COL1A1", "FAP"]
NICHE_NO_TCF4_GENES = ["ZEB1", "SNAI2", "CSF1", "COL1A1", "FAP"]
CAF_PURE_GENES = ["FAP", "COL1A1", "PDGFRB", "ACTA2"]
EMT_38_GENES = [
    "VIM", "ZEB1", "ZEB2", "SNAI1", "SNAI2", "TWIST1", "CDH2", "FN1",
    "COL1A1", "COL1A2", "COL3A1", "COL5A1", "COL5A2", "COL6A1", "COL6A2",
    "LOX", "LOXL1", "LOXL2", "MMP2", "MMP14", "FAP", "POSTN", "SPARC",
    "THY1", "ACTA2", "TAGLN", "SERPINE1", "TGFBI", "TNC", "VCAN",
    "LUM", "DCN", "PDGFRB", "ITGB1", "ITGA5", "CTHRC1", "TIMP1", "FBN1",
]
ENDO_GENES = ["PECAM1", "VWF", "CDH5", "KDR"]
M2_GENES = ["CSF1R", "CD163", "MRC1", "CD68"]
CD8_GENES = ["CD8A", "GZMB", "PRF1", "IFNG"]
TIS18_GENES = [
    "CCL5", "CD27", "CD274", "CD276", "CD8A", "CMKLR1", "CXCL9", "CXCR6",
    "HLA-DQA1", "HLA-DRB1", "HLA-E", "IDO1", "LAG3", "NKG7", "PDCD1LG2",
    "PSMB10", "STAT1", "TIGIT",
]
TNBC_SLIDES = ["CID44971", "CID4465", "1142243F", "1160920F"]


# ==============================================================================
# Shared Utilities (Unified ddof=1, seed=42, Sun-Xu Exact DeLong)
# ==============================================================================
def z_ddof1(s: pd.Series) -> pd.Series:
    x = s.astype(float)
    sd = x.std(ddof=1)
    return (x - x.mean()) / (sd if sd > 1e-12 else 1.0)


def bootstrap_auc_ci(y: np.ndarray, score: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Tuple[float, float, float]:
    auc = float(roc_auc_score(y, score))
    rng = np.random.default_rng(seed)
    n = len(y)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        boots.append(float(roc_auc_score(y[idx], score[idx])))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return auc, float(lo), float(hi)


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1)
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T + 1
    return T2


def _fast_delong(preds_sorted: np.ndarray, label_1_count: int) -> Tuple[np.ndarray, np.ndarray]:
    m = label_1_count
    n = preds_sorted.shape[1] - m
    pos = preds_sorted[:, :m]
    neg = preds_sorted[:, m:]
    k = preds_sorted.shape[0]
    tx = np.empty([k, m], dtype=float)
    ty = np.empty([k, n], dtype=float)
    tz = np.empty([k, m + n], dtype=float)
    for r in range(k):
        tx[r, :] = _compute_midrank(pos[r, :])
        ty[r, :] = _compute_midrank(neg[r, :])
        tz[r, :] = _compute_midrank(preds_sorted[r, :])
    aucs = tz[:, :m].sum(axis=1) / m / n - float(m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def delong_roc_test(y_true: np.ndarray, pred1: np.ndarray, pred2: np.ndarray) -> Tuple[float, float, float, float]:
    y = np.asarray(y_true, dtype=int)
    order = np.argsort(-y)
    m = int(y.sum())
    preds = np.vstack([np.asarray(pred1, dtype=float)[order], np.asarray(pred2, dtype=float)[order]])
    aucs, cov = _fast_delong(preds, m)
    diff = float(aucs[0] - aucs[1])
    var = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var <= 1e-15:
        return float(aucs[0]), float(aucs[1]), diff, 1.0
    z = diff / np.sqrt(var)
    p = float(2.0 * stats.norm.sf(abs(z)))
    return float(aucs[0]), float(aucs[1]), diff, p


# ==============================================================================
# PART 1: Competitor Benchmarks (EMT_Score, Pure CAF_Score, 5-gene Niche_noTCF4)
# ==============================================================================
def build_ispy2_with_competitors() -> pd.DataFrame:
    """Build unified ddof=1 HER2- I-SPY2 cohort (n=841) with all primary & competitor signatures."""
    all_genes = sorted(set(
        NICHE_GENES + NICHE_NO_TCF4_GENES + CAF_PURE_GENES + EMT_38_GENES
        + ENDO_GENES + M2_GENES + CD8_GENES + TIS18_GENES + ["TCF7L2", "CD274"]
    ))

    def _score_matrix(expr_df: pd.DataFrame, ids: List[str]) -> pd.DataFrame:
        mat = expr_df.loc[all_genes, ids].T.astype(float)
        zmat = mat.apply(z_ddof1, axis=0)
        out = pd.DataFrame(index=mat.index)
        out["TCF4_z"] = zmat["TCF4"]
        out["TCF7L2_z"] = zmat["TCF7L2"]
        out["CD274_z"] = zmat["CD274"]
        out["TCF4_Niche_z"] = z_ddof1(zmat[NICHE_GENES].mean(axis=1))
        out["Niche_noTCF4_z"] = z_ddof1(zmat[NICHE_NO_TCF4_GENES].mean(axis=1))
        out["CAF_Score_z"] = z_ddof1(zmat[CAF_PURE_GENES].mean(axis=1))
        out["EMT_Score_z"] = z_ddof1(zmat[EMT_38_GENES].mean(axis=1))
        out["Endothelial_Score_z"] = z_ddof1(zmat[ENDO_GENES].mean(axis=1))
        out["M2_TAM_z"] = z_ddof1(zmat[M2_GENES].mean(axis=1))
        out["CD8_T_z"] = z_ddof1(zmat[CD8_GENES].mean(axis=1))
        out["TIS18_z"] = z_ddof1(zmat[TIS18_GENES].mean(axis=1))
        return out

    exp194 = pd.read_csv(
        RAW_DIR / "gse194040" / "GSE194040_ISPY2ResID_AgilentGeneExp_990_FrshFrzn_meanCol_geneLevel_n988.txt.gz",
        sep="\t", index_col=0,
    )
    meta194 = pd.read_csv(PROC_DIR / "ispy2_gse194040.csv")
    meta194["ResearchID"] = meta194["expr_sample_id"].astype(str)
    meta194 = meta194[(meta194["her2"] == 0) & meta194["ResearchID"].isin(exp194.columns)].copy()
    meta194["non_pCR"] = (1 - meta194["pCR_bin"]).astype(int)
    meta194["mp_bin"] = pd.to_numeric(meta194["mp"], errors="coerce")
    s194 = _score_matrix(exp194, meta194["ResearchID"].tolist())
    df194 = meta194[["ResearchID", "Arm_std", "hr", "her2", "is_TNBC", "pCR_bin", "non_pCR", "mp_bin"]].set_index("ResearchID").join(s194).reset_index()
    df194["cohort"] = "GSE194040"
    df194["is_Durva"] = 0.0
    df194["is_IO"] = (df194["Arm_std"] == "Paclitaxel + Pembrolizumab").astype(int)
    df194["is_Chemo_Ctrl"] = (df194["Arm_std"] == "Paclitaxel").astype(int)
    df194["is_PARPi_Ctrl"] = (df194["Arm_std"] == "Paclitaxel + ABT 888 + Carboplatin").astype(int)

    exp173 = pd.read_csv(RAW_DIR / "gse173839" / "expr_geneLevel_n105.txt.gz", sep="\t", index_col=0)
    bio173 = pd.read_csv(RAW_DIR / "gse173839" / "biomarkers.csv.gz")
    bio173["ResearchID"] = bio173["ResearchID"].astype(str)
    bio173["hr"] = bio173["HR.status..0.HR....1..HR.."].astype(int)
    bio173["her2"] = bio173["HER2.status..0..HER2...1..HER2.."].astype(int)
    bio173["is_TNBC"] = (bio173["hr"] == 0) & (bio173["her2"] == 0)
    bio173["mp_bin"] = pd.to_numeric(bio173["MP.1.2..class..0..MP1..1..MP2."], errors="coerce")
    bio173["pCR_bin"] = pd.to_numeric(bio173["pCR.status"], errors="coerce")
    bio173 = bio173[bio173["pCR_bin"].isin([0, 1]) & bio173["ResearchID"].isin(exp173.columns)].copy()
    bio173["pCR_bin"] = bio173["pCR_bin"].astype(int)
    bio173["non_pCR"] = (1 - bio173["pCR_bin"]).astype(int)
    bio173["Arm_std"] = np.where(bio173["Arm"].str.contains("durva", case=False), "Durvalumab + Olaparib + Paclitaxel", "Control_Chemo_173")
    s173 = _score_matrix(exp173, bio173["ResearchID"].tolist())
    df173 = bio173[["ResearchID", "Arm_std", "hr", "her2", "is_TNBC", "pCR_bin", "non_pCR", "mp_bin"]].set_index("ResearchID").join(s173).reset_index()
    df173["cohort"] = "GSE173839"
    df173["is_Durva"] = 1.0
    df173["is_IO"] = (df173["Arm_std"] == "Durvalumab + Olaparib + Paclitaxel").astype(int)
    df173["is_Chemo_Ctrl"] = (df173["Arm_std"] == "Control_Chemo_173").astype(int)
    df173["is_PARPi_Ctrl"] = 0

    assert len(set(df194["ResearchID"]) & set(df173["ResearchID"])) == 0
    return pd.concat([df194, df173], ignore_index=True)


def run_part1_competitors() -> pd.DataFrame:
    print("\n" + "=" * 72)
    print("PART 1: Competitor Benchmarks (EMT_Score, CAF_Score, 5-gene Niche_noTCF4)")
    print("=" * 72)
    df_all = build_ispy2_with_competitors()
    rows = []

    for subset_lbl, sub_mask, base_covs in [
        ("TNBC_Pooled", df_all["is_TNBC"] & ((df_all["is_IO"] == 1) | (df_all["is_Chemo_Ctrl"] == 1)), ["is_Durva"]),
        ("All_HER2neg_Pooled", (df_all["is_IO"] == 1) | (df_all["is_Chemo_Ctrl"] == 1), ["is_Durva", "hr"]),
    ]:
        d = df_all[sub_mask].copy()
        d_io = d[d["is_IO"] == 1].copy()
        y_all = d["non_pCR"].astype(int).values
        y_io = d_io["non_pCR"].astype(int).values

        # 1A. Standalone interaction models + IO AUC + collinearity with TCF4_Niche & TCF4
        print(f"\n--- [{subset_lbl}] Standalone Interaction & IO ROC (n={len(d)}, IO={len(d_io)}) ---")
        for feat in ["TCF4_Niche_z", "TCF4_z", "Niche_noTCF4_z", "EMT_Score_z", "CAF_Score_z", "Endothelial_Score_z"]:
            X = pd.DataFrame({"x": d[feat].values, "trt": d["is_IO"].values})
            X["x_trt"] = X["x"] * X["trt"]
            for c in base_covs:
                X[c] = d[c].astype(float).values
            res = sm.Logit(y_all, sm.add_constant(X, has_constant="add")).fit(disp=False, maxiter=200)
            b_c, se_c, p_c = float(res.params["x"]), float(res.bse["x"]), float(res.pvalues["x"])
            b_i, se_i, p_i = float(res.params["x_trt"]), float(res.bse["x_trt"]), float(res.pvalues["x_trt"])
            cov = res.cov_params()
            b_io = b_c + b_i
            se_io = float(np.sqrt(cov.loc["x", "x"] + cov.loc["x_trt", "x_trt"] + 2 * cov.loc["x", "x_trt"]))
            p_io = float(2 * stats.norm.sf(abs(b_io / se_io)))
            auc_io, lo_io, hi_io = bootstrap_auc_ci(y_io, d_io[feat].values, n_boot=2000, seed=42)
            r_niche = float(spearmanr(d[feat], d["TCF4_Niche_z"])[0])
            r_tcf4 = float(spearmanr(d[feat], d["TCF4_z"])[0])

            rows.append({
                "analysis_type": "Standalone_Interaction",
                "subset": subset_lbl,
                "target": feat,
                "competitor": "None",
                "n_total": len(d),
                "n_IO": len(d_io),
                "n_events": int(y_all.sum()),
                "spearman_r_with_target": round(r_niche, 4),
                "spearman_r_with_TCF4": round(r_tcf4, 4),
                "IO_AUC": round(auc_io, 4),
                "IO_AUC_CI95": f"[{lo_io:.3f}-{hi_io:.3f}]",
                "OR_Ctrl": round(float(np.exp(b_c)), 4),
                "P_Ctrl": round(p_c, 6),
                "OR_IO": round(float(np.exp(b_io)), 4),
                "OR_IO_CI95": f"[{np.exp(b_io - 1.96*se_io):.2f}-{np.exp(b_io + 1.96*se_io):.2f}]",
                "OR_int": round(float(np.exp(b_i)), 4),
                "OR_int_CI95": f"[{np.exp(b_i - 1.96*se_i):.2f}-{np.exp(b_i + 1.96*se_i):.2f}]",
                "Wald_P_int": round(p_i, 6),
                "comp_OR_int": np.nan,
                "comp_Wald_P_int": np.nan,
                "nested_LRT_2df_P": np.nan,
                "nested_LRT_1df_int_P": np.nan,
                "DeLong_delta_AUC": np.nan,
                "DeLong_P": np.nan,
            })
            print(
                f"  {feat:20s}: r(Niche)={r_niche:.3f} r(TCF4)={r_tcf4:.3f} | "
                f"IO_AUC={auc_io:.3f} [{lo_io:.3f}-{hi_io:.3f}] | "
                f"OR_int={np.exp(b_i):.2f} [{np.exp(b_i-1.96*se_i):.2f}-{np.exp(b_i+1.96*se_i):.2f}] (P={p_i:.4f})"
            )

        # 1B. Joint Multivariable Interaction Models (Target vs Competitor)
        print(f"\n--- [{subset_lbl}] Joint Head-to-Head Interaction Models ---")
        for target in ["TCF4_Niche_z", "TCF4_z"]:
            for comp in ["EMT_Score_z", "CAF_Score_z", "Niche_noTCF4_z"]:
                if target == "TCF4_Niche_z" and comp == "Niche_noTCF4_z":
                    # Note: TCF4_Niche_z is a deterministic linear combination of Niche_noTCF4_z + TCF4_z!
                    # Putting TCF4_z + Niche_noTCF4_z tests exact added value of TCF4 on top of the other 5 genes.
                    continue
                r_tc = float(spearmanr(d[target], d[comp])[0])

                # Spec A (Strict Full Joint Interaction): Competitor + Competitor*IO + Target + Target*IO
                X_red2 = pd.DataFrame({"comp": d[comp].values, "trt": d["is_IO"].values})
                X_red2["comp_trt"] = X_red2["comp"] * X_red2["trt"]
                for c in base_covs:
                    X_red2[c] = d[c].astype(float).values
                res_red2 = sm.Logit(y_all, sm.add_constant(X_red2, has_constant="add")).fit(disp=False, maxiter=200)

                X_red1 = X_red2.copy()
                X_red1["tgt"] = d[target].values
                res_red1 = sm.Logit(y_all, sm.add_constant(X_red1, has_constant="add")).fit(disp=False, maxiter=200)

                X_full = X_red1.copy()
                X_full["tgt_trt"] = X_full["tgt"] * X_full["trt"]
                res_full = sm.Logit(y_all, sm.add_constant(X_full, has_constant="add")).fit(disp=False, maxiter=200)

                lrt_2df = max(2.0 * (res_full.llf - res_red2.llf), 0.0)
                p_lrt_2df = float(stats.chi2.sf(lrt_2df, df=2))
                lrt_1df = max(2.0 * (res_full.llf - res_red1.llf), 0.0)
                p_lrt_1df = float(stats.chi2.sf(lrt_1df, df=1))

                b_ti, se_ti, p_ti = float(res_full.params["tgt_trt"]), float(res_full.bse["tgt_trt"]), float(res_full.pvalues["tgt_trt"])
                b_ci, se_ci, p_ci = float(res_full.params["comp_trt"]), float(res_full.bse["comp_trt"]), float(res_full.pvalues["comp_trt"])

                rows.append({
                    "analysis_type": "Joint_Full_Interaction_SpecA",
                    "subset": subset_lbl,
                    "target": target,
                    "competitor": comp,
                    "n_total": len(d),
                    "n_IO": len(d_io),
                    "n_events": int(y_all.sum()),
                    "spearman_r_with_target": round(r_tc, 4),
                    "spearman_r_with_TCF4": np.nan,
                    "IO_AUC": np.nan,
                    "IO_AUC_CI95": "",
                    "OR_Ctrl": round(float(np.exp(res_full.params["tgt"])), 4),
                    "P_Ctrl": round(float(res_full.pvalues["tgt"]), 6),
                    "OR_IO": np.nan,
                    "OR_IO_CI95": "",
                    "OR_int": round(float(np.exp(b_ti)), 4),
                    "OR_int_CI95": f"[{np.exp(b_ti - 1.96*se_ti):.2f}-{np.exp(b_ti + 1.96*se_ti):.2f}]",
                    "Wald_P_int": round(p_ti, 6),
                    "comp_OR_int": round(float(np.exp(b_ci)), 4),
                    "comp_Wald_P_int": round(p_ci, 6),
                    "nested_LRT_2df_P": round(p_lrt_2df, 6),
                    "nested_LRT_1df_int_P": round(p_lrt_1df, 6),
                    "DeLong_delta_AUC": np.nan,
                    "DeLong_P": np.nan,
                })
                print(
                    f"  [SpecA FullJoint] {target:13s} + {comp:15s} (r={r_tc:.3f}): "
                    f"Tgt OR_int={np.exp(b_ti):.2f} [{np.exp(b_ti-1.96*se_ti):.2f}-{np.exp(b_ti+1.96*se_ti):.2f}] (P={p_ti:.4f}) | "
                    f"Comp OR_int={np.exp(b_ci):.2f} (P={p_ci:.4f}) | LRT_2df P={p_lrt_2df:.4f} | LRT_1df P={p_lrt_1df:.4f}"
                )

                # Spec B (Main-Effect Adjusted Competitor, matching Table 2 covariate adjustment)
                X_b0 = pd.DataFrame({"comp": d[comp].values, "trt": d["is_IO"].values})
                for c in base_covs:
                    X_b0[c] = d[c].astype(float).values
                res_b0 = sm.Logit(y_all, sm.add_constant(X_b0, has_constant="add")).fit(disp=False, maxiter=200)
                X_b1 = X_b0.copy()
                X_b1["tgt"] = d[target].values
                X_b1["tgt_trt"] = X_b1["tgt"] * X_b1["trt"]
                res_b1 = sm.Logit(y_all, sm.add_constant(X_b1, has_constant="add")).fit(disp=False, maxiter=200)
                b_bi, se_bi, p_bi = float(res_b1.params["tgt_trt"]), float(res_b1.bse["tgt_trt"]), float(res_b1.pvalues["tgt_trt"])
                lrt_b2 = max(2.0 * (res_b1.llf - res_b0.llf), 0.0)
                p_lrt_b2 = float(stats.chi2.sf(lrt_b2, df=2))
                rows.append({
                    "analysis_type": "Adj_MainEffect_SpecB",
                    "subset": subset_lbl,
                    "target": target,
                    "competitor": comp,
                    "n_total": len(d),
                    "n_IO": len(d_io),
                    "n_events": int(y_all.sum()),
                    "spearman_r_with_target": round(r_tc, 4),
                    "spearman_r_with_TCF4": np.nan,
                    "IO_AUC": np.nan,
                    "IO_AUC_CI95": "",
                    "OR_Ctrl": round(float(np.exp(res_b1.params["tgt"])), 4),
                    "P_Ctrl": round(float(res_b1.pvalues["tgt"]), 6),
                    "OR_IO": np.nan,
                    "OR_IO_CI95": "",
                    "OR_int": round(float(np.exp(b_bi)), 4),
                    "OR_int_CI95": f"[{np.exp(b_bi - 1.96*se_bi):.2f}-{np.exp(b_bi + 1.96*se_bi):.2f}]",
                    "Wald_P_int": round(p_bi, 6),
                    "comp_OR_int": np.nan,
                    "comp_Wald_P_int": np.nan,
                    "nested_LRT_2df_P": round(p_lrt_b2, 6),
                    "nested_LRT_1df_int_P": np.nan,
                    "DeLong_delta_AUC": np.nan,
                    "DeLong_P": np.nan,
                })
                print(
                    f"  [SpecB MainAdj  ] {target:13s} adj {comp:12s} (r={r_tc:.3f}): "
                    f"Tgt OR_int={np.exp(b_bi):.2f} [{np.exp(b_bi-1.96*se_bi):.2f}-{np.exp(b_bi+1.96*se_bi):.2f}] (P={p_bi:.4f}) | LRT_2df P={p_lrt_b2:.4f}"
                )

        # 1C. Exact DeLong comparisons in Pooled IO arm
        print(f"\n--- [{subset_lbl}] Exact Sun-Xu DeLong Comparisons in IO Arm (n={len(d_io)}) ---")
        for comp in ["Niche_noTCF4_z", "EMT_Score_z", "CAF_Score_z", "TCF4_z", "Endothelial_Score_z"]:
            a1, a2, diff, dp = delong_roc_test(y_io, d_io["TCF4_Niche_z"].values, d_io[comp].values)
            rows.append({
                "analysis_type": "DeLong_IO_Comparison",
                "subset": subset_lbl,
                "target": "TCF4_Niche_z",
                "competitor": comp,
                "n_total": len(d_io),
                "n_IO": len(d_io),
                "n_events": int(y_io.sum()),
                "spearman_r_with_target": round(float(spearmanr(d_io["TCF4_Niche_z"], d_io[comp])[0]), 4),
                "spearman_r_with_TCF4": np.nan,
                "IO_AUC": round(a1, 4),
                "IO_AUC_CI95": f"comp_AUC={a2:.4f}",
                "OR_Ctrl": np.nan, "P_Ctrl": np.nan, "OR_IO": np.nan, "OR_IO_CI95": "",
                "OR_int": np.nan, "OR_int_CI95": "", "Wald_P_int": np.nan,
                "comp_OR_int": np.nan, "comp_Wald_P_int": np.nan,
                "nested_LRT_2df_P": np.nan, "nested_LRT_1df_int_P": np.nan,
                "DeLong_delta_AUC": round(diff, 4),
                "DeLong_P": round(dp, 6),
            })
            print(f"  TCF4_Niche ({a1:.4f}) vs {comp:20s} ({a2:.4f}): dAUC={diff:+.4f}, DeLong P={dp:.4f}")

    out_df = pd.DataFrame(rows)
    out_df.to_csv(PROC_DIR / "w5_competitor_emt_caf_benchmark.csv", index=False)
    print(f"\n[Saved] w5_competitor_emt_caf_benchmark.csv (rows={len(out_df)})")
    return out_df


# ==============================================================================
# PART 2: Quantitative Vascular/Endothelial Validation (Bulk + 4 Visium Slides)
# ==============================================================================
def fetch_cbioportal_genes(study_id: str, profile_id: str, sample_list_id: str, genes: List[str], cache_path: Path) -> pd.DataFrame:
    if cache_path.exists():
        print(f"  [Cache] {cache_path.name}")
        return pd.read_parquet(cache_path)
    s = requests.Session()
    s.headers.update({"User-Agent": "project_tnbc_rt/5.0 (academic-research)"})
    print(f"  [cBioPortal] Fetching {genes} for {study_id}...")
    r = s.post(f"{CBIO_API}/genes/fetch", params={"geneIdType": "HUGO_GENE_SYMBOL"}, json=genes, timeout=60)
    r.raise_for_status()
    ginfo = r.json()
    eid_to_sym = {int(x["entrezGeneId"]): str(x["hugoGeneSymbol"]) for x in ginfo}
    eids = sorted(eid_to_sym.keys())
    r2 = s.post(
        f"{CBIO_API}/molecular-profiles/{profile_id}/molecular-data/fetch",
        params={"projection": "SUMMARY"},
        json={"sampleListId": sample_list_id, "entrezGeneIds": eids},
        timeout=90,
    )
    r2.raise_for_status()
    df = pd.DataFrame(r2.json())
    df["gene"] = df["entrezGeneId"].map(eid_to_sym)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    wide = df.pivot_table(index="sampleId", columns="gene", values="value", aggfunc="mean")
    mx = float(np.nanmax(wide.to_numpy()))
    mn = float(np.nanmin(wide.to_numpy()))
    if mx > 100.0 and mn >= -1e-6:
        wide = np.log2(np.clip(wide, 0.0, None) + 1.0)
    wide.to_parquet(cache_path)
    print(f"  [Saved] {cache_path.name}: shape={wide.shape}")
    return wide


def map_broad_region(label: object) -> str:
    if pd.isna(label):
        return "Excluded"
    s = str(label).strip().lower()
    if "artefact" in s or "artifact" in s:
        return "Excluded"
    if "invasive cancer" in s:
        return "Invasive Cancer"
    if s == "stroma" or "stroma + adipose" in s:
        return "Stroma"
    if ("lymphocyte" in s and "normal" not in s and "invasive" not in s) or s == "tls":
        return "Lymphocytes / TLS"
    if "normal" in s or "dcis" in s:
        return "Normal / DCIS"
    if "necrosis" in s:
        return "Necrosis"
    if "adipose" in s:
        return "Adipose"
    return "Other"


def open_maybe_gzip(path: Path, mode: str = "rt"):
    with open(path, "rb") as fb:
        magic = fb.read(2)
    if magic == b"\x1f\x8b":
        return gzip.open(path, mode) if "b" in mode else gzip.open(path, mode, encoding="utf-8")
    return open(path, mode) if "b" in mode else open(path, mode, encoding="utf-8")


def clifford_spatial_test(x: np.ndarray, y: np.ndarray, coords: np.ndarray, n_bins: int = 12) -> Tuple[float, float, float, float]:
    n = len(x)
    r_val, raw_p = spearmanr(x, y)
    if not np.isfinite(r_val) or n < 15:
        return float(r_val), float(raw_p), float(n), float(raw_p)
    rx = pd.Series(x).rank().to_numpy(dtype=np.float64)
    ry = pd.Series(y).rank().to_numpy(dtype=np.float64)
    rx = (rx - rx.mean()) / (rx.std(ddof=0) + 1e-12)
    ry = (ry - ry.mean()) / (ry.std(ddof=0) + 1e-12)
    tree = cKDTree(coords)
    d2, _ = tree.query(coords, k=2)
    d_nn = float(np.median(d2[:, 1]))
    sum_var_num = float(n)
    prev_r = 0.0
    for k in range(1, n_bins + 1):
        rad_hi = (k + 0.5) * d_nn
        pairs_hi = tree.query_pairs(r=rad_hi, output_type="ndarray")
        if len(pairs_hi) == 0:
            prev_r = rad_hi
            continue
        if prev_r > 0:
            dists = np.linalg.norm(coords[pairs_hi[:, 0]] - coords[pairs_hi[:, 1]], axis=1)
            ann = pairs_hi[dists > prev_r]
        else:
            ann = pairs_hi
        n_pairs = len(ann)
        if n_pairs >= 20:
            cov_x = float(np.mean(rx[ann[:, 0]] * rx[ann[:, 1]]))
            cov_y = float(np.mean(ry[ann[:, 0]] * ry[ann[:, 1]]))
            sum_var_num += 2.0 * n_pairs * cov_x * cov_y
        prev_r = rad_hi
    var_r = max(sum_var_num / (n ** 2), 1.0 / n)
    n_eff = float(np.clip(1.0 + 1.0 / var_r, 4.0, float(n)))
    df_eff = max(n_eff - 2.0, 2.0)
    t_stat = abs(r_val) * np.sqrt(df_eff / max(1.0 - r_val ** 2, 1e-12))
    p_clifford = float(2.0 * student_t.sf(t_stat, df=df_eff))
    return float(r_val), float(raw_p), round(n_eff, 1), p_clifford


def run_part2_endothelial() -> pd.DataFrame:
    print("\n" + "=" * 72)
    print("PART 2: Vascular/Endothelial Validation (PECAM1, VWF, CDH5, KDR)")
    print("=" * 72)
    rows = []

    # 2A. Bulk Tri-Cohort (METABRIC TNBC, TCGA Basal, I-SPY2 TNBC)
    metabric = pd.read_parquet(PROC_DIR / "brca_metabric.parquet")
    tcga = pd.read_parquet(PROC_DIR / "brca_tcga_pan_can_atlas_2018.parquet")
    ispy2 = pd.read_parquet(PROC_DIR / "ispy2_gse194040.parquet")

    m_endo = fetch_cbioportal_genes(
        "brca_metabric", "brca_metabric_mrna", "brca_metabric_mrna",
        ENDO_GENES, PROC_DIR / "w5_endo_expr_metabric.parquet",
    )
    t_endo = fetch_cbioportal_genes(
        "brca_tcga_pan_can_atlas_2018",
        "brca_tcga_pan_can_atlas_2018_rna_seq_v2_mrna",
        "brca_tcga_pan_can_atlas_2018_rna_seq_v2_mrna",
        ENDO_GENES, PROC_DIR / "w5_endo_expr_tcga.parquet",
    )
    exp194 = pd.read_csv(
        RAW_DIR / "gse194040" / "GSE194040_ISPY2ResID_AgilentGeneExp_990_FrshFrzn_meanCol_geneLevel_n988.txt.gz",
        sep="\t", index_col=0,
    )
    i_endo = exp194.loc[ENDO_GENES].T.astype(float)
    i_endo.index = i_endo.index.astype(str).str.strip()

    m_tnbc = metabric[metabric["is_TNBC"] == True].set_index("sampleId")
    t_tnbc = tcga[tcga["is_TNBC"] == True].set_index("sampleId")
    i_tnbc = ispy2[ispy2["is_TNBC"] == True].set_index("expr_sample_id")

    print("\n--- Bulk Tri-Cohort Spearman r vs Endothelial_Score (ddof=1) ---")
    bulk_rows = []
    for coh_lbl, base_df, endo_mat in [
        ("METABRIC_TNBC", m_tnbc, m_endo),
        ("TCGA_Basal", t_tnbc, t_endo),
        ("ISPY2_TNBC", i_tnbc, i_endo),
    ]:
        sub_e = endo_mat.reindex(base_df.index).dropna(how="all")
        z_e = sub_e.apply(z_ddof1, axis=0)
        e_score = z_ddof1(z_e[ENDO_GENES].mean(axis=1))
        comb = base_df[["TCF4", "TCF7L2", "USP10"]].join(e_score.rename("Endothelial_Score"), how="inner")
        for anc in ["TCF4", "TCF7L2", "USP10"]:
            sub = comb[[anc, "Endothelial_Score"]].dropna()
            rv, pv = spearmanr(sub[anc], sub["Endothelial_Score"])
            bulk_rows.append({
                "modality": "Bulk_Cohort",
                "cohort_or_slide": coh_lbl,
                "anchor": anc,
                "feature": "Endothelial_Score",
                "n": int(len(sub)),
                "spearman_r": round(float(rv), 4),
                "raw_P": float(pv),
                "N_eff": np.nan,
                "clifford_P": np.nan,
                "delta_mean_1ring": np.nan,
                "cohen_d_1ring": np.nan,
                "perm10k_global_P": np.nan,
                "perm10k_within_region_P": np.nan,
            })
    bulk_df = pd.DataFrame(bulk_rows)
    bulk_df["BH_FDR"] = multipletests(bulk_df["raw_P"], method="fdr_bh")[1]
    for _, r in bulk_df.iterrows():
        print(f"  {r['cohort_or_slide']:15s} | {r['anchor']:6s} vs Endothelial_Score (n={r['n']}): r={r['spearman_r']:+.4f}, P={r['raw_P']:.3e}, FDR={r['BH_FDR']:.3e}")
    rows.extend(bulk_df.to_dict("records"))

    # 2B. 4 TNBC Visium Slides: Clifford Correlation + 10,000x 1-ring Permutation (global & within-region)
    print("\n--- 4 TNBC Visium Slides: Clifford Correlation & 10,000x 1-ring Enrichment ---")
    vis_rows = []
    for sid in TNBC_SLIDES:
        m_dir = RAW_EXT / "filtered_count_matrices" / f"{sid}_filtered_count_matrix"
        sp_dir = RAW_EXT / "spatial" / f"{sid}_spatial"
        meta_path = RAW_EXT / "metadata" / f"{sid}_metadata.csv"

        with open_maybe_gzip(m_dir / "features.tsv.gz", "rt") as f:
            genes = [l.strip().split("\t")[1] if len(l.strip().split("\t")) >= 2 else l.strip() for l in f]
        with open_maybe_gzip(m_dir / "barcodes.tsv.gz", "rt") as f:
            barcodes = [l.strip() for l in f]
        with open_maybe_gzip(m_dir / "matrix.mtx.gz", "rb") as f:
            mat = mmread(f).tocsr()

        meta = pd.read_csv(meta_path)
        meta = meta.rename(columns={meta.columns[0]: "barcode"})
        meta["broad_region"] = meta["Classification"].apply(map_broad_region)
        pos = pd.read_csv(
            sp_dir / "tissue_positions_list.csv", header=None,
            names=["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"],
        )
        df = meta.merge(pos, on="barcode", how="inner")
        df = df[df["in_tissue"] == 1].reset_index(drop=True)

        bc_to_col = {bc: idx for idx, bc in enumerate(barcodes)}
        keep_idx = np.array([bc_to_col[b] for b in df["barcode"] if b in bc_to_col], dtype=int)
        df = df[df["barcode"].isin(bc_to_col)].reset_index(drop=True)
        mat_sub = mat[:, keep_idx].tocsr()

        spot_totals = np.asarray(mat_sub.sum(axis=0)).ravel().astype(np.float64)
        scale = np.where(spot_totals > 0, 10000.0 / spot_totals, 0.0)
        sym_idx: Dict[str, List[int]] = {}
        for idx, g in enumerate(genes):
            if g in ENDO_GENES or g in ("TCF4", "TCF7L2"):
                sym_idx.setdefault(g, []).append(idx)

        for g in ["TCF4", "TCF7L2"] + ENDO_GENES:
            if g in sym_idx:
                raw = np.asarray(mat_sub[sym_idx[g], :].sum(axis=0)).ravel().astype(np.float64)
                df[g] = np.log1p(raw * scale)
                if g in ("TCF4", "TCF7L2"):
                    df[f"{g}_raw"] = raw
            else:
                df[g] = 0.0
        avail_endo = [g for g in ENDO_GENES if g in sym_idx]
        df["Endothelial_Score"] = df[avail_endo].mean(axis=1)

        coords = df[["pxl_col", "pxl_row"]].to_numpy(dtype=np.float64)
        tree = cKDTree(coords)
        d2, _ = tree.query(coords, k=2)
        d_nn = float(np.median(d2[:, 1]))
        nbrs = [np.array([j for j in nl if j != i], dtype=int) for i, nl in enumerate(tree.query_ball_point(coords, r=1.35 * d_nn))]
        has_nbr = np.array([len(nl) > 0 for nl in nbrs])
        regions = df["broad_region"].astype(str).values
        reg_indices = [np.where(regions == rg)[0] for rg in np.unique(regions)]

        # Precompute 1-ring mean Endothelial_Score
        endo_vals = df["Endothelial_Score"].to_numpy(dtype=np.float64)
        nm = np.full(len(df), np.nan)
        for i, nl in enumerate(nbrs):
            if len(nl) > 0:
                nm[i] = endo_vals[nl].mean()

        rng = np.random.default_rng(2026)
        n_perm = 10000
        for anc, raw_col in [("TCF4", "TCF4_raw"), ("TCF7L2", "TCF7L2_raw")]:
            rv, raw_p, n_eff, p_clif = clifford_spatial_test(df[anc].to_numpy(), endo_vals, coords)

            pos_mask = (df[raw_col].to_numpy() > 0) & has_nbr
            valid_idx = np.where(has_nbr)[0]
            n_pos = int(pos_mask.sum())
            n_neg = int((has_nbr & ~pos_mask).sum())
            n_val = n_pos + n_neg
            y_val = nm[valid_idx]
            y_pos = nm[pos_mask]
            y_neg = nm[has_nbr & ~pos_mask]
            obs_diff = float(y_pos.mean() - y_neg.mean())
            pooled_sd = float(np.sqrt(((len(y_pos) - 1) * y_pos.var(ddof=1) + (len(y_neg) - 1) * y_neg.var(ddof=1)) / max(n_val - 2, 1)))
            cohen_d = obs_diff / pooled_sd if pooled_sd > 1e-12 else 0.0
            obs_abs = abs(obs_diff)
            tot_sum = float(y_val.sum())

            ge_global = 0
            for _ in range(n_perm):
                perm_idx = rng.choice(n_val, size=n_pos, replace=False)
                s_p = float(y_val[perm_idx].sum())
                d_p = (s_p / n_pos) - ((tot_sum - s_p) / n_neg)
                if abs(d_p) >= obs_abs - 1e-12:
                    ge_global += 1
            p_global = (ge_global + 1) / (n_perm + 1)

            reg_valid = []
            for ridx in reg_indices:
                ridx_v = ridx[has_nbr[ridx]]
                k_pos = int(pos_mask[ridx_v].sum())
                if len(ridx_v) > 0 and k_pos > 0:
                    reg_valid.append((nm[ridx_v], len(ridx_v), k_pos))
            ge_within = 0
            for _ in range(n_perm):
                s_p = 0.0
                for arr, m_len, k_pos in reg_valid:
                    if k_pos == m_len:
                        s_p += float(arr.sum())
                    else:
                        idx_k = rng.choice(m_len, size=k_pos, replace=False)
                        s_p += float(arr[idx_k].sum())
                d_p = (s_p / n_pos) - ((tot_sum - s_p) / n_neg)
                if abs(d_p) >= obs_abs - 1e-12:
                    ge_within += 1
            p_within = (ge_within + 1) / (n_perm + 1)

            vis_rows.append({
                "modality": "Visium_Spatial",
                "cohort_or_slide": sid,
                "anchor": anc,
                "feature": "Endothelial_Score",
                "n": int(len(df)),
                "spearman_r": round(rv, 4),
                "raw_P": float(raw_p),
                "N_eff": n_eff,
                "clifford_P": float(p_clif),
                "delta_mean_1ring": round(obs_diff, 4),
                "cohen_d_1ring": round(cohen_d, 4),
                "perm10k_global_P": round(p_global, 5),
                "perm10k_within_region_P": round(p_within, 5),
            })
            print(
                f"  {sid:10s} | {anc:6s}: r={rv:+.4f} (N_eff={n_eff:.1f}, ClifP={p_clif:.3e}) | "
                f"1-ring d={cohen_d:+.3f} (globP={p_global:.4f}, withinP={p_within:.4f})"
            )

    vis_df = pd.DataFrame(vis_rows)
    # BH-FDR across 4 slides per anchor for Clifford P
    vis_df["BH_FDR"] = np.nan
    for anc, grp in vis_df.groupby("anchor"):
        vis_df.loc[grp.index, "BH_FDR"] = multipletests(grp["clifford_P"], method="fdr_bh")[1]
    rows.extend(vis_df.to_dict("records"))

    out_df = pd.DataFrame(rows)
    out_df.to_csv(PROC_DIR / "w5_endothelial_validation.csv", index=False)
    print(f"\n[Saved] w5_endothelial_validation.csv (rows={len(out_df)})")
    return out_df


# ==============================================================================
# PART 3: GSE246613 On-Treatment (PD1) pDC Intrinsic ISG / Type-I IFN Program
# ==============================================================================
def run_part3_pdc_isg() -> pd.DataFrame:
    print("\n" + "=" * 72)
    print("PART 3: GSE246613 PD1 pDC Intrinsic ISG / Type-I IFN Phenotype")
    print("=" * 72)
    h5_path = RAW_DIR / "gse246613" / "GSE246613_PembroRT_immune_R100_final.h5ad"
    adata = ad.read_h5ad(h5_path, backed="r")

    isg_genes = ["ISG15", "IFI44L", "IFIT1", "IFIT3", "MX1"]
    ifn_genes = ["IFNA1", "IFNB1"]
    target_genes = isg_genes + ifn_genes + ["LILRA4", "CLEC4C", "TCF4"]
    gene_idx = [adata.var_names.get_loc(g) for g in target_genes]

    obs = adata.obs[["cohort", "treatment", "pCR", "RCB", "total_counts", "celltype", "subcluster"]].copy()
    # Extract expression matrix for all timepoints for just these 10 genes (~342k x 10 -> ~14 MB, ultra fast!)
    X_sub = adata[:, gene_idx].X
    if hasattr(X_sub, "toarray"):
        X_sub = X_sub.toarray()
    X_sub = np.asarray(X_sub, dtype=np.float64)
    adata.file.close()

    # Detect whether X_sub is raw counts or log-normalized
    is_raw = bool(np.allclose(X_sub[:1000], np.round(X_sub[:1000])) and X_sub.max() > 20)
    print(f"  [h5ad] Loaded {X_sub.shape[0]:,} cells x {len(target_genes)} genes (is_raw={is_raw}, max={X_sub.max():.2f})")

    df = obs.reset_index(drop=True)
    tc = df["total_counts"].astype(float).to_numpy()
    scale = np.where(tc > 0, 10000.0 / tc, 0.0)
    for j, g in enumerate(target_genes):
        col_raw = X_sub[:, j]
        df[f"{g}_raw"] = col_raw
        df[g] = np.log1p(col_raw * scale) if is_raw else col_raw

    # Canonical pCR parsing: in GSE246613 immune obs, check exact values
    pcr_vals = df["pCR"].astype(str).str.strip().str.lower()
    print(f"  [h5ad] pCR unique values: {pcr_vals.value_counts().to_dict()}")
    df["is_NR"] = np.where(pcr_vals.isin(["0", "no", "false", "non-pcr", "rd", "nr", "0.0"]), 1,
                           np.where(pcr_vals.isin(["1", "yes", "true", "pcr", "r", "1.0"]), 0, np.nan))

    df["ISG_Score"] = df[isg_genes].mean(axis=1)
    df["IFN1_Score"] = df[ifn_genes].mean(axis=1)
    df["is_pDC"] = (df["LILRA4_raw"] > 0) | (df["CLEC4C_raw"] > 0)

    # Report pDC cell counts across timepoints
    for tp in ["Base", "PD1", "RTPD1"]:
        sub_tp = df[(df["treatment"].astype(str) == tp) & df["is_pDC"] & df["is_NR"].notna()]
        print(f"  [{tp}] Total pDC cells={len(sub_tp)} (NR={(sub_tp['is_NR']==1).sum()}, R={(sub_tp['is_NR']==0).sum()}), patients={sub_tp['cohort'].nunique()}")

    rows = []
    feats = isg_genes + ifn_genes + ["ISG_Score", "IFN1_Score", "TCF4"]

    for tp in ["PD1", "Base", "RTPD1"]:
        pdc = df[(df["treatment"].astype(str) == tp) & df["is_pDC"] & df["is_NR"].notna()].copy()
        pdc_nr = pdc[pdc["is_NR"] == 1]
        pdc_r = pdc[pdc["is_NR"] == 0]

        # 3A. Cell-level test
        cell_batch = []
        for ft in feats:
            v_nr = pdc_nr[ft].to_numpy(dtype=float)
            v_r = pdc_r[ft].to_numpy(dtype=float)
            if len(v_nr) < 5 or len(v_r) < 5:
                continue
            _, p_mwu = mannwhitneyu(v_nr, v_r, alternative="two-sided")
            l2fc = float(np.log2((v_nr.mean() + 0.01) / (v_r.mean() + 0.01)))
            pos_nr = float((pdc_nr[f"{ft}_raw"] > 0).mean() * 100) if f"{ft}_raw" in pdc_nr.columns else np.nan
            pos_r = float((pdc_r[f"{ft}_raw"] > 0).mean() * 100) if f"{ft}_raw" in pdc_r.columns else np.nan
            cell_batch.append({
                "timepoint": tp,
                "level": "Cell_Level",
                "min_pdc_filter": 0,
                "feature": ft,
                "n_NR": int(len(v_nr)),
                "n_R": int(len(v_r)),
                "mean_NR": round(float(v_nr.mean()), 4),
                "mean_R": round(float(v_r.mean()), 4),
                "median_NR": round(float(np.median(v_nr)), 4),
                "median_R": round(float(np.median(v_r)), 4),
                "pct_pos_NR": round(pos_nr, 2) if np.isfinite(pos_nr) else np.nan,
                "pct_pos_R": round(pos_r, 2) if np.isfinite(pos_r) else np.nan,
                "log2FC_NR_vs_R": round(l2fc, 4),
                "AUC_NR": np.nan,
                "mwu_P": float(p_mwu),
            })
        if cell_batch:
            cdf = pd.DataFrame(cell_batch)
            cdf["BH_FDR"] = np.nan
            fin = cdf["mwu_P"].notna()
            if fin.any():
                cdf.loc[fin, "BH_FDR"] = multipletests(cdf.loc[fin, "mwu_P"], method="fdr_bh")[1]
            rows.extend(cdf.to_dict("records"))

        # 3B. Patient-level mean tests (all patients with >=1 pDC, plus >=5 and >=10 sensitivity for PD1)
        pt_grp = pdc.groupby("cohort", observed=True).agg(
            n_pdc=("is_pDC", "size"),
            is_NR=("is_NR", "first"),
            **{ft: (ft, "mean") for ft in feats},
        ).reset_index()

        thresholds = [1, 5, 10] if tp == "PD1" else [1]
        for min_k in thresholds:
            pt_sub = pt_grp[pt_grp["n_pdc"] >= min_k].copy()
            pt_nr = pt_sub[pt_sub["is_NR"] == 1]
            pt_r = pt_sub[pt_sub["is_NR"] == 0]
            if len(pt_nr) < 3 or len(pt_r) < 3:
                continue
            pt_batch = []
            y_pt = pt_sub["is_NR"].astype(int).to_numpy()
            for ft in feats:
                v_nr = pt_nr[ft].to_numpy(dtype=float)
                v_r = pt_r[ft].to_numpy(dtype=float)
                _, p_mwu = mannwhitneyu(v_nr, v_r, alternative="two-sided")
                auc_v = float(roc_auc_score(y_pt, pt_sub[ft].to_numpy(dtype=float)))
                l2fc = float(np.log2((v_nr.mean() + 0.01) / (v_r.mean() + 0.01)))
                pt_batch.append({
                    "timepoint": tp,
                    "level": f"Patient_Level_pDC_ge{min_k}",
                    "min_pdc_filter": min_k,
                    "feature": ft,
                    "n_NR": int(len(v_nr)),
                    "n_R": int(len(v_r)),
                    "mean_NR": round(float(v_nr.mean()), 4),
                    "mean_R": round(float(v_r.mean()), 4),
                    "median_NR": round(float(np.median(v_nr)), 4),
                    "median_R": round(float(np.median(v_r)), 4),
                    "pct_pos_NR": np.nan,
                    "pct_pos_R": np.nan,
                    "log2FC_NR_vs_R": round(l2fc, 4),
                    "AUC_NR": round(auc_v, 4),
                    "mwu_P": float(p_mwu),
                })
            pdf = pd.DataFrame(pt_batch)
            pdf["BH_FDR"] = np.nan
            fin = pdf["mwu_P"].notna()
            if fin.any():
                pdf.loc[fin, "BH_FDR"] = multipletests(pdf.loc[fin, "mwu_P"], method="fdr_bh")[1]
            rows.extend(pdf.to_dict("records"))

    out_df = pd.DataFrame(rows)
    out_df.to_csv(PROC_DIR / "w5_pdc_isg_phenotype.csv", index=False)

    print("\n--- PD1 pDC ISG/IFN1 Summary (Cell-level & Patient-level >=1 / >=5) ---")
    disp = out_df[(out_df["timepoint"] == "PD1") & (out_df["level"].isin(["Cell_Level", "Patient_Level_pDC_ge1", "Patient_Level_pDC_ge5"]))]
    print(disp[["level", "feature", "n_NR", "n_R", "mean_NR", "mean_R", "log2FC_NR_vs_R", "AUC_NR", "mwu_P", "BH_FDR"]].to_string(index=False))
    print(f"\n[Saved] w5_pdc_isg_phenotype.csv (rows={len(out_df)})")
    return out_df


def main() -> None:
    t0 = time.time()
    run_part1_competitors()
    run_part2_endothelial()
    run_part3_pdc_isg()
    print(f"\n=== Module W5-2 Complete ({time.time() - t0:.1f}s) ===")


if __name__ == "__main__":
    main()
