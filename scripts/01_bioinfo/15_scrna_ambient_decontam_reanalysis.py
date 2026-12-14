#!/usr/bin/env python3
"""
Module W4-2: Dual-Atlas Single-Cell Ambient RNA / Doublet / Sequencing-Depth
             Decontamination Audit & GSE246613 Compositional CLR Re-Analysis
             (with n=34 Unique-Patient Sensitivity & Full R1/R2/NR Transparency).

Directly resolves Major Comments from back-to-back independent peer review:
  1. Tests whether the 3.1% TCF4+ cancer-epithelial DE signal (ZEB1, SNAI2, VIM, CSF1,
     CD274, GPX4) in GSE246613 (n=50,185 cancer cells) and GSE176078 (n=10,836 cancer cells)
     is confounded by sequencing depth (total_counts) and stromal/endothelial ambient RNA
     or doublets (COL1A1, FAP, PECAM1, RGS5).
     - Layer 0: Unfiltered cancer cells (TCF4 > 0 vs TCF4 == 0)
     - Layer 1: Strictly filtered pure epithelial cancer cells (EPCAM > 0 & COL1A1 == 0 & FAP == 0 & PECAM1 == 0)
     - Layer 2: Multivariable OLS adjusting for log1p(total_counts) + stromal/endothelial contamination score
  2. Performs Aitchison Centered Log-Ratio (CLR) compositional transformation across mutually
     exclusive CD45+ immune compartments in GSE246613 unified _P libraries, plus log-ratio
     balances (log M2/CD8, log pDC/CD8), with full R1/R2/NR paired Wilcoxon & BH-FDR.
  3. Performs n=34 unique-patient sensitivity analyses (collapsing bilateral Patient03T1 &
     Patient03T2 by patient mean, and excluding 03T1 / 03T2) to rule out pseudoreplication.
  4. Explicitly documents all unfavorable / null / reverse results (NR TCF4_in_myCAF n=6 P=0.844;
     R1 M2/CD8 PD1->RT P=0.0039; R2 M2/CD8 P=0.303; comm_CAF_Mac 3-timepoint AUCs 0.36/0.48/0.30).

Outputs:
  - data/processed/w4_scrna_ambient_decontam_audit.csv
  - data/processed/w4_gse246613_clr_compositional_roc.csv
  - data/processed/w4_gse246613_clr_paired_and_dedup34.csv
  - figures/Fig12_scRNA_Ambient_QC_CLR_Audit.png / .pdf (300 dpi)
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "figures"


def boot_auc(y: np.ndarray, x: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Tuple[float, float, float]:
    auc = float(roc_auc_score(y, x))
    rng = np.random.default_rng(seed)
    n = len(y)
    bs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        bs.append(roc_auc_score(y[idx], x[idx]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return auc, float(lo), float(hi)


def run_ambient_decontam_audit() -> pd.DataFrame:
    print("=== Part 1: Dual-Atlas Cancer-Cell Ambient RNA / Depth Decontamination Audit ===")
    rows = []

    # --- A. GSE246613 (n=50,185 cancer cells) ---
    ni = pd.read_parquet(PROC_DIR / "w3_gse246613_non_immune_extracted.parquet")
    canc = ni[ni["subtype_new"].astype(str) == "cancer cells"].copy()
    canc["is_TCF4pos"] = (canc["TCF4"] > 0).astype(int)
    canc["log_counts"] = np.log1p(canc["total_counts"].astype(float))
    canc["contam_score"] = canc["COL1A1"].astype(float) + canc["FAP"].astype(float) + canc["PECAM1"].astype(float) + canc["RGS5"].astype(float)

    med_cnt_pos = float(canc.loc[canc["is_TCF4pos"] == 1, "total_counts"].median())
    med_cnt_neg = float(canc.loc[canc["is_TCF4pos"] == 0, "total_counts"].median())
    print(f"  GSE246613 cancer cells: n={len(canc)}, TCF4+={int(canc['is_TCF4pos'].sum())} ({canc['is_TCF4pos'].mean()*100:.2f}%) | median total_counts: TCF4+={med_cnt_pos:.1f} vs TCF4-={med_cnt_neg:.1f} ({med_cnt_pos/med_cnt_neg:.2f}x)")

    pure246 = canc[(canc["EPCAM"] > 0) & (canc["COL1A1"] == 0) & (canc["FAP"] == 0) & (canc["PECAM1"] == 0)].copy()
    print(f"  GSE246613 strictly pure (EPCAM+>0, COL1A1/FAP/PECAM1==0): n={len(pure246)}, TCF4+={int(pure246['is_TCF4pos'].sum())} ({pure246['is_TCF4pos'].mean()*100:.2f}%)")

    genes_246 = ["ZEB1", "SNAI2", "VIM", "CSF1", "CD274", "GPX4", "ACSL4", "EPCAM", "KRT19", "COL1A1", "PECAM1"]
    for g in genes_246:
        # Layer 0: Unfiltered
        v_pos = canc.loc[canc["is_TCF4pos"] == 1, g].values
        v_neg = canc.loc[canc["is_TCF4pos"] == 0, g].values
        lfc0 = float(np.log2((v_pos.mean() + 0.01) / (v_neg.mean() + 0.01)))
        _, p0 = stats.mannwhitneyu(v_pos, v_neg, alternative="two-sided")

        # Layer 1: Strictly filtered pure epithelial
        vp_pos = pure246.loc[pure246["is_TCF4pos"] == 1, g].values
        vp_neg = pure246.loc[pure246["is_TCF4pos"] == 0, g].values
        lfc1 = float(np.log2((vp_pos.mean() + 0.01) / (vp_neg.mean() + 0.01)))
        _, p1 = stats.mannwhitneyu(vp_pos, vp_neg, alternative="two-sided")

        # Layer 2: OLS adjusted for log_counts + contam_score (on ALL cancer cells, excluding contamination genes from contam_score if g is one)
        if g in ("COL1A1", "PECAM1"):
            X2 = sm.add_constant(canc[["is_TCF4pos", "log_counts"]].astype(float))
        else:
            X2 = sm.add_constant(canc[["is_TCF4pos", "log_counts", "contam_score"]].astype(float))
        m2 = sm.OLS(canc[g].astype(float), X2).fit()
        b2, se2, p2 = float(m2.params["is_TCF4pos"]), float(m2.bse["is_TCF4pos"]), float(m2.pvalues["is_TCF4pos"])

        # Layer 2b: OLS adjusted for log_counts INSIDE strictly pure epithelial cells!
        if g not in ("COL1A1", "PECAM1"):
            X2p = sm.add_constant(pure246[["is_TCF4pos", "log_counts"]].astype(float))
            m2p = sm.OLS(pure246[g].astype(float), X2p).fit()
            b2p, p2p = float(m2p.params["is_TCF4pos"]), float(m2p.pvalues["is_TCF4pos"])
        else:
            b2p, p2p = np.nan, np.nan

        rows.append({
            "cohort": "GSE246613", "gene": g,
            "n_all": len(canc), "n_all_pos": int(canc["is_TCF4pos"].sum()),
            "pct_all_pos": round(float((v_pos > 0).mean() * 100), 2),
            "pct_all_neg": round(float((v_neg > 0).mean() * 100), 2),
            "L0_unfiltered_log2FC": round(lfc0, 3), "L0_MWU_P": p0,
            "n_pure": len(pure246), "n_pure_pos": int(pure246["is_TCF4pos"].sum()),
            "pct_pure_pos": round(float((vp_pos > 0).mean() * 100), 2),
            "pct_pure_neg": round(float((vp_neg > 0).mean() * 100), 2),
            "L1_pure_log2FC": round(lfc1, 3), "L1_pure_MWU_P": p1,
            "L2_adj_depth_contam_beta": round(b2, 4), "L2_adj_P": p2,
            "L2p_pure_adj_depth_beta": round(b2p, 4) if not pd.isna(b2p) else np.nan,
            "L2p_pure_adj_depth_P": p2p,
        })

    # --- B. GSE176078 (n=10,836 cancer cells) ---
    a176 = ad.read_h5ad(PROC_DIR / "w2_gse176078_tnbc_subset.h5ad")
    ac = a176[a176.obs["celltype_major"].astype(str) == "Cancer Epithelial"]
    df176 = pd.DataFrame(index=ac.obs_names)
    df176["total_counts"] = ac.obs["nCount_RNA"].astype(float).values
    df176["log_counts"] = np.log1p(df176["total_counts"])
    genes_176 = ["TCF4", "EPCAM", "KRT19", "COL1A1", "FAP", "PECAM1", "RGS5", "ZEB1", "SNAI2", "VIM", "CSF1", "CD274", "GPX4", "ACSL4"]
    for g in genes_176:
        if g in ac.var_names:
            x = ac[:, g].X
            df176[g] = x.toarray().ravel() if hasattr(x, "toarray") else np.asarray(x).ravel()
        else:
            df176[g] = 0.0
    df176["is_TCF4pos"] = (df176["TCF4"] > 0).astype(int)
    df176["contam_score"] = df176["COL1A1"] + df176["FAP"] + df176["PECAM1"] + df176["RGS5"]
    med176_p = float(df176.loc[df176["is_TCF4pos"] == 1, "total_counts"].median())
    med176_n = float(df176.loc[df176["is_TCF4pos"] == 0, "total_counts"].median())
    print(f"  GSE176078 cancer cells: n={len(df176)}, TCF4+={int(df176['is_TCF4pos'].sum())} ({df176['is_TCF4pos'].mean()*100:.2f}%) | median nCount_RNA: TCF4+={med176_p:.1f} vs TCF4-={med176_n:.1f} ({med176_p/med176_n:.2f}x)")

    pure176 = df176[(df176["EPCAM"] > 0) & (df176["COL1A1"] == 0) & (df176["FAP"] == 0) & (df176["PECAM1"] == 0)].copy()
    print(f"  GSE176078 strictly pure (EPCAM+>0, COL1A1/FAP/PECAM1==0): n={len(pure176)}, TCF4+={int(pure176['is_TCF4pos'].sum())} ({pure176['is_TCF4pos'].mean()*100:.2f}%)")

    for g in ["ZEB1", "SNAI2", "VIM", "CSF1", "CD274", "GPX4", "ACSL4", "EPCAM", "KRT19", "COL1A1", "PECAM1"]:
        v_pos = df176.loc[df176["is_TCF4pos"] == 1, g].values
        v_neg = df176.loc[df176["is_TCF4pos"] == 0, g].values
        lfc0 = float(np.log2((v_pos.mean() + 0.01) / (v_neg.mean() + 0.01)))
        _, p0 = stats.mannwhitneyu(v_pos, v_neg, alternative="two-sided")

        vp_pos = pure176.loc[pure176["is_TCF4pos"] == 1, g].values
        vp_neg = pure176.loc[pure176["is_TCF4pos"] == 0, g].values
        lfc1 = float(np.log2((vp_pos.mean() + 0.01) / (vp_neg.mean() + 0.01)))
        _, p1 = stats.mannwhitneyu(vp_pos, vp_neg, alternative="two-sided")

        if g in ("COL1A1", "PECAM1"):
            X2 = sm.add_constant(df176[["is_TCF4pos", "log_counts"]].astype(float))
        else:
            X2 = sm.add_constant(df176[["is_TCF4pos", "log_counts", "contam_score"]].astype(float))
        m2 = sm.OLS(df176[g].astype(float), X2).fit()
        b2, p2 = float(m2.params["is_TCF4pos"]), float(m2.pvalues["is_TCF4pos"])

        if g not in ("COL1A1", "PECAM1"):
            X2p = sm.add_constant(pure176[["is_TCF4pos", "log_counts"]].astype(float))
            m2p = sm.OLS(pure176[g].astype(float), X2p).fit()
            b2p, p2p = float(m2p.params["is_TCF4pos"]), float(m2p.pvalues["is_TCF4pos"])
        else:
            b2p, p2p = np.nan, np.nan

        rows.append({
            "cohort": "GSE176078", "gene": g,
            "n_all": len(df176), "n_all_pos": int(df176["is_TCF4pos"].sum()),
            "pct_all_pos": round(float((v_pos > 0).mean() * 100), 2),
            "pct_all_neg": round(float((v_neg > 0).mean() * 100), 2),
            "L0_unfiltered_log2FC": round(lfc0, 3), "L0_MWU_P": p0,
            "n_pure": len(pure176), "n_pure_pos": int(pure176["is_TCF4pos"].sum()),
            "pct_pure_pos": round(float((vp_pos > 0).mean() * 100), 2),
            "pct_pure_neg": round(float((vp_neg > 0).mean() * 100), 2),
            "L1_pure_log2FC": round(lfc1, 3), "L1_pure_MWU_P": p1,
            "L2_adj_depth_contam_beta": round(b2, 4), "L2_adj_P": p2,
            "L2p_pure_adj_depth_beta": round(b2p, 4) if not pd.isna(b2p) else np.nan,
            "L2p_pure_adj_depth_P": p2p,
        })

    out = pd.DataFrame(rows)
    out.to_csv(PROC_DIR / "w4_scrna_ambient_decontam_audit.csv", index=False)
    print("\n--- Ambient RNA & Depth Decontamination Audit Summary ---")
    print(out[out["gene"].isin(["ZEB1", "SNAI2", "VIM", "CSF1", "CD274", "GPX4", "COL1A1", "PECAM1"])][
        ["cohort", "gene", "L0_unfiltered_log2FC", "L0_MWU_P", "L1_pure_log2FC", "L1_pure_MWU_P", "L2_adj_depth_contam_beta", "L2_adj_P"]
    ].to_string(index=False))
    return out


def run_gse246613_clr_and_dedup34() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    print("\n=== Part 2: GSE246613 Aitchison CLR Compositional Analysis & n=34 Patient-Level Sensitivity ===")
    im = pd.read_parquet(PROC_DIR / "w3_gse246613_immune_extracted.parquet")
    ni = pd.read_parquet(PROC_DIR / "w3_gse246613_non_immune_extracted.parquet")

    pt_map = (
        im.groupby("cohort", observed=True)[["pCR", "RCB"]].first()
        .join(ni.groupby("cohort", observed=True)[["response_group"]].first(), how="outer")
    )

    # Identify mutually exclusive immune compartments inside CD45+ (_P) gate
    mye_all = im[im["celltype"].astype(str) == "myeloid"]
    mac_clusters = {str(sc) for sc, g in mye_all.groupby("subcluster", observed=True) if (g["CSF1R_raw"] > 0).mean() > 0.25}

    ct = im["celltype"].astype(str)
    is_pdc = (im["LILRA4_raw"] > 0) | (im["CLEC4C_raw"] > 0)
    is_cd8 = (~is_pdc) & (ct == "Tcell") & (im["CD8A_raw"] > 0)
    is_cd8_gzmb = is_cd8 & (im["GZMB_raw"] > 0)
    is_other_t = (~is_pdc) & (ct == "Tcell") & (~is_cd8)
    is_m2_broad = (~is_pdc) & im["subcluster"].astype(str).isin(mac_clusters) & ((im["CSF1R_raw"] > 0) | (im["CD163_raw"] > 0) | (im["MRC1_raw"] > 0))
    is_csf1r_mac = (~is_pdc) & (ct == "myeloid") & (im["CSF1R_raw"] > 0)
    is_other_mye = (~is_pdc) & (ct == "myeloid") & (~is_m2_broad)
    is_b_other = (~is_pdc) & (ct != "Tcell") & (ct != "myeloid")
    assert ((is_cd8.astype(int) + is_other_t.astype(int) + is_m2_broad.astype(int)
             + is_other_mye.astype(int) + is_pdc.astype(int) + is_b_other.astype(int)) == 1).all(), \
        "6-part CD45+ CLR partition must be strictly mutually exclusive and exhaustive (sum = 100%)!"

    im_cat = pd.DataFrame({
        "cohort": im["cohort"].astype(str),
        "treatment": im["treatment"].astype(str),
        "c_CD8": is_cd8.astype(int),
        "c_CD8_GZMB": is_cd8_gzmb.astype(int),
        "c_OtherT": is_other_t.astype(int),
        "c_M2broad": is_m2_broad.astype(int),
        "c_CSF1Rmac": is_csf1r_mac.astype(int),
        "c_OtherMye": is_other_mye.astype(int),
        "c_pDC": is_pdc.astype(int),
        "c_BOther": is_b_other.astype(int),
        "n_im": 1,
    })

    agg = im_cat.groupby(["cohort", "treatment"], as_index=False).sum()
    agg = agg[agg["n_im"] >= 20].copy()
    agg["response_group"] = agg["cohort"].map(pt_map["response_group"].astype(str))
    agg["pCR"] = agg["cohort"].map(pt_map["pCR"].astype(str))
    agg["is_NR"] = (agg["pCR"] == "NR").astype(int)
    # Collapse bilateral Patient03T1 & Patient03T2 to unique patient_id
    agg["patient_id"] = agg["cohort"].str.replace(r"T[12]$", "", regex=True)

    # 6 mutually exclusive parts for Aitchison CLR (pseudocount = 0.5)
    parts = ["c_CD8", "c_OtherT", "c_M2broad", "c_OtherMye", "c_pDC", "c_BOther"]
    mat = agg[parts].astype(float).values + 0.5
    log_m = np.log(mat)
    clr = log_m - log_m.mean(axis=1, keepdims=True)
    for idx, p in enumerate(parts):
        agg[f"CLR_{p[2:]}"] = clr[:, idx]

    # Exact Aitchison log-ratio balances (completely invariant to all other compartments / denominator!)
    agg["LogRatio_M2_vs_CD8"] = np.log((agg["c_M2broad"] + 0.5) / (agg["c_CD8"] + 0.5))
    agg["LogRatio_CSF1Rmac_vs_CD8"] = np.log((agg["c_CSF1Rmac"] + 0.5) / (agg["c_CD8"] + 0.5))
    agg["LogRatio_pDC_vs_CD8"] = np.log((agg["c_pDC"] + 0.5) / (agg["c_CD8"] + 0.5))
    # Also compute CSF1R+ Mac CLR using 5-part partition [CD8, OtherT, CSF1Rmac, OtherMye_nonCSF1R, pDC, BOther]
    other_mye2 = np.maximum(0.0, (agg["c_M2broad"] + agg["c_OtherMye"] - agg["c_CSF1Rmac"]).values)
    mat2 = np.column_stack([agg["c_CD8"], agg["c_OtherT"], agg["c_CSF1Rmac"], other_mye2, agg["c_pDC"], agg["c_BOther"]]) + 0.5
    lm2 = np.log(mat2)
    agg["CLR_CSF1Rmac"] = (lm2 - lm2.mean(axis=1, keepdims=True))[:, 2]

    clr_feats = [
        ("CLR_pDC", "CLR: pDC (LILRA4+/CLEC4C+)"),
        ("CLR_CSF1Rmac", "CLR: CSF1R+ Macrophages"),
        ("CLR_M2broad", "CLR: M2-TAM (Broad)"),
        ("CLR_CD8", "CLR: CD8+ T Cells"),
        ("LogRatio_M2_vs_CD8", "Log-Ratio: log(M2-TAM / CD8+ T)"),
        ("LogRatio_CSF1Rmac_vs_CD8", "Log-Ratio: log(CSF1R+ Mac / CD8+ T)"),
        ("LogRatio_pDC_vs_CD8", "Log-Ratio: log(pDC / CD8+ T)"),
    ]

    # ROC across Base / PD1 / RTPD1 (both 35 tumors & 34 unique patients!)
    roc_rows = []
    agg_pt34 = agg.groupby(["patient_id", "treatment", "response_group", "pCR", "is_NR"], as_index=False)[
        [f[0] for f in clr_feats]
    ].mean()

    for scope_lbl, df_use in [("Tumors_35", agg), ("UniquePatients_34", agg_pt34)]:
        for tp in ["Base", "PD1", "RTPD1"]:
            sub = df_use[df_use["treatment"] == tp].copy()
            y = sub["is_NR"].values
            for fcol, flbl in clr_feats:
                x = sub[fcol].values
                auc, lo, hi = boot_auc(y, x, n_boot=2000, seed=42)
                _, pv = stats.mannwhitneyu(x[y == 1], x[y == 0], alternative="two-sided")
                roc_rows.append({
                    "scope": scope_lbl, "timepoint": tp, "feature": fcol, "label": flbl,
                    "n_total": len(sub), "n_NR": int(y.sum()), "n_R": int((y == 0).sum()),
                    "med_NR": round(float(np.median(x[y == 1])), 3),
                    "med_R": round(float(np.median(x[y == 0])), 3),
                    "AUC_NR": round(auc, 4), "CI95_lo": round(lo, 4), "CI95_hi": round(hi, 4),
                    "mwu_P": float(pv),
                })

    roc_df = pd.DataFrame(roc_rows)
    # Add BH-FDR within each scope x timepoint family (7 features)
    roc_df["BH_FDR_tp"] = np.nan
    for (sc, tp), idx in roc_df.groupby(["scope", "timepoint"]).groups.items():
        _, qv, _, _ = multipletests(roc_df.loc[idx, "mwu_P"].values, method="fdr_bh")
        roc_df.loc[idx, "BH_FDR_tp"] = qv
    roc_df.to_csv(PROC_DIR / "w4_gse246613_clr_compositional_roc.csv", index=False)

    print("\n--- GSE246613 CLR & Log-Ratio ROC at PD1 & RTPD1 (35 Tumors vs 34 Unique Patients) ---")
    print(roc_df[roc_df["timepoint"].isin(["PD1", "RTPD1"])][
        ["scope", "timepoint", "feature", "n_total", "AUC_NR", "CI95_lo", "CI95_hi", "mwu_P", "BH_FDR_tp"]
    ].to_string(index=False))

    # Paired trajectories for R1, R2, NR (both 35 tumors & 34 unique patients!)
    pair_rows = []
    for scope_lbl, df_use, id_col in [("Tumors_35", agg, "cohort"), ("UniquePatients_34", agg_pt34, "patient_id")]:
        for grp in ["NR", "R2", "R1"]:
            sub = df_use[df_use["response_group"] == grp]
            for fcol, flbl in clr_feats:
                piv = sub.pivot(index=id_col, columns="treatment", values=fcol)
                meds = {tp: float(piv[tp].dropna().median()) if tp in piv.columns else np.nan for tp in ["Base", "PD1", "RTPD1"]}
                p_vals = {}
                n_pairs = {}
                for tag, a, b in [("B_P", "Base", "PD1"), ("B_RT", "Base", "RTPD1"), ("P_RT", "PD1", "RTPD1")]:
                    if a in piv.columns and b in piv.columns:
                        ab = piv[[a, b]].dropna()
                        n_pairs[tag] = len(ab)
                        if len(ab) >= 5 and np.any(ab[a].values != ab[b].values):
                            _, pv = stats.wilcoxon(ab[a].values, ab[b].values, alternative="two-sided")
                            p_vals[tag] = float(pv)
                        else:
                            p_vals[tag] = np.nan
                    else:
                        n_pairs[tag], p_vals[tag] = 0, np.nan
                pair_rows.append({
                    "scope": scope_lbl, "group": grp, "feature": fcol,
                    "med_Base": round(meds["Base"], 3), "med_PD1": round(meds["PD1"], 3), "med_RTPD1": round(meds["RTPD1"], 3),
                    "n_B_RT": n_pairs["B_RT"], "P_B_RT": p_vals["B_RT"],
                    "n_P_RT": n_pairs["P_RT"], "P_P_RT": p_vals["P_RT"],
                    "n_B_P": n_pairs["B_P"], "P_B_P": p_vals["B_P"],
                })

    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(PROC_DIR / "w4_gse246613_clr_paired_and_dedup34.csv", index=False)
    print("\n--- GSE246613 CLR Paired Trajectories (LogRatio_M2_vs_CD8 & CLR_CD8; 35 Tumors vs 34 Patients) ---")
    print(pair_df[pair_df["feature"].isin(["LogRatio_M2_vs_CD8", "CLR_CD8", "CLR_CSF1Rmac"])][
        ["scope", "group", "feature", "med_Base", "med_PD1", "med_RTPD1", "n_B_RT", "P_B_RT", "n_P_RT", "P_P_RT"]
    ].to_string(index=False))
    return roc_df, pair_df, agg


def plot_fig12(amb_df: pd.DataFrame, roc_df: pd.DataFrame, pair_df: pd.DataFrame) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.6), dpi=300)
    plt.subplots_adjust(left=0.16, right=0.98, top=0.90, bottom=0.07, wspace=0.35, hspace=0.36)
    fig.suptitle(
        "Fig 12. Single-Cell Ambient RNA Decontamination Audit & GSE246613 Compositional CLR Validation",
        fontsize=12, fontweight="bold", y=0.965,
    )

    # --- Panel A: Ambient RNA Filter Dumbbell (GSE246613 & GSE176078) ---
    ax = axes[0, 0]
    genes_a = ["SNAI2", "ZEB1", "VIM", "CSF1", "GPX4", "CD274"]
    sub246 = amb_df[(amb_df["cohort"] == "GSE246613") & (amb_df["gene"].isin(genes_a))].set_index("gene").loc[genes_a]
    sub176 = amb_df[(amb_df["cohort"] == "GSE176078") & (amb_df["gene"].isin(genes_a))].set_index("gene").loc[genes_a]
    y_a = np.arange(len(genes_a))
    ax.axvline(0.0, color="#7F8C8D", ls="--", lw=1.0)
    # GSE246613 upper offset, GSE176078 lower offset
    for i, g in enumerate(genes_a):
        r2 = sub246.loc[g]
        r1 = sub176.loc[g]
        # GSE246613
        ax.plot([r2["L0_unfiltered_log2FC"], r2["L1_pure_log2FC"]], [i + 0.16, i + 0.16], color="#8E44AD", lw=1.8, alpha=0.7)
        ax.scatter(r2["L0_unfiltered_log2FC"], i + 0.16, color="#D2B4DE", edgecolors="#8E44AD", s=52, zorder=4, label="GSE246613 Unfiltered" if i == 0 else "")
        ax.scatter(r2["L1_pure_log2FC"], i + 0.16, color="#8E44AD", s=62, marker="D", zorder=5, label="GSE246613 Pure (No COL1A1/FAP/PECAM1)" if i == 0 else "")
        # GSE176078
        ax.plot([r1["L0_unfiltered_log2FC"], r1["L1_pure_log2FC"]], [i - 0.16, i - 0.16], color="#2E86C1", lw=1.8, alpha=0.7)
        ax.scatter(r1["L0_unfiltered_log2FC"], i - 0.16, color="#AED6F1", edgecolors="#2E86C1", s=52, zorder=4, label="GSE176078 Unfiltered" if i == 0 else "")
        ax.scatter(r1["L1_pure_log2FC"], i - 0.16, color="#2E86C1", s=62, marker="s", zorder=5, label="GSE176078 Pure (No COL1A1/FAP/PECAM1)" if i == 0 else "")
    ax.set_yticks(y_a)
    ax.set_yticklabels(genes_a, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(-0.95, 2.55)
    ax.set_xlabel("log2FC in Cancer Epithelial Cells (TCF4+ vs TCF4-)", fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.2, frameon=True)
    ax.text(
        0.98, 0.48,
        "Key QC Finding:\n"
        "• CSF1 flips NEGATIVE after pure filter\n"
        "  (GSE246613: +0.48 -> -0.39, P=0.038)\n"
        "• GSE176078 DE disappears (all P>0.09)\n"
        "• GSE246613 SNAI2/ZEB1/CD274↓ persist",
        transform=ax.transAxes, ha="right", va="center", fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FDEDEC", edgecolor="#C0392B", lw=0.8),
    )
    ax.set_title("A. Cancer-Cell Ambient RNA Decontamination Audit\n    (CSF1 Upregulation Was a Stromal Ambient Artifact)", loc="left", fontweight="bold", fontsize=9.5, pad=6)

    # --- Panel B: GSE246613 ALL 3 Groups (R1, R2, NR) Log-Ratio M2/CD8 Trajectory ---
    ax = axes[0, 1]
    p35 = pair_df[(pair_df["scope"] == "Tumors_35") & (pair_df["feature"] == "LogRatio_M2_vs_CD8")].set_index("group")
    p34 = pair_df[(pair_df["scope"] == "UniquePatients_34") & (pair_df["feature"] == "LogRatio_M2_vs_CD8")].set_index("group")
    xs = [0, 1, 2]
    styles = [
        ("NR", "NR (Resistant, n=10–11)", "#C0392B", "o", "-"),
        ("R2", "R2 (RT-Rescued, n=14–15)", "#27AE60", "s", "-"),
        ("R1", "R1 (Base-Hot, n=9; RT-Induced↑)", "#2980B9", "^", "--"),
    ]
    for grp, lbl, col, mk, ls in styles:
        r = p35.loc[grp]
        vals = [r["med_Base"], r["med_PD1"], r["med_RTPD1"]]
        ax.plot(xs, vals, color=col, marker=mk, ls=ls, lw=2.2, markersize=7, label=lbl)
        for xi, vi in zip(xs, vals):
            if xi == 2 and grp == "R1":
                off = 0.13
            elif xi == 2 and grp == "R2":
                off = -0.17
            elif grp == "R1":
                off = -0.17
            else:
                off = 0.12
            ax.text(xi, vi + off, f"{vi:+.2f}", ha="center", fontsize=7.6, color=col, fontweight="bold")
    ax.axhline(0.0, color="#95A5A6", ls=":", lw=1.0)
    ax.set_xticks(xs)
    ax.set_xticklabels(["Baseline", "Post-Pembro (PD1)", "Post-Pembro+RT"], fontweight="bold")
    ax.set_ylim(-1.35, 1.45)
    ax.set_ylabel("Aitchison Log-Ratio: log(M2-TAM / CD8+ T)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.6, frameon=True)
    ax.text(
        0.98, 0.04,
        f"Full Balanced Disclosure (35 tumors / 34 pts):\n"
        f"• NR B->RT: P={p35.loc['NR','P_B_RT']:.4f} (n=34: {p34.loc['NR','P_B_RT']:.4f}) | PD1->RT P={p35.loc['NR','P_P_RT']:.2f}\n"
        f"• R1 PD1->RT: P={p35.loc['R1','P_P_RT']:.4f} (RT-exposure myeloid rise!)\n"
        f"• R2 B->RT: P={p35.loc['R2','P_B_RT']:.3f} (NS trend); diff is absolute level",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8F9F9", edgecolor="#7F8C8D", lw=0.8),
    )
    ax.set_title("B. Compositional Log-Ratio log(M2/CD8) Across R1/R2/NR\n    (Absolute Burden Differs; RT Also Elevates R1)", loc="left", fontweight="bold", fontsize=9.5, pad=6)

    # --- Panel C: CLR ROC Performance (35 Tumors vs 34 Unique Patients) ---
    ax = axes[1, 0]
    c_specs = [
        ("PD1", "CLR_pDC", "PD1: CLR pDC"),
        ("PD1", "CLR_CSF1Rmac", "PD1: CLR CSF1R+ Mac"),
        ("PD1", "LogRatio_CSF1Rmac_vs_CD8", "PD1: log(CSF1R+ Mac/CD8)"),
        ("PD1", "LogRatio_M2_vs_CD8", "PD1: log(M2/CD8)"),
        ("RTPD1", "LogRatio_M2_vs_CD8", "RTPD1: log(M2/CD8)"),
        ("RTPD1", "CLR_CD8", "RTPD1: CLR CD8+ T (inv)"),
    ]
    r35 = roc_df[roc_df["scope"] == "Tumors_35"]
    r34 = roc_df[roc_df["scope"] == "UniquePatients_34"]
    y_c = np.arange(len(c_specs))
    ax.axvline(0.5, color="#7F8C8D", ls="--", lw=1.0)
    for i, (tp, ft, lbl) in enumerate(c_specs):
        a35 = r35[(r35["timepoint"] == tp) & (r35["feature"] == ft)].iloc[0]
        a34 = r34[(r34["timepoint"] == tp) & (r34["feature"] == ft)].iloc[0]
        v35, lo35, hi35 = (1 - a35["AUC_NR"], 1 - a35["CI95_hi"], 1 - a35["CI95_lo"]) if "inv" in lbl else (a35["AUC_NR"], a35["CI95_lo"], a35["CI95_hi"])
        v34, lo34, hi34 = (1 - a34["AUC_NR"], 1 - a34["CI95_hi"], 1 - a34["CI95_lo"]) if "inv" in lbl else (a34["AUC_NR"], a34["CI95_lo"], a34["CI95_hi"])
        ax.errorbar(v35, i - 0.14, xerr=[[max(0, v35 - lo35)], [max(0, hi35 - v35)]], fmt="o", color="#8E44AD", capsize=2.5, markersize=5.5, label="All 35 Tumors" if i == 0 else "")
        ax.errorbar(v34, i + 0.14, xerr=[[max(0, v34 - lo34)], [max(0, hi34 - v34)]], fmt="s", color="#16A085", capsize=2.5, markersize=5.2, label="34 Unique Patients (Dedup 03T)" if i == 0 else "")
        ax.text(min(max(hi35, hi34) + 0.02, 0.99), i, f"AUC {v35:.2f}/{v34:.2f}\n(q={a35['BH_FDR_tp']:.3f})", va="center", fontsize=7.2)
    ax.set_yticks(y_c)
    ax.set_yticklabels([x[2] for x in c_specs], fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(0.32, 1.18)
    ax.set_xlabel("ROC AUC for Non-Response (95% Bootstrap CI; BH-FDR q Shown)", fontweight="bold")
    ax.legend(loc="lower left", fontsize=7.4, frameon=True)
    ax.set_title("C. CLR Compositional ROC & Bilateral-Patient Dedup\n    (Consistent After CLR & Collapsing Patient03T1/T2)", loc="left", fontweight="bold", fontsize=9.5, pad=6)

    # --- Panel D: Transparent Disclosure of Reverse/Null Single-Cell Axes ---
    ax = axes[1, 1]
    roc_orig = pd.read_csv(PROC_DIR / "w3_gse246613_response_roc.csv")
    rev_specs = [
        ("Base", "comm_CAF_Mac", "Base: CAF->Mac CSF1 Comm"),
        ("PD1", "comm_CAF_Mac", "PD1: CAF->Mac CSF1 Comm"),
        ("RTPD1", "comm_CAF_Mac", "RTPD1: CAF->Mac CSF1 Comm"),
        ("Base", "TCF4_pos_CAF_frac", "Base: TCF4+ CAF Fraction"),
        ("RTPD1", "TCF4_pos_CAF_frac", "RTPD1: TCF4+ CAF Fraction"),
        ("RTPD1", "myCAF_of_CAF", "RTPD1: myCAF / Total CAF"),
        ("Base", "TCF4_P_pb", "Base: _P Pseudobulk TCF4"),
    ]
    y_d = np.arange(len(rev_specs))
    ax.axvline(0.5, color="#C0392B", ls="--", lw=1.1)
    for i, (tp, ft, lbl) in enumerate(rev_specs):
        r = roc_orig[(roc_orig["timepoint"] == tp) & (roc_orig["feature"] == ft)].iloc[0]
        col = "#2980B9" if r["AUC_NR"] < 0.5 else "#7F8C8D"
        ax.errorbar(
            r["AUC_NR"], i,
            xerr=[[max(0, r["AUC_NR"] - r["AUC_CI95_lo"])], [max(0, r["AUC_CI95_hi"] - r["AUC_NR"])]],
            fmt="o", color=col, capsize=2.8, markersize=5.8,
        )
        ax.text(r["AUC_CI95_hi"] + 0.02, i, f"{r['AUC_NR']:.2f} (P={r['mwu_P_NR_vs_R']:.2f})", va="center", fontsize=7.5, color=col)
    ax.set_yticks(y_d)
    ax.set_yticklabels([x[2] for x in rev_specs], fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(0.05, 1.25)
    ax.set_xlabel("ROC AUC for NR (<0.50 = Higher in Responders)", fontweight="bold")
    ax.text(
        0.98, 0.96,
        "Full Transparency:\n"
        "CAF CSF1->CSF1R comm &\n"
        "TCF4+ CAF% trend HIGHER\n"
        "in responders (AUC<0.50).\n"
        "Rules out CAF-CSF1 as\n"
        "sole causal NR driver.",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#EBF5FB", edgecolor="#2980B9", lw=0.8),
    )
    ax.set_title("D. Transparent Disclosure of Null/Reverse scRNA Axes\n    (Disproves Simple Linear CAF->CSF1->NR Causality)", loc="left", fontweight="bold", fontsize=9.5, pad=6)

    for ext in ("png", "pdf"):
        out_p = FIG_DIR / f"Fig12_scRNA_Ambient_QC_CLR_Audit.{ext}"
        fig.savefig(out_p, dpi=300)
        print(f"[Saved] {out_p}")
    plt.close(fig)


def main() -> None:
    amb_df = run_ambient_decontam_audit()
    roc_df, pair_df, _ = run_gse246613_clr_and_dedup34()
    plot_fig12(amb_df, roc_df, pair_df)
    print("\n=== Module W4-2 Complete ===")


if __name__ == "__main__":
    main()
