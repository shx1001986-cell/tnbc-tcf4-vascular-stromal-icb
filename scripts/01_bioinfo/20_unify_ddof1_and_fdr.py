#!/usr/bin/env python3
"""
Module W5-3: Unified ddof=1 + seed=42 Single-Pipeline Master Recalculation & Complete BH-FDR Registry

Eliminates ALL historical ddof=0 vs ddof=1 micro-drift across the entire I-SPY2 clinical analysis
(single arms, pooled IO, fixed-effects meta-analysis, GSE173839 official benchmark head-to-head,
Sun-Xu DeLong tests, 5-fold stratified OOF-CV, nested LRT, and ALL Table 2 primary + multivariable +
pure-arm + competitor interaction models).

Computes exact BH-FDR multiplicity families for:
  1. Primary I-SPY2 interaction family (m = 12)
  2. Extended Table 2 interaction family (all Table 2 interaction models; exact m recorded)
  3. Visium 12-test (4 slides x 3 features) expression-matched 500-gene random null family
     (+ 4-slide per-feature sub-families)
  4. GSE246613 CLR ROC (Base / PD1 / RTPD1) & paired Base->RTPD1 Wilcoxon families

Outputs:
  - data/processed/Supplementary_Data_ISPY2_PatientLevel.csv (updated with competitor & endothelial columns)
  - data/processed/w5_unified_ddof1_master_table.csv
  - data/processed/w5_unified_fdr_families.csv
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROC_DIR = PROJECT_ROOT / "data" / "processed"

SEED = 42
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


def z_ddof1(s: pd.Series) -> pd.Series:
    x = s.astype(float)
    sd = x.std(ddof=1)
    return (x - x.mean()) / (sd if sd > 1e-12 else 1.0)


def bootstrap_auc_ci(y: np.ndarray, score: np.ndarray, n_boot: int = 2000, seed: int = SEED) -> Tuple[float, float, float]:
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


def cv_oof_auc(df: pd.DataFrame, y_col: str, x_cols: List[str], n_splits: int = 5, seed: int = SEED) -> Tuple[float, np.ndarray]:
    d = df.dropna(subset=[y_col] + x_cols).copy()
    y = d[y_col].astype(int).values
    X = d[x_cols].astype(float).values
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=float)
    for tr, te in skf.split(X, y):
        m = sm.Logit(y[tr], sm.add_constant(X[tr], has_constant="add")).fit(disp=False, maxiter=200)
        oof[te] = m.predict(sm.add_constant(X[te], has_constant="add"))
    return float(roc_auc_score(y, oof)), oof


def lrt_add_feature(df: pd.DataFrame, y_col: str, base_cols: List[str], add_col: str) -> Tuple[float, float, float, float, float, float]:
    d = df.dropna(subset=[y_col] + base_cols + [add_col]).copy()
    y = d[y_col].astype(int)
    m0 = sm.Logit(y, sm.add_constant(d[base_cols].astype(float), has_constant="add")).fit(disp=False, maxiter=200)
    m1 = sm.Logit(y, sm.add_constant(d[base_cols + [add_col]].astype(float), has_constant="add")).fit(disp=False, maxiter=200)
    lr_stat = max(0.0, float(2.0 * (m1.llf - m0.llf)))
    lrt_p = float(stats.chi2.sf(lr_stat, df=1))
    b_add = float(m1.params[add_col])
    se_add = float(m1.bse[add_col])
    return float(np.exp(b_add)), float(np.exp(b_add - 1.96 * se_add)), float(np.exp(b_add + 1.96 * se_add)), float(m1.pvalues[add_col]), lr_stat, lrt_p


def load_unified_ddof1_ispy2() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Single canonical ddof=1 I-SPY2 cohort builder (GSE194040 HER2- n=741 + GSE173839 n=100)."""
    all_genes = sorted(set(
        NICHE_GENES + NICHE_NO_TCF4_GENES + CAF_PURE_GENES + EMT_38_GENES
        + ENDO_GENES + M2_GENES + CD8_GENES + TIS18_GENES + ["TCF7L2", "USP10", "CD274"]
    ))

    def _compute_sigs(expr_df: pd.DataFrame, ids: List[str]) -> pd.DataFrame:
        mat = expr_df.loc[all_genes, ids].T.astype(float)
        zmat = mat.apply(z_ddof1, axis=0)
        out = pd.DataFrame(index=mat.index)
        out["TCF4_z"] = zmat["TCF4"]
        out["TCF7L2_z"] = zmat["TCF7L2"]
        out["USP10_z"] = zmat["USP10"]
        out["CD274_z"] = zmat["CD274"]
        out["TCF4_Niche_z"] = z_ddof1(zmat[NICHE_GENES].mean(axis=1))
        out["Niche_noTCF4_z"] = z_ddof1(zmat[NICHE_NO_TCF4_GENES].mean(axis=1))
        out["CAF_Score_z"] = z_ddof1(zmat[CAF_PURE_GENES].mean(axis=1))
        out["EMT_Score_z"] = z_ddof1(zmat[EMT_38_GENES].mean(axis=1))
        out["Endothelial_Score_z"] = z_ddof1(zmat[ENDO_GENES].mean(axis=1))
        out["M2_TAM_z"] = z_ddof1(zmat[M2_GENES].mean(axis=1))
        out["CD8_T_z"] = z_ddof1(zmat[CD8_GENES].mean(axis=1))
        out["TIS18_z"] = z_ddof1(zmat[TIS18_GENES].mean(axis=1))
        out["M2_minus_CD8_z"] = z_ddof1(out["M2_TAM_z"] - out["CD8_T_z"])
        return out

    exp194 = pd.read_csv(
        RAW_DIR / "gse194040" / "GSE194040_ISPY2ResID_AgilentGeneExp_990_FrshFrzn_meanCol_geneLevel_n988.txt.gz",
        sep="\t", index_col=0,
    )
    meta194 = pd.read_csv(PROC_DIR / "ispy2_gse194040.csv")
    meta194["ResearchID"] = meta194["expr_sample_id"].astype(str)
    meta194 = meta194[(meta194["her2"] == 0) & meta194["ResearchID"].isin(exp194.columns)].copy()
    meta194["pCR"] = meta194["pCR_bin"].astype(int)
    meta194["non_pCR"] = (1 - meta194["pCR"]).astype(int)
    meta194["mp_bin"] = pd.to_numeric(meta194["mp"], errors="coerce")
    s194 = _compute_sigs(exp194, meta194["ResearchID"].tolist())
    df194 = meta194[["ResearchID", "Arm_std", "hr", "her2", "is_TNBC", "pCR", "non_pCR", "mp_bin"]].set_index("ResearchID").join(s194).reset_index()
    df194["cohort"] = "GSE194040"
    df194 = df194.rename(columns={"Arm_std": "arm"})
    df194["subtype"] = np.where(df194["is_TNBC"], "TNBC", "HRpos_HER2neg")
    df194["is_Durva"] = 0.0
    df194["is_IO"] = (df194["arm"] == "Paclitaxel + Pembrolizumab").astype(int)
    df194["is_Chemo_Ctrl"] = (df194["arm"] == "Paclitaxel").astype(int)
    df194["is_PARPi_Ctrl"] = (df194["arm"] == "Paclitaxel + ABT 888 + Carboplatin").astype(int)

    exp173 = pd.read_csv(RAW_DIR / "gse173839" / "expr_geneLevel_n105.txt.gz", sep="\t", index_col=0)
    bio173 = pd.read_csv(RAW_DIR / "gse173839" / "biomarkers.csv.gz")
    bio173["ResearchID"] = bio173["ResearchID"].astype(str)
    bio173["hr"] = bio173["HR.status..0.HR....1..HR.."].astype(int)
    bio173["her2"] = bio173["HER2.status..0..HER2...1..HER2.."].astype(int)
    bio173["is_TNBC"] = (bio173["hr"] == 0) & (bio173["her2"] == 0)
    bio173["mp_bin"] = pd.to_numeric(bio173["MP.1.2..class..0..MP1..1..MP2."], errors="coerce")
    bio173["pCR"] = pd.to_numeric(bio173["pCR.status"], errors="coerce")
    bio173 = bio173[bio173["pCR"].isin([0, 1]) & bio173["ResearchID"].isin(exp173.columns)].copy()
    bio173["pCR"] = bio173["pCR"].astype(int)
    bio173["non_pCR"] = (1 - bio173["pCR"]).astype(int)
    bio173["arm"] = np.where(bio173["Arm"].str.contains("durva", case=False), "Durvalumab + Olaparib + Paclitaxel", "Control_Chemo_173")
    bio173["subtype"] = np.where(bio173["is_TNBC"], "TNBC", "HRpos_HER2neg")
    s173 = _compute_sigs(exp173, bio173["ResearchID"].tolist())
    df173 = bio173.set_index("ResearchID").join(s173).reset_index()
    df173["cohort"] = "GSE173839"
    df173["is_Durva"] = 1.0
    df173["is_IO"] = (df173["arm"] == "Durvalumab + Olaparib + Paclitaxel").astype(int)
    df173["is_Chemo_Ctrl"] = (df173["arm"] == "Control_Chemo_173").astype(int)
    df173["is_PARPi_Ctrl"] = 0

    assert len(set(df194["ResearchID"]) & set(df173["ResearchID"])) == 0

    export_cols = [
        "ResearchID", "cohort", "arm", "subtype", "hr", "her2", "is_TNBC", "pCR", "non_pCR",
        "is_Durva", "is_IO", "is_Chemo_Ctrl", "is_PARPi_Ctrl", "mp_bin",
        "TCF4_z", "TCF7L2_z", "USP10_z", "TCF4_Niche_z", "Niche_noTCF4_z",
        "EMT_Score_z", "CAF_Score_z", "Endothelial_Score_z",
        "CD274_z", "TIS18_z", "M2_TAM_z", "CD8_T_z", "M2_minus_CD8_z",
    ]
    df_all = pd.concat([df194[export_cols], df173[export_cols]], ignore_index=True)

    # Re-export enriched de-identified Supplementary_Data_ISPY2_PatientLevel.csv
    exp_pt = df_all.copy()
    z_cols = [c for c in export_cols if c.endswith("_z")]
    for c in z_cols:
        exp_pt[c] = exp_pt[c].round(6)
    exp_pt.to_csv(PROC_DIR / "Supplementary_Data_ISPY2_PatientLevel.csv", index=False)
    return df194, df173, df_all


def fit_single_arm(sub: pd.DataFrame, arm_lbl: str, subset_lbl: str, feat: str, adj_cols: List[str] = None) -> Dict:
    adj_cols = adj_cols or []
    d = sub.dropna(subset=[feat, "non_pCR"] + adj_cols).copy()
    y = d["non_pCR"].astype(int).values
    x = d[feat].astype(float).values
    auc, lo, hi = bootstrap_auc_ci(y, x, n_boot=2000, seed=SEED)
    _, mwu_p = stats.mannwhitneyu(x[y == 1], x[y == 0], alternative="two-sided")
    X = sm.add_constant(d[[feat] + adj_cols].astype(float), has_constant="add")
    res = sm.Logit(y, X).fit(disp=False, maxiter=200)
    b, se, wp = float(res.params[feat]), float(res.bse[feat]), float(res.pvalues[feat])
    return {
        "section": "Single_or_Pooled_Arm",
        "model": arm_lbl,
        "subset": subset_lbl,
        "feature": feat,
        "adjust_cols": "+".join(adj_cols) if adj_cols else "None",
        "n_total": int(len(d)),
        "n_tx": int(len(d)),
        "n_ctrl": 0,
        "n_non_pCR": int(y.sum()),
        "n_pCR": int((1 - y).sum()),
        "epv": round(min(int(y.sum()), int((1 - y).sum())) / max(1 + len(adj_cols), 1), 2),
        "AUC": round(auc, 4),
        "AUC_CI95_lo": round(lo, 4),
        "AUC_CI95_hi": round(hi, 4),
        "mwu_P": float(mwu_p),
        "OR_ctrl": np.nan, "P_ctrl": np.nan,
        "OR_tx": round(float(np.exp(b)), 4),
        "OR_tx_CI_lo": round(float(np.exp(b - 1.96 * se)), 4),
        "OR_tx_CI_hi": round(float(np.exp(b + 1.96 * se)), 4),
        "P_tx": float(wp),
        "beta_tx": round(b, 6), "se_tx": round(se, 6),
        "OR_int": np.nan, "OR_int_CI_lo": np.nan, "OR_int_CI_hi": np.nan,
        "P_int": np.nan, "delta_AUC": np.nan, "DeLong_P": np.nan, "LRT_P": np.nan,
        "in_primary12": False, "in_table2_ext": False,
        "notes": "",
    }


def fit_interaction(
    df: pd.DataFrame, model_lbl: str, subset_lbl: str, feat: str, tx_col: str,
    adj_cols: List[str], in_primary12: bool = False, in_table2_ext: bool = False, notes: str = "",
) -> Dict:
    cols = [feat, tx_col, "non_pCR"] + adj_cols
    d = df.dropna(subset=cols).copy()
    d["interact"] = d[feat].astype(float) * d[tx_col].astype(float)
    X_cols = [feat, tx_col, "interact"] + adj_cols
    X = sm.add_constant(d[X_cols].astype(float), has_constant="add")
    y = d["non_pCR"].astype(int).values
    res = sm.Logit(y, X).fit(disp=False, maxiter=200)
    b_c, se_c, p_c = float(res.params[feat]), float(res.bse[feat]), float(res.pvalues[feat])
    b_i, se_i, p_i = float(res.params["interact"]), float(res.bse["interact"]), float(res.pvalues["interact"])
    cov_ci = float(res.cov_params().loc[feat, "interact"])
    b_tx = b_c + b_i
    se_tx = float(np.sqrt(se_c**2 + se_i**2 + 2.0 * cov_ci))
    p_tx = float(2.0 * stats.norm.sf(abs(b_tx / se_tx)))
    n_ev = min(int(y.sum()), int((1 - y).sum()))
    n_pred = len(X_cols)
    return {
        "section": "Interaction_Model",
        "model": model_lbl,
        "subset": subset_lbl,
        "feature": feat,
        "adjust_cols": "+".join(adj_cols) if adj_cols else "None",
        "n_total": int(len(d)),
        "n_tx": int(d[tx_col].sum()),
        "n_ctrl": int((d[tx_col] == 0).sum()),
        "n_non_pCR": int(y.sum()),
        "n_pCR": int((1 - y).sum()),
        "epv": round(n_ev / max(n_pred, 1), 2),
        "AUC": np.nan, "AUC_CI95_lo": np.nan, "AUC_CI95_hi": np.nan, "mwu_P": np.nan,
        "OR_ctrl": round(float(np.exp(b_c)), 4),
        "P_ctrl": float(p_c),
        "OR_tx": round(float(np.exp(b_tx)), 4),
        "OR_tx_CI_lo": round(float(np.exp(b_tx - 1.96 * se_tx)), 4),
        "OR_tx_CI_hi": round(float(np.exp(b_tx + 1.96 * se_tx)), 4),
        "P_tx": float(p_tx),
        "beta_tx": round(b_tx, 6), "se_tx": round(se_tx, 6),
        "OR_int": round(float(np.exp(b_i)), 4),
        "OR_int_CI_lo": round(float(np.exp(b_i - 1.96 * se_i)), 4),
        "OR_int_CI_hi": round(float(np.exp(b_i + 1.96 * se_i)), 4),
        "P_int": float(p_i),
        "delta_AUC": np.nan, "DeLong_P": np.nan, "LRT_P": np.nan,
        "in_primary12": in_primary12,
        "in_table2_ext": in_table2_ext,
        "notes": notes,
    }


def fixed_effects_meta(r1: Dict, r2: Dict, subset_lbl: str, feat: str) -> Dict:
    b1, se1 = r1["beta_tx"], r1["se_tx"]
    b2, se2 = r2["beta_tx"], r2["se_tx"]
    w1, w2 = 1.0 / (se1 ** 2), 1.0 / (se2 ** 2)
    b_m = (w1 * b1 + w2 * b2) / (w1 + w2)
    se_m = float(np.sqrt(1.0 / (w1 + w2)))
    p_m = float(2.0 * stats.norm.sf(abs(b_m / se_m)))
    Q = w1 * (b1 - b_m) ** 2 + w2 * (b2 - b_m) ** 2
    I2 = max(0.0, (Q - 1.0) / Q * 100.0) if Q > 0 else 0.0
    p_het = float(stats.chi2.sf(Q, df=1))
    return {
        "section": "Fixed_Effects_Meta",
        "model": "Meta_Pembro_plus_Durva",
        "subset": subset_lbl,
        "feature": feat,
        "adjust_cols": "InverseVariance_FE",
        "n_total": int(r1["n_total"] + r2["n_total"]),
        "n_tx": int(r1["n_total"] + r2["n_total"]),
        "n_ctrl": 0,
        "n_non_pCR": int(r1["n_non_pCR"] + r2["n_non_pCR"]),
        "n_pCR": int(r1["n_pCR"] + r2["n_pCR"]),
        "epv": np.nan,
        "AUC": np.nan, "AUC_CI95_lo": np.nan, "AUC_CI95_hi": np.nan, "mwu_P": np.nan,
        "OR_ctrl": np.nan, "P_ctrl": np.nan,
        "OR_tx": round(float(np.exp(b_m)), 4),
        "OR_tx_CI_lo": round(float(np.exp(b_m - 1.96 * se_m)), 4),
        "OR_tx_CI_hi": round(float(np.exp(b_m + 1.96 * se_m)), 4),
        "P_tx": float(p_m),
        "beta_tx": round(float(b_m), 6), "se_tx": round(se_m, 6),
        "OR_int": np.nan, "OR_int_CI_lo": np.nan, "OR_int_CI_hi": np.nan,
        "P_int": np.nan, "delta_AUC": np.nan, "DeLong_P": np.nan, "LRT_P": np.nan,
        "in_primary12": False, "in_table2_ext": False,
        "notes": f"Cochran_Q={Q:.4f}; P_het={p_het:.4f}; I2={I2:.1f}%",
    }


def main() -> None:
    print("=== Module W5-3: Unified ddof=1 + seed=42 Master Pipeline & Complete BH-FDR ===")
    df194, df173, df_all = load_unified_ddof1_ispy2()
    print(f"[Loaded & Exported] Supplementary_Data_ISPY2_PatientLevel.csv (n={len(df_all)}: GSE194040={len(df194)}, GSE173839={len(df173)})")

    rows: List[Dict] = []

    # ------------------------------------------------------------------
    # A. All 10 Individual Arms + Pooled IO + Pooled Chemo Control
    # ------------------------------------------------------------------
    io_pool = df_all[df_all["is_IO"] == 1].copy()
    ctrl_pool = df_all[df_all["is_Chemo_Ctrl"] == 1].copy()
    arm_defs = [
        ("Durvalumab + Olaparib + Paclitaxel", df173[df173["is_IO"] == 1], []),
        ("Paclitaxel + Pembrolizumab", df194[df194["is_IO"] == 1], []),
        ("Pooled_IO (Pembro + Durva/Ola)", io_pool, ["is_Durva"]),
        ("Pooled_Chemo_Ctrl", ctrl_pool, ["is_Durva"]),
        ("Paclitaxel + ABT 888 + Carboplatin", df194[df194["arm"] == "Paclitaxel + ABT 888 + Carboplatin"], []),
        ("Paclitaxel (GSE194040 Ctrl)", df194[df194["arm"] == "Paclitaxel"], []),
        ("Control_Chemo (GSE173839 Ctrl)", df173[df173["is_Chemo_Ctrl"] == 1], []),
        ("Paclitaxel + AMG 386", df194[df194["arm"] == "Paclitaxel + AMG 386"], []),
        ("Paclitaxel + Ganetespib", df194[df194["arm"] == "Paclitaxel + Ganetespib"], []),
        ("Paclitaxel + Ganitumab", df194[df194["arm"] == "Paclitaxel + Ganitumab"], []),
        ("Paclitaxel + MK-2206", df194[df194["arm"] == "Paclitaxel + MK-2206"], []),
        ("Paclitaxel + Neratinib", df194[df194["arm"] == "Paclitaxel + Neratinib"], []),
    ]
    arm_cache = {}
    for arm_lbl, sub, base_adj in arm_defs:
        feats = ["TCF4_Niche_z", "TCF4_z", "TCF7L2_z"]
        if arm_lbl.startswith("Pooled_IO") or arm_lbl.startswith("Durvalumab") or arm_lbl.startswith("Paclitaxel + Pembrolizumab"):
            feats += ["Niche_noTCF4_z", "EMT_Score_z", "CAF_Score_z", "Endothelial_Score_z"]
        for feat in feats:
            if len(sub) >= 15 and sub["non_pCR"].nunique() == 2:
                r_all = fit_single_arm(sub, arm_lbl, "All_HER2neg", feat, base_adj + (["hr"] if base_adj else []))
                rows.append(r_all)
                arm_cache[(arm_lbl, "All_HER2neg", feat)] = r_all
            sub_t = sub[sub["is_TNBC"]]
            if len(sub_t) >= 12 and sub_t["non_pCR"].nunique() == 2:
                r_t = fit_single_arm(sub_t, arm_lbl, "TNBC", feat, base_adj)
                rows.append(r_t)
                arm_cache[(arm_lbl, "TNBC", feat)] = r_t

    # ------------------------------------------------------------------
    # B. Fixed-Effects Meta-Analysis (Pembro + Durva/Olaparib)
    # ------------------------------------------------------------------
    for sub_lbl in ["TNBC", "All_HER2neg"]:
        for feat in ["TCF4_Niche_z", "TCF4_z", "TCF7L2_z"]:
            r_p = arm_cache[("Paclitaxel + Pembrolizumab", sub_lbl, feat)]
            r_d = arm_cache[("Durvalumab + Olaparib + Paclitaxel", sub_lbl, feat)]
            rows.append(fixed_effects_meta(r_p, r_d, sub_lbl, feat))

    # ------------------------------------------------------------------
    # C. Complete Interaction Models (Primary 12 + Extended Table 2)
    # ------------------------------------------------------------------
    prim = df_all[(df_all["is_IO"] == 1) | (df_all["is_Chemo_Ctrl"] == 1)].copy()
    pembro_vs_ctrl = df194[(df194["is_IO"] == 1) | (df194["is_Chemo_Ctrl"] == 1)].copy()
    parpi_vs_ctrl = df194[(df194["is_PARPi_Ctrl"] == 1) | (df194["is_Chemo_Ctrl"] == 1)].copy()

    # C1. Primary 12-test family (Pooled IO vs Chemo Ctrl & Sensitivity vs All Non-IO; TNBC & All_HER2neg; TCF4, TCF4-Niche, TCF7L2)
    for sub_lbl, dsub, adj in [
        ("All_HER2neg", prim, ["is_Durva", "hr"]),
        ("TNBC", prim[prim["is_TNBC"]], ["is_Durva"]),
    ]:
        for feat in ["TCF4_z", "TCF4_Niche_z", "TCF7L2_z"]:
            rows.append(fit_interaction(dsub, "Pooled_IO_Base", sub_lbl, feat, "is_IO", adj, in_primary12=True, in_table2_ext=True))
    for sub_lbl, dsub, adj in [
        ("Sensitivity_All_HER2neg_AllNonIO", df_all, ["is_Durva", "hr"]),
        ("Sensitivity_TNBC_AllNonIO", df_all[df_all["is_TNBC"]], ["is_Durva"]),
    ]:
        for feat in ["TCF4_z", "TCF4_Niche_z", "TCF7L2_z"]:
            rows.append(fit_interaction(dsub, "Pooled_IO_vs_AllNonIO", sub_lbl, feat, "is_IO", adj, in_primary12=True, in_table2_ext=True))

    # C2. Table 2 Multivariable Adjustments (Pooled IO vs Chemo Ctrl)
    for sub_lbl, dsub, adj in [
        ("TNBC", prim[prim["is_TNBC"]], ["is_Durva"]),
        ("All_HER2neg", prim, ["is_Durva", "hr"]),
    ]:
        for feat in ["TCF4_Niche_z", "TCF4_z", "TCF7L2_z"]:
            rows.append(fit_interaction(dsub, "Pooled_IO_adj_M2_CD8", sub_lbl, feat, "is_IO", adj + ["M2_TAM_z", "CD8_T_z"], in_table2_ext=True))
            rows.append(fit_interaction(dsub, "Pooled_IO_adj_MP_PDL1_TIS", sub_lbl, feat, "is_IO", adj + ["mp_bin", "CD274_z", "TIS18_z"], in_table2_ext=True))
            rows.append(fit_interaction(dsub, "Pooled_IO_adj_ALL5", sub_lbl, feat, "is_IO", adj + ["mp_bin", "CD274_z", "TIS18_z", "M2_TAM_z", "CD8_T_z"], in_table2_ext=True))

    # C3. Pure Pembrolizumab (GSE194040 only, 3-tier: Unadjusted, +MP, +MP+M2+CD8)
    for sub_lbl, dsub, adj in [
        ("TNBC", pembro_vs_ctrl[pembro_vs_ctrl["is_TNBC"]], []),
        ("All_HER2neg", pembro_vs_ctrl, ["hr"]),
    ]:
        for feat in ["TCF4_Niche_z", "TCF4_z"]:
            rows.append(fit_interaction(dsub, "Pure_Pembro_Unadj", sub_lbl, feat, "is_IO", adj, in_table2_ext=True))
            rows.append(fit_interaction(dsub, "Pure_Pembro_adj_MP", sub_lbl, feat, "is_IO", adj + ["mp_bin"], in_table2_ext=True))
            rows.append(fit_interaction(dsub, "Pure_Pembro_adj_MP_M2_CD8", sub_lbl, feat, "is_IO", adj + ["mp_bin", "M2_TAM_z", "CD8_T_z"], in_table2_ext=True))

    # C4. PARPi + Platinum Negative Control (ABT-888 + Carboplatin vs Paclitaxel)
    for sub_lbl, dsub, adj in [
        ("TNBC", parpi_vs_ctrl[parpi_vs_ctrl["is_TNBC"]], []),
        ("All_HER2neg", parpi_vs_ctrl, ["hr"]),
    ]:
        for feat in ["TCF4_Niche_z", "TCF4_z"]:
            rows.append(fit_interaction(dsub, "PARPi_Platinum_NegCtrl", sub_lbl, feat, "is_PARPi_Ctrl", adj, in_table2_ext=True))
            rows.append(fit_interaction(dsub, "PARPi_Platinum_NegCtrl_adj_MP", sub_lbl, feat, "is_PARPi_Ctrl", adj + ["mp_bin"], in_table2_ext=True))

    # C5. Competitor Standalone Interactions (Niche_noTCF4, EMT_Score, CAF_Score, Endothelial_Score)
    for sub_lbl, dsub, adj in [
        ("TNBC", prim[prim["is_TNBC"]], ["is_Durva"]),
        ("All_HER2neg", prim, ["is_Durva", "hr"]),
    ]:
        for feat in ["Niche_noTCF4_z", "EMT_Score_z", "CAF_Score_z", "Endothelial_Score_z"]:
            rows.append(fit_interaction(dsub, "Competitor_Standalone_IO", sub_lbl, feat, "is_IO", adj, in_table2_ext=True))

    # ------------------------------------------------------------------
    # D. DeLong Comparisons & 5-Fold OOF-CV Incremental Models (ddof=1, seed=42)
    # ------------------------------------------------------------------
    for sub_lbl, dsub in [("TNBC", io_pool[io_pool["is_TNBC"]]), ("All_HER2neg", io_pool)]:
        y = dsub["non_pCR"].astype(int).values
        for comp in ["TCF4_z", "TCF7L2_z", "Niche_noTCF4_z", "EMT_Score_z", "CAF_Score_z", "Endothelial_Score_z"]:
            a1, a2, diff, dp = delong_roc_test(y, dsub["TCF4_Niche_z"].values, dsub[comp].values)
            rho, _ = stats.spearmanr(dsub["TCF4_Niche_z"], dsub[comp])
            rows.append({
                "section": "DeLong_Comparison",
                "model": f"TCF4_Niche_vs_{comp}",
                "subset": sub_lbl,
                "feature": "TCF4_Niche_z",
                "adjust_cols": comp,
                "n_total": len(dsub), "n_tx": len(dsub), "n_ctrl": 0,
                "n_non_pCR": int(y.sum()), "n_pCR": int((1 - y).sum()), "epv": np.nan,
                "AUC": round(a1, 4), "AUC_CI95_lo": round(a2, 4), "AUC_CI95_hi": np.nan, "mwu_P": np.nan,
                "OR_ctrl": np.nan, "P_ctrl": np.nan, "OR_tx": np.nan, "OR_tx_CI_lo": np.nan, "OR_tx_CI_hi": np.nan,
                "P_tx": np.nan, "beta_tx": np.nan, "se_tx": np.nan,
                "OR_int": np.nan, "OR_int_CI_lo": np.nan, "OR_int_CI_hi": np.nan, "P_int": np.nan,
                "delta_AUC": round(diff, 4), "DeLong_P": float(dp), "LRT_P": np.nan,
                "in_primary12": False, "in_table2_ext": False,
                "notes": f"comp_AUC={a2:.4f}; spearman_rho={rho:.4f}",
            })
        # OOF-CV Incremental Benchmark (MP+TIS18+PDL1 [+hr] + TCF4_Niche vs Base)
        base_f = ["mp_bin", "TIS18_z", "CD274_z"] + (["hr"] if sub_lbl == "All_HER2neg" else [])
        auc_b, oof_b = cv_oof_auc(dsub, "non_pCR", base_f, n_splits=5, seed=SEED)
        auc_p, oof_p = cv_oof_auc(dsub, "non_pCR", base_f + ["TCF4_Niche_z"], n_splits=5, seed=SEED)
        _, _, diff_cv, dp_cv = delong_roc_test(y, oof_p, oof_b)
        or_n, lo_n, hi_n, wp_n, lrt_s, lrt_p = lrt_add_feature(dsub, "non_pCR", base_f, "TCF4_Niche_z")
        rows.append({
            "section": "OOF_CV_Incremental",
            "model": "OOF5_MP_TIS18_PDL1_plus_Niche_vs_Base",
            "subset": sub_lbl,
            "feature": "TCF4_Niche_z",
            "adjust_cols": "+".join(base_f),
            "n_total": len(dsub), "n_tx": len(dsub), "n_ctrl": 0,
            "n_non_pCR": int(y.sum()), "n_pCR": int((1 - y).sum()),
            "epv": round(min(int(y.sum()), int((1 - y).sum())) / (len(base_f) + 1), 2),
            "AUC": round(auc_p, 4), "AUC_CI95_lo": round(auc_b, 4), "AUC_CI95_hi": np.nan, "mwu_P": np.nan,
            "OR_ctrl": np.nan, "P_ctrl": np.nan,
            "OR_tx": round(or_n, 4), "OR_tx_CI_lo": round(lo_n, 4), "OR_tx_CI_hi": round(hi_n, 4),
            "P_tx": float(wp_n), "beta_tx": np.nan, "se_tx": np.nan,
            "OR_int": np.nan, "OR_int_CI_lo": np.nan, "OR_int_CI_hi": np.nan, "P_int": np.nan,
            "delta_AUC": round(diff_cv, 4), "DeLong_P": float(dp_cv), "LRT_P": float(lrt_p),
            "in_primary12": False, "in_table2_ext": False,
            "notes": f"base_OOF_AUC={auc_b:.4f}; plus_Niche_OOF_AUC={auc_p:.4f}; LRT_chi2={lrt_s:.4f}",
        })

    # ------------------------------------------------------------------
    # E. GSE173839 Official Biomarkers Head-to-Head (ddof=1, seed=42)
    # ------------------------------------------------------------------
    durva = df173[df173["is_IO"] == 1].copy()
    official_cols = [
        ("TCF4_Niche_z", +1), ("TCF4_z", +1), ("TCF7L2_z", +1),
        ("PARPi7_sig.", -1), ("TIS_sig", -1), ("PDL1", -1),
        ("STAT1_sig", -1), ("TAMsurr_TcClassII_ratio_sig", +1),
        ("Mitotic_sig", -1), ("mp_bin", -1),
    ]
    for sub_lbl, dsub in [("All_HER2neg", durva), ("TNBC", durva[durva["is_TNBC"]])]:
        y = dsub["non_pCR"].astype(int).values
        for col, sign in official_cols:
            sv = sign * dsub[col].astype(float).values
            auc, lo, hi = bootstrap_auc_ci(y, sv, n_boot=2000, seed=SEED)
            _, mp = stats.mannwhitneyu(sv[y == 1], sv[y == 0], alternative="two-sided")
            _, _, diff, dp = delong_roc_test(y, dsub["TCF4_Niche_z"].values, sv)
            if col not in ("TCF4_Niche_z", "TCF4_z", "TCF7L2_z"):
                or_a, lo_a, hi_a, wp_a, _, lrt_p = lrt_add_feature(dsub, "non_pCR", [col], "TCF4_Niche_z")
                rho, _ = stats.spearmanr(dsub["TCF4_Niche_z"], dsub[col])
                nt = f"rho_with_Niche={rho:.4f}"
            else:
                or_a = lo_a = hi_a = wp_a = lrt_p = np.nan
                nt = ""
            rows.append({
                "section": "GSE173839_Official_H2H",
                "model": f"Durva_Official_{col}",
                "subset": sub_lbl,
                "feature": col,
                "adjust_cols": "TCF4_Niche_on_top" if np.isfinite(lrt_p) else "None",
                "n_total": len(dsub), "n_tx": len(dsub), "n_ctrl": 0,
                "n_non_pCR": int(y.sum()), "n_pCR": int((1 - y).sum()), "epv": np.nan,
                "AUC": round(auc, 4), "AUC_CI95_lo": round(lo, 4), "AUC_CI95_hi": round(hi, 4), "mwu_P": float(mp),
                "OR_ctrl": np.nan, "P_ctrl": np.nan,
                "OR_tx": round(or_a, 4) if np.isfinite(or_a) else np.nan,
                "OR_tx_CI_lo": round(lo_a, 4) if np.isfinite(lo_a) else np.nan,
                "OR_tx_CI_hi": round(hi_a, 4) if np.isfinite(hi_a) else np.nan,
                "P_tx": float(wp_a) if np.isfinite(wp_a) else np.nan,
                "beta_tx": np.nan, "se_tx": np.nan,
                "OR_int": np.nan, "OR_int_CI_lo": np.nan, "OR_int_CI_hi": np.nan, "P_int": np.nan,
                "delta_AUC": round(diff, 4), "DeLong_P": float(dp), "LRT_P": float(lrt_p) if np.isfinite(lrt_p) else np.nan,
                "in_primary12": False, "in_table2_ext": False, "notes": nt,
            })
    # Combined Official PARPi7+TIS+PDL1+MP + TCF4_Niche (n=71)
    comb_f = ["PARPi7_sig.", "TIS_sig", "PDL1", "mp_bin"]
    auc_cb, oof_cb = cv_oof_auc(durva, "non_pCR", comb_f, n_splits=5, seed=SEED)
    auc_cp, oof_cp = cv_oof_auc(durva, "non_pCR", comb_f + ["TCF4_Niche_z"], n_splits=5, seed=SEED)
    _, _, d_cb, dp_cb = delong_roc_test(durva["non_pCR"].values, oof_cp, oof_cb)
    or_c4, lo_c4, hi_c4, wp_c4, ls_c4, lrt_c4 = lrt_add_feature(durva, "non_pCR", comb_f, "TCF4_Niche_z")
    rows.append({
        "section": "GSE173839_Official_H2H",
        "model": "Durva_Combined_PARPi7_TIS_PDL1_MP_plus_Niche",
        "subset": "All_HER2neg",
        "feature": "TCF4_Niche_z",
        "adjust_cols": "+".join(comb_f),
        "n_total": len(durva), "n_tx": len(durva), "n_ctrl": 0,
        "n_non_pCR": int(durva["non_pCR"].sum()), "n_pCR": int((1 - durva["non_pCR"]).sum()),
        "epv": round(min(int(durva["non_pCR"].sum()), int((1 - durva["non_pCR"]).sum())) / 5.0, 2),
        "AUC": round(auc_cp, 4), "AUC_CI95_lo": round(auc_cb, 4), "AUC_CI95_hi": np.nan, "mwu_P": np.nan,
        "OR_ctrl": np.nan, "P_ctrl": np.nan,
        "OR_tx": round(or_c4, 4), "OR_tx_CI_lo": round(lo_c4, 4), "OR_tx_CI_hi": round(hi_c4, 4),
        "P_tx": float(wp_c4), "beta_tx": np.nan, "se_tx": np.nan,
        "OR_int": np.nan, "OR_int_CI_lo": np.nan, "OR_int_CI_hi": np.nan, "P_int": np.nan,
        "delta_AUC": round(d_cb, 4), "DeLong_P": float(dp_cb), "LRT_P": float(lrt_c4),
        "in_primary12": False, "in_table2_ext": False,
        "notes": f"base_OOF_AUC={auc_cb:.4f}; plus_Niche_OOF_AUC={auc_cp:.4f}; LRT_chi2={ls_c4:.4f}",
    })

    master = pd.DataFrame(rows)

    # Compute BH-FDR columns directly onto master table for Primary-12 and Extended-Table2
    master["BH_FDR_Primary12"] = np.nan
    m12 = master["in_primary12"] == True
    assert int(m12.sum()) == 12, f"Expected 12 primary interactions, got {int(m12.sum())}"
    master.loc[m12, "BH_FDR_Primary12"] = multipletests(master.loc[m12, "P_int"].values, method="fdr_bh")[1]

    master["BH_FDR_ExtendedTable2"] = np.nan
    mext = master["in_table2_ext"] == True
    n_ext = int(mext.sum())
    master.loc[mext, "BH_FDR_ExtendedTable2"] = multipletests(master.loc[mext, "P_int"].values, method="fdr_bh")[1]

    master.to_csv(PROC_DIR / "w5_unified_ddof1_master_table.csv", index=False)
    print(f"[Saved] w5_unified_ddof1_master_table.csv (rows={len(master)}; Primary12=12, ExtendedTable2={n_ext})")

    # ------------------------------------------------------------------
    # F. Unified BH-FDR Multiplicity Registry (All Families!)
    # ------------------------------------------------------------------
    fdr_rows = []

    # Family 1: Primary 12 I-SPY2 interactions
    for _, r in master[m12].iterrows():
        fdr_rows.append({
            "family": "ISPY2_Primary_Interactions_m12",
            "family_size_m": 12,
            "item": f"{r['subset']} | {r['model']} | {r['feature']}",
            "stat_summary": f"OR_int={r['OR_int']:.2f} [{r['OR_int_CI_lo']:.2f}-{r['OR_int_CI_hi']:.2f}]",
            "raw_P": float(r["P_int"]),
            "BH_FDR_q": float(r["BH_FDR_Primary12"]),
            "pass_q05": bool(r["BH_FDR_Primary12"] < 0.05),
        })

    # Family 2: Extended Table 2 Interactions (m = n_ext)
    for _, r in master[mext].iterrows():
        fdr_rows.append({
            "family": f"ISPY2_Extended_Table2_Interactions_m{n_ext}",
            "family_size_m": n_ext,
            "item": f"{r['subset']} | {r['model']} | {r['feature']}",
            "stat_summary": f"OR_int={r['OR_int']:.2f} [{r['OR_int_CI_lo']:.2f}-{r['OR_int_CI_hi']:.2f}]",
            "raw_P": float(r["P_int"]),
            "BH_FDR_q": float(r["BH_FDR_ExtendedTable2"]),
            "pass_q05": bool(r["BH_FDR_ExtendedTable2"] < 0.05),
        })

    # Family 3: Visium 12-test (4 slides x 3 features) 500-gene Matched Null
    vnull = pd.read_csv(PROC_DIR / "w4_visium_random_gene_null.csv")
    v_items = []
    for _, r in vnull.iterrows():
        sid = r["slide"]
        v_items.append((sid, "Stroma_minus_Cancer", float(r["TCF4_stroma_pctile"]), float(r["TCF4_stroma_emp_P"])))
        v_items.append((sid, "r_M2_TAM", float(r["TCF4_r_M2_pctile"]), float(r["TCF4_r_M2_emp_P"])))
        v_items.append((sid, "r_CAF_EMT", float(r["TCF4_r_CAF_pctile"]), float(r["TCF4_r_CAF_emp_P"])))
    vdf = pd.DataFrame(v_items, columns=["slide", "feature", "pctile", "emp_P"])
    vdf["q_all12"] = multipletests(vdf["emp_P"].values, method="fdr_bh")[1]
    vdf["q_feat4"] = np.nan
    for ft, grp in vdf.groupby("feature"):
        vdf.loc[grp.index, "q_feat4"] = multipletests(grp["emp_P"].values, method="fdr_bh")[1]
    for _, r in vdf.iterrows():
        fdr_rows.append({
            "family": "Visium_RandomGeneNull_All12",
            "family_size_m": 12,
            "item": f"{r['slide']} | {r['feature']}",
            "stat_summary": f"pctile={r['pctile']:.1f}%; q_feat4={r['q_feat4']:.4f}",
            "raw_P": float(r["emp_P"]),
            "BH_FDR_q": float(r["q_all12"]),
            "pass_q05": bool(r["q_all12"] < 0.05),
        })

    # Family 4: GSE246613 CLR ROC (Tumors_35 & UniquePatients_34) + Paired Base->RTPD1
    clr_roc = pd.read_csv(PROC_DIR / "w4_gse246613_clr_compositional_roc.csv")
    for _, r in clr_roc.iterrows():
        fdr_rows.append({
            "family": f"GSE246613_CLR_ROC_{r['scope']}_{r['timepoint']}_m7",
            "family_size_m": 7,
            "item": f"{r['scope']} | {r['timepoint']} | {r['feature']}",
            "stat_summary": f"AUC={r['AUC_NR']:.3f} [{r['CI95_lo']:.3f}-{r['CI95_hi']:.3f}]",
            "raw_P": float(r["mwu_P"]),
            "BH_FDR_q": float(r["BH_FDR_tp"]),
            "pass_q05": bool(r["BH_FDR_tp"] < 0.05),
        })
    clr_pair = pd.read_csv(PROC_DIR / "w4_gse246613_clr_paired_and_dedup34.csv")
    for (sc, grp), gdf in clr_pair.groupby(["scope", "group"]):
        q_brt = multipletests(gdf["P_B_RT"].values, method="fdr_bh")[1]
        for idx_i, (_, r) in enumerate(gdf.iterrows()):
            fdr_rows.append({
                "family": f"GSE246613_Paired_B_to_RT_{sc}_{grp}_m7",
                "family_size_m": 7,
                "item": f"{sc} | {grp} | {r['feature']} (n={int(r['n_B_RT'])})",
                "stat_summary": f"med: {r['med_Base']:.3f}->{r['med_PD1']:.3f}->{r['med_RTPD1']:.3f}",
                "raw_P": float(r["P_B_RT"]),
                "BH_FDR_q": float(q_brt[idx_i]),
                "pass_q05": bool(q_brt[idx_i] < 0.05),
            })

    fdr_df = pd.DataFrame(fdr_rows)
    fdr_df.to_csv(PROC_DIR / "w5_unified_fdr_families.csv", index=False)
    print(f"[Saved] w5_unified_fdr_families.csv (rows={len(fdr_df)})")

    # ------------------------------------------------------------------
    # Print Clean Authoritative Summary for Manuscript Verification
    # ------------------------------------------------------------------
    print("\n================ AUTHORITATIVE UNIFIED ddof=1 + seed=42 SUMMARY ================")
    print("\n[1] Single-Arm & Pooled IO TNBC (TCF4-Niche & TCF4 & TCF7L2):")
    s1 = master[(master["section"].isin(["Single_or_Pooled_Arm", "Fixed_Effects_Meta"])) & (master["subset"] == "TNBC") & (master["feature"].isin(["TCF4_Niche_z", "TCF4_z", "TCF7L2_z"]))]
    print(s1[["section", "model", "feature", "n_total", "AUC", "AUC_CI95_lo", "AUC_CI95_hi", "mwu_P", "OR_tx", "OR_tx_CI_lo", "OR_tx_CI_hi", "P_tx", "notes"]].to_string(index=False))

    print("\n[2] Single-Arm & Pooled IO All_HER2neg (Key Arms):")
    s2 = master[(master["section"].isin(["Single_or_Pooled_Arm", "Fixed_Effects_Meta"])) & (master["subset"] == "All_HER2neg") & (master["model"].isin(["Durvalumab + Olaparib + Paclitaxel", "Paclitaxel + Pembrolizumab", "Pooled_IO (Pembro + Durva/Ola)", "Meta_Pembro_plus_Durva", "Paclitaxel + ABT 888 + Carboplatin", "Pooled_Chemo_Ctrl"])) & (master["feature"].isin(["TCF4_Niche_z", "TCF4_z", "TCF7L2_z"]))]
    print(s2[["section", "model", "feature", "n_total", "AUC", "AUC_CI95_lo", "AUC_CI95_hi", "mwu_P", "OR_tx", "OR_tx_CI_lo", "OR_tx_CI_hi", "P_tx", "notes"]].to_string(index=False))

    print(f"\n[3] All Extended Table 2 Interaction Models (m={n_ext}; Primary12=12):")
    s3 = master[mext][["subset", "model", "feature", "n_total", "epv", "OR_ctrl", "OR_tx", "OR_int", "OR_int_CI_lo", "OR_int_CI_hi", "P_int", "BH_FDR_Primary12", "BH_FDR_ExtendedTable2"]]
    print(s3.to_string(index=False))

    print("\n[4] DeLong & 5-Fold OOF-CV Incremental Benchmarks (ddof=1, seed=42):")
    s4 = master[master["section"].isin(["DeLong_Comparison", "OOF_CV_Incremental"])][["section", "subset", "model", "AUC", "AUC_CI95_lo", "delta_AUC", "DeLong_P", "OR_tx", "LRT_P", "epv", "notes"]]
    print(s4.to_string(index=False))

    print("\n[5] GSE173839 Official Benchmarks Head-to-Head (All_HER2neg n=71):")
    s5 = master[(master["section"] == "GSE173839_Official_H2H") & (master["subset"] == "All_HER2neg")][["feature", "AUC", "AUC_CI95_lo", "AUC_CI95_hi", "mwu_P", "delta_AUC", "DeLong_P", "OR_tx", "LRT_P", "notes"]]
    print(s5.to_string(index=False))

    print("\n[6] Visium 12-Test 500-Gene Matched Null BH-FDR (All12 & Per-Feature4):")
    print(vdf.to_string(index=False))
    for ft, grp in vdf.groupby("feature"):
        print(f"  Visium null [{ft}]: pass q_all12<0.05 = {(grp['q_all12']<0.05).sum()}/4 | pass q_feat4<0.05 = {(grp['q_feat4']<0.05).sum()}/4")

    print("\n[7] GSE246613 Paired Base->RTPD1 BH-FDR (Tumors_35 NR & R2):")
    print(fdr_df[fdr_df["family"].isin(["GSE246613_Paired_B_to_RT_Tumors_35_NR_m7", "GSE246613_Paired_B_to_RT_Tumors_35_R2_m7"])].to_string(index=False))

    print("\n=== Module W5-3 Complete ===")


if __name__ == "__main__":
    main()
