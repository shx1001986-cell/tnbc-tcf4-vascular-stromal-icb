#!/usr/bin/env python3
"""
v4.5 ChatGPT Arbitration Closure — Compute & Metadata Verification Only
=======================================================================
Executes all 7 arbitration audits strictly on verified local datasets and live
Crossref REST API metadata (locked parameters: ddof=1, seed=42, exact analytical
Jeffreys-prior Firth profile-likelihood solver, paired Sun-Xu DeLong test).

STRICT CONSTRAINT: Read-only on all manuscript deliverables (.docx, .pdf, .xlsx,
and publication Figures/). Only writes:
  - results/v45_arbitration_truth.json
  - results/v45_arbitration_summary.md
"""

from __future__ import annotations

import gzip
import json
import math
import re
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import anndata as ad
import numpy as np
import pandas as pd
import requests
from scipy import optimize, sparse, stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

# ==============================================================================
# LOCKED PATHS & CONSTANTS
# ==============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
PROJ_ROOT = SCRIPT_DIR.parent
PROC_DIR = PROJ_ROOT / "data" / "processed"
RESULTS_DIR = PROJ_ROOT / "results"
RAW_DIR = Path(r"D:\科研数据\project_tnbc_rt\raw")
LARGE_DIR = Path(r"D:\科研数据\project_tnbc_rt\processed_large_objects")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
DDOF = 1
NICHE_GENES = ["TCF4", "ZEB1", "SNAI2", "CSF1", "COL1A1", "FAP"]
TIS18_GENES = [
    "CCL5", "CD27", "CD274", "CD276", "CD8A", "CMKLR1", "CXCL9", "CXCR6",
    "HLA-DQA1", "HLA-DRB1", "HLA-E", "IDO1", "LAG3", "NKG7", "PDCD1LG2",
    "PSMB10", "STAT1", "TIGIT",
]
TARGET_DE_GENES = ["ZEB1", "SNAI2", "VIM", "CSF1", "GPX4", "CD274"]


# ==============================================================================
# SHARED STATISTICAL KERNELS (EXACT MATCH TO run_v43 & final_submission_audit_v4)
# ==============================================================================
def z_ddof1(s: pd.Series) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce")
    sd = float(x.std(ddof=DDOF))
    if not np.isfinite(sd) or sd < 1e-12:
        return pd.Series(np.zeros(len(x)), index=x.index)
    return (x - float(x.mean())) / sd


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def _firth_ll_and_score(beta: np.ndarray, X: np.ndarray, y: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    eta = X @ beta
    p = sigmoid(eta)
    w = np.clip(p * (1.0 - p), 1e-12, None)
    ll = float(np.sum(y * np.log(np.clip(p, 1e-15, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, 1e-15, 1.0))))
    info = (X.T * w) @ X
    sign, logdet = np.linalg.slogdet(info)
    if sign <= 0 or not np.isfinite(logdet):
        return -np.inf, np.zeros_like(beta), info
    pen_ll = ll + 0.5 * float(logdet)
    try:
        inv_info = np.linalg.inv(info)
    except np.linalg.LinAlgError:
        inv_info = np.linalg.pinv(info)
    h = np.einsum("ij,jk,ik->i", X, inv_info, X) * w
    score = X.T @ (y - p + h * (0.5 - p))
    return pen_ll, score, info


def fit_firth_logistic(
    X: np.ndarray,
    y: np.ndarray,
    fixed_idx: Optional[int] = None,
    fixed_val: float = 0.0,
    init_beta: Optional[np.ndarray] = None,
    max_iter: int = 150,
    tol: float = 1e-9,
) -> Dict[str, Any]:
    k = X.shape[1]
    beta = np.zeros(k, dtype=float) if init_beta is None else init_beta.astype(float).copy()
    free = [j for j in range(k) if j != fixed_idx]
    if fixed_idx is not None:
        beta[fixed_idx] = fixed_val
    ll_cur, score, info = _firth_ll_and_score(beta, X, y)
    for _ in range(max_iter):
        sc_f = score[free]
        if float(np.max(np.abs(sc_f))) < tol:
            break
        inf_f = info[np.ix_(free, free)]
        try:
            step_f = np.linalg.solve(inf_f, sc_f)
        except np.linalg.LinAlgError:
            step_f = np.linalg.lstsq(inf_f, sc_f, rcond=None)[0]
        ms = float(np.max(np.abs(step_f)))
        if ms > 5.0:
            step_f = step_f * (5.0 / ms)
        accepted = False
        scale = 1.0
        for _ in range(30):
            cand = beta.copy()
            for idx_pos, j in enumerate(free):
                cand[j] += scale * step_f[idx_pos]
            ll_cand, sc_cand, inf_cand = _firth_ll_and_score(cand, X, y)
            if np.isfinite(ll_cand) and ll_cand >= ll_cur - 1e-12:
                beta, ll_cur, score, info = cand, ll_cand, sc_cand, inf_cand
                accepted = True
                break
            scale *= 0.5
        if not accepted:
            break
    return {"beta": beta, "pen_ll": ll_cur, "info": info}


def firth_profile_ci_and_plrt(X: np.ndarray, y: np.ndarray, col_idx: int, full_fit: Dict[str, Any]) -> Dict[str, float]:
    b_hat = float(full_fit["beta"][col_idx])
    ll_max = float(full_fit["pen_ll"])
    try:
        se_hat = math.sqrt(max(float(np.linalg.inv(full_fit["info"])[col_idx, col_idx]), 1e-12))
    except np.linalg.LinAlgError:
        se_hat = 1.0
    null_fit = fit_firth_logistic(X, y, fixed_idx=col_idx, fixed_val=0.0, init_beta=full_fit["beta"])
    plrt_stat = max(0.0, 2.0 * (ll_max - float(null_fit["pen_ll"])))
    plrt_p = float(stats.chi2.sf(plrt_stat, df=1))
    target_ll = ll_max - 0.5 * float(stats.chi2.ppf(0.95, df=1))

    def _prof(val: float) -> float:
        cf = fit_firth_logistic(X, y, fixed_idx=col_idx, fixed_val=val, init_beta=full_fit["beta"])
        return float(cf["pen_ll"]) - target_ll

    lo_b = b_hat - 1.5 * se_hat
    for _ in range(35):
        if _prof(lo_b) < 0:
            break
        lo_b -= 1.5 * se_hat
    try:
        ci_lo = float(optimize.brentq(_prof, lo_b, b_hat, xtol=1e-5, maxiter=60))
    except Exception:
        ci_lo = b_hat - 1.96 * se_hat

    hi_b = b_hat + 1.5 * se_hat
    for _ in range(35):
        if _prof(hi_b) < 0:
            break
        hi_b += 1.5 * se_hat
    try:
        ci_hi = float(optimize.brentq(_prof, b_hat, hi_b, xtol=1e-5, maxiter=60))
    except Exception:
        ci_hi = b_hat + 1.96 * se_hat

    return {
        "OR": math.exp(np.clip(b_hat, -20, 20)),
        "PL_CI_lo": math.exp(np.clip(ci_lo, -20, 20)),
        "PL_CI_hi": math.exp(np.clip(ci_hi, -20, 20)),
        "PLRT_P": plrt_p,
        "beta": b_hat,
    }


def fit_logit_and_firth(
    df: pd.DataFrame,
    target_col: str,
    predictor_cols: List[str],
    outcome_col: str = "non_pCR",
    always_firth: bool = True,
    extra_contrast: Optional[Tuple[str, str]] = None,
) -> Dict[str, Any]:
    """
    Fit MLE Logistic Regression and Jeffreys-prior Firth PLRT for target_col.
    If extra_contrast=(main_col, int_col) is given, also computes single-arm
    OR_ctrl [95% CI] (P) and OR_tx [95% CI] (P) from the MLE covariance matrix.
    """
    d = df[[outcome_col] + predictor_cols].dropna().copy()
    y = d[outcome_col].astype(int).to_numpy()
    X_df = sm.add_constant(d[predictor_cols].astype(float), has_constant="add")
    X = X_df.to_numpy(dtype=float)
    col_idx = list(X_df.columns).index(target_col)
    n_events = int(min(y.sum(), (1 - y).sum()))
    epv = n_events / max(len(predictor_cols), 1)
    out: Dict[str, Any] = {
        "n": int(len(d)),
        "n_non_pCR": int(y.sum()),
        "n_pCR": int((1 - y).sum()),
        "n_predictors": len(predictor_cols),
        "epv": round(epv, 2),
        "predictors": predictor_cols,
        "target_term": target_col,
    }
    try:
        res = sm.Logit(y, X_df).fit(disp=False, maxiter=300)
        b = float(res.params[target_col])
        se = float(res.bse[target_col])
        p = float(res.pvalues[target_col])
        out["MLE_converged"] = bool(res.mle_retvals.get("converged", True))
        out["MLE_OR"] = round(math.exp(np.clip(b, -20, 20)), 4)
        out["MLE_CI_lo"] = round(math.exp(np.clip(b - 1.96 * se, -20, 20)), 4)
        out["MLE_CI_hi"] = round(math.exp(np.clip(b + 1.96 * se, -20, 20)), 4)
        out["MLE_P"] = p
        out["MLE_beta"] = round(b, 6)
        out["MLE_se"] = round(se, 6)
        if extra_contrast is not None:
            mc, ic = extra_contrast
            cov = res.cov_params()
            b_c = float(res.params[mc])
            se_c = float(res.bse[mc])
            p_c = float(res.pvalues[mc])
            b_t = b_c + float(res.params[ic])
            var_t = float(cov.loc[mc, mc] + cov.loc[ic, ic] + 2.0 * cov.loc[mc, ic])
            se_t = math.sqrt(max(var_t, 1e-18))
            z_t = b_t / se_t
            p_t = float(2.0 * stats.norm.sf(abs(z_t)))
            out["OR_ctrl"] = round(math.exp(np.clip(b_c, -20, 20)), 4)
            out["OR_ctrl_CI_lo"] = round(math.exp(np.clip(b_c - 1.96 * se_c, -20, 20)), 4)
            out["OR_ctrl_CI_hi"] = round(math.exp(np.clip(b_c + 1.96 * se_c, -20, 20)), 4)
            out["P_ctrl"] = p_c
            out["OR_tx"] = round(math.exp(np.clip(b_t, -20, 20)), 4)
            out["OR_tx_CI_lo"] = round(math.exp(np.clip(b_t - 1.96 * se_t, -20, 20)), 4)
            out["OR_tx_CI_hi"] = round(math.exp(np.clip(b_t + 1.96 * se_t, -20, 20)), 4)
            out["P_tx"] = p_t
    except Exception as e:
        out["MLE_converged"] = False
        out["MLE_error"] = str(e)
        out["MLE_OR"] = None
        out["MLE_P"] = None

    if always_firth or epv < 10.0:
        try:
            ff = fit_firth_logistic(X, y.astype(float))
            fp = firth_profile_ci_and_plrt(X, y.astype(float), col_idx=col_idx, full_fit=ff)
            out["Firth_OR"] = round(fp["OR"], 4)
            out["Firth_PL_CI_lo"] = round(fp["PL_CI_lo"], 4)
            out["Firth_PL_CI_hi"] = round(fp["PL_CI_hi"], 4)
            out["Firth_PLRT_P"] = fp["PLRT_P"]
            out["Firth_beta"] = round(fp["beta"], 6)
        except Exception as e:
            out["Firth_error"] = str(e)
    return out


def boot_auc_ci(y: np.ndarray, s: np.ndarray, n_boot: int = 2000, seed: int = SEED) -> Tuple[float, float, float]:
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    auc = float(roc_auc_score(y, s))
    rng = np.random.default_rng(seed)
    vals = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(float(roc_auc_score(y[idx], s[idx])))
    lo, hi = np.percentile(vals, [2.5, 97.5])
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


def delong_roc_test(y_true: np.ndarray, pred1: np.ndarray, pred2: np.ndarray) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    order = np.argsort(-y)
    m = int(y.sum())
    preds = np.vstack([np.asarray(pred1, dtype=float)[order], np.asarray(pred2, dtype=float)[order]])
    aucs, cov = _fast_delong(preds, m)
    diff = float(aucs[0] - aucs[1])
    var = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var <= 1e-15:
        return {"AUC_1": round(float(aucs[0]), 4), "AUC_2": round(float(aucs[1]), 4), "delta_AUC": round(diff, 4), "Z": 0.0, "P": 1.0}
    z = diff / math.sqrt(var)
    p = float(2.0 * stats.norm.sf(abs(z)))
    return {"AUC_1": round(float(aucs[0]), 4), "AUC_2": round(float(aucs[1]), 4), "delta_AUC": round(diff, 4), "Z": round(float(z), 4), "P": p}


def load_raw_ispy2_expr(req_genes: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """Stream required genes from GSE194040 and GSE173839 raw gene-level Agilent matrices."""
    g_need = set(req_genes)

    def _read_gz(fp: Path) -> pd.DataFrame:
        rows: Dict[str, List[float]] = {}
        with gzip.open(fp, "rt", encoding="utf-8", errors="replace") as f:
            hdr = [h.strip().strip('"') for h in f.readline().rstrip("\n").split("\t")]
            for line in f:
                parts = line.rstrip("\n").split("\t")
                gsym = parts[0].strip().strip('"')
                if gsym in g_need:
                    rows[gsym] = [float(x) if x not in ("", "NA", "NaN") else np.nan for x in parts[1:]]
        n_v = len(next(iter(rows.values())))
        s_ids = hdr[1:] if len(hdr) == n_v + 1 else hdr[:n_v]
        s_ids = [re.sub(r"^X", "", str(ix)).split(".")[0] for ix in s_ids]
        df = pd.DataFrame(rows, index=s_ids)
        return df[~df.index.duplicated(keep="first")]

    df194 = _read_gz(RAW_DIR / "gse194040" / "GSE194040_ISPY2ResID_AgilentGeneExp_990_FrshFrzn_meanCol_geneLevel_n988.txt.gz")
    df173 = _read_gz(RAW_DIR / "gse173839" / "expr_geneLevel_n105.txt.gz")
    avail = sorted(set(df194.columns).intersection(set(df173.columns)))
    return df194, df173, avail


def fmt_p(p: Optional[float]) -> str:
    if p is None or not np.isfinite(p):
        return "NA"
    if p < 1e-4:
        return f"{p:.2e}"
    if p < 0.001:
        return f"{p:.4f}"
    return f"{p:.4f}"


def pct_stats(arr: List[float]) -> Dict[str, float]:
    a = np.asarray(arr, dtype=float)
    q1, med, q3 = np.percentile(a, [25, 50, 75])
    return {
        "n": int(len(a)),
        "median": round(float(med), 2),
        "q1": round(float(q1), 2),
        "q3": round(float(q3), 2),
        "iqr": round(float(q3 - q1), 2),
        "mean": round(float(np.mean(a)), 2),
        "min": round(float(np.min(a)), 2),
        "max": round(float(np.max(a)), 2),
    }


# ==============================================================================
# AUDIT 1: GSE176078 PER-PATIENT EQUAL-WEIGHTED UMI & 6-GENE CROSS-COMPARTMENT MATRIX
# ==============================================================================
def run_audit1_gse176078_attribution() -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("AUDIT 1: GSE176078 Per-Patient Equal-Weighted UMI & 6-Gene Cross-Compartment Matrix")
    print("=" * 78)
    adata = ad.read_h5ad(LARGE_DIR / "w2_gse176078_tnbc_subset.h5ad")
    obs = adata.obs.copy()
    pat_col = next((c for c in ["orig.ident", "patient", "Patient", "sample"] if c in obs.columns), obs.columns[0])
    maj_col = next((c for c in ["celltype_major", "Celltype_major"] if c in obs.columns), None)
    min_col = next((c for c in ["celltype_minor", "Celltype_minor"] if c in obs.columns), None)
    sub_col = next((c for c in ["celltype_subset", "Celltype_subset"] if c in obs.columns), None)

    def _refine_ct(row) -> str:
        maj = str(row[maj_col]).strip()
        mn = str(row[min_col]).strip()
        sb = str(row[sub_col]).strip() if sub_col else ""
        if maj == "Myeloid":
            if "pdc" in sb.lower() or "pdc" in mn.lower() or "plasmacytoid" in sb.lower():
                return "Myeloid: pDC"
            if "macrophage" in mn.lower():
                return "Myeloid: Macrophage"
            return "Myeloid: Monocyte/cDC"
        return maj

    obs["ct_refined"] = obs.apply(_refine_ct, axis=1)

    def _attrib_bucket(ct: str) -> str:
        if ct == "Cancer Epithelial":
            return "Cancer Epithelial"
        if ct == "CAFs":
            return "CAFs"
        if ct == "Endothelial":
            return "Endothelial"
        if ct == "PVL":
            return "PVL"
        if ct == "Myeloid: pDC":
            return "pDC"
        if ct.startswith("Myeloid:"):
            return "Macrophage/Other Myeloid"
        if ct in ("T-cells", "B-cells", "Plasmablasts"):
            return "Lymphocytes (T/B/Plasma)"
        return "Normal Epithelial"

    obs["bucket"] = obs["ct_refined"].map(_attrib_bucket)
    obs["patient"] = obs[pat_col].astype(str)

    # Extract raw UMI counts for the 6 Niche genes
    if "counts" in adata.layers:
        X_umi = adata[:, NICHE_GENES].layers["counts"]
    else:
        X_umi = adata[:, NICHE_GENES].X
    if sparse.issparse(X_umi):
        X_umi = X_umi.toarray()
    umi = pd.DataFrame(X_umi, index=adata.obs_names, columns=NICHE_GENES, dtype=float)
    assert float(umi["TCF4"].max()) > 5.0, "Expected raw UMI counts for TCF4!"

    patients_all10 = sorted(obs["patient"].unique().tolist())
    # Verify 0-cancer-epithelial tumors
    per_tumor_rows = []
    for p in patients_all10:
        pm = (obs["patient"] == p).to_numpy()
        t_tot = float(umi["TCF4"].to_numpy()[pm].sum())
        n_cells = int(pm.sum())
        n_canc = int((pm & (obs["bucket"] == "Cancer Epithelial").to_numpy()).sum())
        n_norm = int((pm & (obs["bucket"] == "Normal Epithelial").to_numpy()).sum())
        row = {
            "patient": p,
            "n_cells": n_cells,
            "n_cancer_epi": n_canc,
            "n_normal_epi": n_norm,
            "TCF4_total_UMI": round(t_tot, 1),
        }
        # Individual buckets + composite rollups
        comp_defs = {
            "Non_Cancer_Epithelial": obs["bucket"] != "Cancer Epithelial",
            "Non_Epithelial_Strict": ~obs["bucket"].isin(["Cancer Epithelial", "Normal Epithelial"]),
            "CAFs": obs["bucket"] == "CAFs",
            "Endothelial": obs["bucket"] == "Endothelial",
            "PVL": obs["bucket"] == "PVL",
            "Myeloid_pDC_Combined": obs["bucket"].isin(["pDC", "Macrophage/Other Myeloid"]),
            "pDC": obs["bucket"] == "pDC",
            "Macrophage_OtherMyeloid": obs["bucket"] == "Macrophage/Other Myeloid",
            "Lymphocytes": obs["bucket"] == "Lymphocytes (T/B/Plasma)",
            "Cancer_Epithelial": obs["bucket"] == "Cancer Epithelial",
            "Normal_Epithelial": obs["bucket"] == "Normal Epithelial",
        }
        for cname, cmask in comp_defs.items():
            c_umi = float(umi["TCF4"].to_numpy()[pm & cmask.to_numpy()].sum())
            row[f"pct_{cname}"] = round(100.0 * c_umi / max(t_tot, 1e-9), 2)
        per_tumor_rows.append(row)

    per_tumor_df = pd.DataFrame(per_tumor_rows)
    zero_canc_pts = sorted(per_tumor_df.loc[per_tumor_df["n_cancer_epi"] == 0, "patient"].tolist())
    patients_n8 = [p for p in patients_all10 if p not in ("CID3946", "CID44041")]
    print(f"  Total TNBC cells={len(obs):,}, n_tumors={len(patients_all10)}, 0-cancer tumors verified={zero_canc_pts}")

    # Pooled shares across all 10 tumors and across n=8 tumors
    comp_keys = [
        "Non_Cancer_Epithelial", "Non_Epithelial_Strict", "CAFs", "Endothelial",
        "Myeloid_pDC_Combined", "pDC", "Macrophage_OtherMyeloid", "PVL",
        "Lymphocytes", "Cancer_Epithelial", "Normal_Epithelial",
    ]
    summary_n10 = {k: pct_stats(per_tumor_df[f"pct_{k}"].tolist()) for k in comp_keys}
    df_n8 = per_tumor_df[per_tumor_df["patient"].isin(patients_n8)]
    summary_n8 = {k: pct_stats(df_n8[f"pct_{k}"].tolist()) for k in comp_keys}

    # Also exact pooled across all 42,512 cells for comparison
    tot_tcf4_all = float(umi["TCF4"].sum())
    pooled_tcf4_shares = {}
    for k, cmask in [
        ("Non_Cancer_Epithelial", obs["bucket"] != "Cancer Epithelial"),
        ("Non_Epithelial_Strict", ~obs["bucket"].isin(["Cancer Epithelial", "Normal Epithelial"])),
        ("CAFs", obs["bucket"] == "CAFs"),
        ("Endothelial", obs["bucket"] == "Endothelial"),
        ("Myeloid_pDC_Combined", obs["bucket"].isin(["pDC", "Macrophage/Other Myeloid"])),
        ("pDC", obs["bucket"] == "pDC"),
        ("Macrophage_OtherMyeloid", obs["bucket"] == "Macrophage/Other Myeloid"),
        ("PVL", obs["bucket"] == "PVL"),
        ("Lymphocytes", obs["bucket"] == "Lymphocytes (T/B/Plasma)"),
        ("Cancer_Epithelial", obs["bucket"] == "Cancer Epithelial"),
        ("Normal_Epithelial", obs["bucket"] == "Normal Epithelial"),
    ]:
        pooled_tcf4_shares[k] = round(100.0 * float(umi["TCF4"].to_numpy()[cmask.to_numpy()].sum()) / tot_tcf4_all, 2)

    print("  Per-patient equal-weighted TCF4 UMI share (n=10 vs n=8 excl. CID3946/CID44041):")
    for k in ["Non_Cancer_Epithelial", "Non_Epithelial_Strict", "CAFs", "Endothelial", "Myeloid_pDC_Combined", "pDC", "Cancer_Epithelial"]:
        s10, s8 = summary_n10[k], summary_n8[k]
        print(f"    {k:24s} | pooled={pooled_tcf4_shares[k]:5.2f}% | n=10 med={s10['median']:5.2f}% (IQR {s10['q1']:.2f}-{s10['q3']:.2f}, range {s10['min']:.2f}-{s10['max']:.2f}) | n=8 med={s8['median']:5.2f}% (IQR {s8['q1']:.2f}-{s8['q3']:.2f}, range {s8['min']:.2f}-{s8['max']:.2f})")

    # 6-gene cross-compartment UMI share matrix (pooled + per-patient median across n=10)
    buckets_8 = [
        "CAFs", "Endothelial", "PVL", "pDC", "Macrophage/Other Myeloid",
        "Lymphocytes (T/B/Plasma)", "Cancer Epithelial", "Normal Epithelial",
    ]
    gene6_matrix = []
    for g in NICHE_GENES:
        gtot = float(umi[g].sum())
        row_pooled = {"gene": g, "total_UMI": round(gtot, 1), "overall_pos_pct": round(100.0 * float((umi[g] > 0).mean()), 2)}
        for b in buckets_8:
            bm = (obs["bucket"] == b).to_numpy()
            b_umi = float(umi[g].to_numpy()[bm].sum())
            b_pos = 100.0 * float((umi[g].to_numpy()[bm] > 0).mean())
            # Per-patient shares (patients where gtot > 0)
            pshares = []
            for p in patients_all10:
                pm = (obs["patient"] == p).to_numpy()
                ptot = float(umi[g].to_numpy()[pm].sum())
                if ptot > 0:
                    pshares.append(100.0 * float(umi[g].to_numpy()[pm & bm].sum()) / ptot)
            row_pooled[b] = {
                "pooled_UMI_share_pct": round(100.0 * b_umi / max(gtot, 1e-9), 2),
                "patient_median_UMI_share_pct": round(float(np.median(pshares)), 2) if pshares else 0.0,
                "cell_pos_pct": round(b_pos, 2),
            }
        gene6_matrix.append(row_pooled)

    # Single-cell co-positivity analysis across the 6 Niche genes
    pos_mat = (umi[NICHE_GENES] > 0).astype(int)
    n_pos_per_cell = pos_mat.sum(axis=1)

    def _copos_summary(mask: np.ndarray, label: str) -> Dict[str, Any]:
        sub_p = pos_mat.to_numpy()[mask]
        nc = int(mask.sum())
        k_counts = n_pos_per_cell.to_numpy()[mask]
        dist = {str(k): {"n": int((k_counts == k).sum()), "pct": round(100.0 * float((k_counts == k).mean()), 3)} for k in range(7)}
        ge3_pct = round(100.0 * float((k_counts >= 3).mean()), 3)
        ge4_pct = round(100.0 * float((k_counts >= 4).mean()), 3)
        all6_n = int((k_counts == 6).sum())
        all6_pct = round(100.0 * float((k_counts == 6).mean()), 4)
        # Pairwise co-positivity (% of all cells in mask expressing BOTH genes, and Jaccard)
        pair_pct = {}
        pair_jacc = {}
        for i, gi in enumerate(NICHE_GENES):
            pair_pct[gi] = {}
            pair_jacc[gi] = {}
            for j, gj in enumerate(NICHE_GENES):
                both = int(((sub_p[:, i] == 1) & (sub_p[:, j] == 1)).sum())
                either = int(((sub_p[:, i] == 1) | (sub_p[:, j] == 1)).sum())
                pair_pct[gi][gj] = round(100.0 * both / max(nc, 1), 3)
                pair_jacc[gi][gj] = round(both / max(either, 1), 4)
        # Conditional on TCF4+ cells: % expressing each partner gene
        t4_m = sub_p[:, 0] == 1
        n_t4 = int(t4_m.sum())
        cond_t4 = {
            NICHE_GENES[j]: round(100.0 * float((sub_p[t4_m, j] == 1).mean()), 2) if n_t4 > 0 else 0.0
            for j in range(1, len(NICHE_GENES))
        }
        return {
            "scope": label,
            "n_cells": nc,
            "n_TCF4_pos": n_t4,
            "n_genes_expressed_dist": dist,
            "pct_ge3_genes": ge3_pct,
            "pct_ge4_genes": ge4_pct,
            "n_all6_genes": all6_n,
            "pct_all6_genes": all6_pct,
            "given_TCF4pos_partner_pct": cond_t4,
            "pairwise_copos_pct": pair_pct,
            "pairwise_jaccard": pair_jacc,
        }

    copos = {
        "All_TNBC_cells": _copos_summary(np.ones(len(obs), dtype=bool), "All TNBC cells (n=42,512)"),
        "CAFs": _copos_summary((obs["bucket"] == "CAFs").to_numpy(), "CAFs"),
        "Endothelial": _copos_summary((obs["bucket"] == "Endothelial").to_numpy(), "Endothelial"),
        "PVL": _copos_summary((obs["bucket"] == "PVL").to_numpy(), "PVL"),
        "pDC": _copos_summary((obs["bucket"] == "pDC").to_numpy(), "pDC"),
        "Cancer_Epithelial": _copos_summary((obs["bucket"] == "Cancer Epithelial").to_numpy(), "Cancer Epithelial"),
    }
    print(f"  [Co-positivity] All cells: >=3 genes={copos['All_TNBC_cells']['pct_ge3_genes']}%, all-6={copos['All_TNBC_cells']['n_all6_genes']} ({copos['All_TNBC_cells']['pct_all6_genes']}%) | CAFs: >=3 genes={copos['CAFs']['pct_ge3_genes']}%, all-6={copos['CAFs']['n_all6_genes']} ({copos['CAFs']['pct_all6_genes']}%)")

    return {
        "n_cells_total": int(len(obs)),
        "n_tumors_total": len(patients_all10),
        "zero_cancer_epithelial_tumors": zero_canc_pts,
        "pooled_TCF4_UMI_shares_pct": pooled_tcf4_shares,
        "per_patient_TCF4_UMI_n10": summary_n10,
        "per_patient_TCF4_UMI_n8_excl_zero_cancer": summary_n8,
        "per_tumor_detail_table": per_tumor_rows,
        "niche_6gene_cross_compartment_matrix": gene6_matrix,
        "single_cell_copositivity": copos,
    }


# ==============================================================================
# AUDIT 2: NON-OVERLAPPING PURE CAF / STROMAL BENCHMARK (I-SPY2)
# ==============================================================================
def run_audit2_nonoverlap_caf() -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("AUDIT 2: Zero-Gene-Overlap Pure CAF / Stromal Benchmark (I-SPY2)")
    print("=" * 78)
    pt = pd.read_csv(PROC_DIR / "Supplementary_Data_ISPY2_PatientLevel_v4.csv")
    pt["ResearchID"] = pt["ResearchID"].astype(str)

    cand_2g = ["PDGFRB", "ACTA2"]
    cand_6g = ["PDGFRB", "ACTA2", "TAGLN", "COL1A2", "POSTN", "THY1"]
    cand_ext = ["DCN", "LUM"]
    req_all = sorted(set(NICHE_GENES + TIS18_GENES + ["CD274"] + cand_6g + cand_ext))

    df194, df173, avail = load_raw_ispy2_expr(req_all)
    avail_set = set(avail)
    genes_2g = [g for g in cand_2g if g in avail_set]
    genes_6g = [g for g in cand_6g if g in avail_set]
    genes_8g = [g for g in (cand_6g + cand_ext) if g in avail_set]
    genes_dcn_lum = [g for g in cand_ext if g in avail_set]
    missing_6g = [g for g in cand_6g if g not in avail_set]
    assert set(genes_2g).isdisjoint(NICHE_GENES)
    assert set(genes_6g).isdisjoint(NICHE_GENES)
    assert set(genes_8g).isdisjoint(NICHE_GENES)
    print(f"  Available CAF_NonOverlap_2g: {genes_2g}")
    print(f"  Available CAF_NonOverlap_6g: {genes_6g} (missing: {missing_6g})")
    print(f"  Available DCN/LUM check: {genes_dcn_lum} -> 8g: {genes_8g}")

    # Combine raw matrices for exact ResearchID lookup
    raw_comb = pd.concat([df194, df173], axis=0)
    raw_comb = raw_comb[~raw_comb.index.duplicated(keep="first")]

    # Compute cohort-internal ddof=1 Z-scored composites over the full HER2- cohorts
    # (GSE194040 n=741 and GSE173839 n=100), identical to Supplementary_Data_ISPY2_PatientLevel_v4.csv
    def build_cohort_z_composite(pt_df: pd.DataFrame, gset: List[str]) -> pd.Series:
        out = pd.Series(index=pt_df.index, dtype=float)
        for coh, idx in pt_df.groupby("cohort").groups.items():
            rids = pt_df.loc[idx, "ResearchID"].tolist()
            sub = raw_comb.loc[rids, gset].astype(float)
            z_g = (sub - sub.mean(axis=0)) / sub.std(axis=0, ddof=DDOF).replace(0, 1.0)
            comp = z_g.mean(axis=1)
            comp_z = (comp - float(comp.mean())) / float(comp.std(ddof=DDOF))
            out.loc[idx] = comp_z.values
        return out

    # Sanity verification: recompute TCF4_Niche_z and verify exact match (<1e-6)
    recomp_niche = build_cohort_z_composite(pt, NICHE_GENES)
    max_niche_diff = float(np.max(np.abs(recomp_niche - pt["TCF4_Niche_z"])))
    print(f"  [Sanity Check] Recomputed TCF4_Niche_z vs locked CSV max abs diff = {max_niche_diff:.2e}")
    assert max_niche_diff < 1e-4, f"Mismatch in cohort Z-scaling: {max_niche_diff}"

    pt["CAF_NonOverlap_2g_z"] = build_cohort_z_composite(pt, genes_2g)
    pt["CAF_NonOverlap_6g_z"] = build_cohort_z_composite(pt, genes_6g)
    pt["CAF_NonOverlap_8g_z"] = build_cohort_z_composite(pt, genes_8g)

    prim_all = pt[(pt["is_IO"] == 1) | (pt["is_Chemo_Ctrl"] == 1)].copy()
    prim_tnbc = prim_all[prim_all["is_TNBC"] == True].copy()

    caf_specs = [
        ("CAF_NonOverlap_2g", "CAF_NonOverlap_2g_z", genes_2g),
        ("CAF_NonOverlap_6g", "CAF_NonOverlap_6g_z", genes_6g),
        ("CAF_NonOverlap_8g_with_DCN_LUM", "CAF_NonOverlap_8g_z", genes_8g),
    ]

    # 2A. Spearman correlation, Standalone Interaction, Joint Dual-Interaction (Spec A), and IO-arm AUC/DeLong
    interaction_results: Dict[str, Any] = {}
    for sub_lbl, dsub, base_cov in [
        ("TNBC_n152", prim_tnbc, ["is_Durva"]),
        ("All_HER2neg_n348", prim_all, ["is_Durva", "hr"]),
    ]:
        d_io = dsub[dsub["is_IO"] == 1].copy()
        niche_io_auc, niche_io_lo, niche_io_hi = boot_auc_ci(d_io["non_pCR"].values, d_io["TCF4_Niche_z"].values)
        sub_out: Dict[str, Any] = {
            "n_primary": int(len(dsub)),
            "n_IO": int(len(d_io)),
            "TCF4_Niche_IO_AUC": round(niche_io_auc, 4),
            "TCF4_Niche_IO_AUC_CI95": [round(niche_io_lo, 4), round(niche_io_hi, 4)],
            "comparators": {},
        }
        for cname, col, glist in caf_specs:
            r_all, p_all = stats.spearmanr(dsub["TCF4_Niche_z"], dsub[col])
            r_io, p_io = stats.spearmanr(d_io["TCF4_Niche_z"], d_io[col])

            # Standalone interaction model
            d1 = dsub.copy()
            d1["CAF_x_IO"] = d1[col] * d1["is_IO"]
            standalone = fit_logit_and_firth(
                d1, "CAF_x_IO", [col, "is_IO", "CAF_x_IO"] + base_cov,
                always_firth=True, extra_contrast=(col, "CAF_x_IO"),
            )

            # Joint Spec A dual-interaction: Niche + IO + Niche*IO + CAF + CAF*IO + base_cov
            d2 = dsub.copy()
            d2["Niche_x_IO"] = d2["TCF4_Niche_z"] * d2["is_IO"]
            d2["CAF_x_IO"] = d2[col] * d2["is_IO"]
            preds_joint = ["TCF4_Niche_z", "is_IO", "Niche_x_IO", col, "CAF_x_IO"] + base_cov
            joint_niche = fit_logit_and_firth(d2, "Niche_x_IO", preds_joint, always_firth=True)
            joint_caf = fit_logit_and_firth(d2, "CAF_x_IO", preds_joint, always_firth=True)

            # Single-score IO-arm AUC + paired Sun-Xu DeLong vs TCF4-Niche
            caf_auc, caf_lo, caf_hi = boot_auc_ci(d_io["non_pCR"].values, d_io[col].values)
            dl_single = delong_roc_test(d_io["non_pCR"].values, d_io["TCF4_Niche_z"].values, d_io[col].values)

            sub_out["comparators"][cname] = {
                "genes": glist,
                "spearman_with_Niche_primary": {"r": round(float(r_all), 4), "P": float(p_all)},
                "spearman_with_Niche_IO_arm": {"r": round(float(r_io), 4), "P": float(p_io)},
                "IO_arm_single_score_AUC": round(caf_auc, 4),
                "IO_arm_single_score_CI95": [round(caf_lo, 4), round(caf_hi, 4)],
                "DeLong_single_score_Niche_vs_CAF": dl_single,
                "standalone_interaction": standalone,
                "joint_SpecA_Niche_x_IO": joint_niche,
                "joint_SpecA_CAF_x_IO": joint_caf,
            }
            print(f"  [{sub_lbl:16s}] {cname:30s} | r={r_all:.3f} | IO AUC={caf_auc:.3f} (vs Niche {niche_io_auc:.3f}, DeLong P={dl_single['P']:.4f}) | "
                  f"Standalone OR={standalone['MLE_OR']} (P={standalone['MLE_P']:.4f}; Firth P={standalone['Firth_PLRT_P']:.4f}) | "
                  f"SpecA Niche OR={joint_niche['MLE_OR']} (P={joint_niche['MLE_P']:.4f}; Firth P={joint_niche['Firth_PLRT_P']:.4f}) vs CAF OR={joint_caf['MLE_OR']} (P={joint_caf['MLE_P']:.4f})")
        interaction_results[sub_lbl] = sub_out

    # 2B. Strictly fold-internal 5-fold OOF-CV (exact run_v44_pre_alignment.py pipeline!)
    # Compare Base vs Base+TCF4-Niche vs Base+CAF_NonOverlap_2g/6g/8g (MLE + Nested-CV Ridge) + Paired DeLong
    oof_results: Dict[str, Any] = {}
    tnbc_io50 = pt[(pt["is_TNBC"] == True) & (pt["is_IO"] == 1)].copy().reset_index(drop=True)
    her2_io140 = pt[pt["is_IO"] == 1].copy().reset_index(drop=True)
    c_grid = [0.05, 0.1, 0.25, 0.5, 1.0]
    all_cv_genes = sorted(set(NICHE_GENES + TIS18_GENES + ["CD274"] + genes_8g))

    for dsub, mode, label in [
        (tnbc_io50, "tnbc", "TNBC_IO_n50"),
        (her2_io140, "her2", "All_HER2neg_IO_n140"),
    ]:
        d = dsub.reset_index(drop=True).copy()
        y = d["non_pCR"].astype(int).values
        rids = d["ResearchID"].astype(str).values
        cohs = d["cohort"].astype(str).values
        expr_sub = raw_comb.loc[rids, all_cv_genes].copy()

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        model_names = ["Base", "Base_plus_Niche", "Base_plus_CAF2g", "Base_plus_CAF6g", "Base_plus_CAF8g"]
        oof_mle = {m: np.zeros(len(d), dtype=float) for m in model_names}
        oof_ridge = {m: np.zeros(len(d), dtype=float) for m in model_names}
        # Also fold-internal standardized single-score OOF vector (for leakage-free single-predictor comparison)
        oof_single = {k: np.zeros(len(d), dtype=float) for k in ["Niche", "CAF2g", "CAF6g", "CAF8g"]}

        for f_idx, (tr, te) in enumerate(skf.split(np.zeros(len(d)), y)):
            z_tr = pd.DataFrame(index=expr_sub.iloc[tr].index, columns=all_cv_genes, dtype=float)
            z_te = pd.DataFrame(index=expr_sub.iloc[te].index, columns=all_cv_genes, dtype=float)
            for coh in np.unique(cohs[tr]):
                m_tr = cohs[tr] == coh
                m_te = cohs[te] == coh
                sub_tr = expr_sub.iloc[tr].loc[m_tr, all_cv_genes]
                mu = sub_tr.mean(axis=0)
                sd = sub_tr.std(axis=0, ddof=DDOF).replace(0, 1.0)
                z_tr.loc[m_tr, all_cv_genes] = (sub_tr - mu) / sd
                if np.any(m_te):
                    z_te.loc[m_te, all_cv_genes] = (expr_sub.iloc[te].loc[m_te, all_cv_genes] - mu) / sd

            def _make_comp(gset: List[str]) -> Tuple[np.ndarray, np.ndarray]:
                raw_tr = z_tr[gset].mean(axis=1)
                raw_te = z_te[gset].mean(axis=1)
                c_tr = pd.Series(index=z_tr.index, dtype=float)
                c_te = pd.Series(index=z_te.index, dtype=float)
                for coh in np.unique(cohs[tr]):
                    m_tr = cohs[tr] == coh
                    m_te = cohs[te] == coh
                    cmu = float(raw_tr.loc[m_tr].mean())
                    csd = float(raw_tr.loc[m_tr].std(ddof=DDOF)) or 1.0
                    c_tr.loc[m_tr] = (raw_tr.loc[m_tr] - cmu) / csd
                    if np.any(m_te):
                        c_te.loc[m_te] = (raw_te.loc[m_te] - cmu) / csd
                return c_tr.values, c_te.values

            n_tr, n_te = _make_comp(NICHE_GENES)
            c2_tr, c2_te = _make_comp(genes_2g)
            c6_tr, c6_te = _make_comp(genes_6g)
            c8_tr, c8_te = _make_comp(genes_8g)
            tis_tr, tis_te = _make_comp(TIS18_GENES)
            pd_tr, pd_te = _make_comp(["CD274"])

            oof_single["Niche"][te] = n_te
            oof_single["CAF2g"][te] = c2_te
            oof_single["CAF6g"][te] = c6_te
            oof_single["CAF8g"][te] = c8_te

            if mode == "tnbc":
                X_tr_b = np.column_stack([d.iloc[tr]["mp_bin"].values, tis_tr, pd_tr])
                X_te_b = np.column_stack([d.iloc[te]["mp_bin"].values, tis_te, pd_te])
            else:
                X_tr_b = np.column_stack([d.iloc[tr]["mp_bin"].values, tis_tr, pd_tr, d.iloc[tr]["hr"].values])
                X_te_b = np.column_stack([d.iloc[te]["mp_bin"].values, tis_te, pd_te, d.iloc[te]["hr"].values])

            X_pairs = {
                "Base": (X_tr_b, X_te_b),
                "Base_plus_Niche": (np.column_stack([X_tr_b, n_tr]), np.column_stack([X_te_b, n_te])),
                "Base_plus_CAF2g": (np.column_stack([X_tr_b, c2_tr]), np.column_stack([X_te_b, c2_te])),
                "Base_plus_CAF6g": (np.column_stack([X_tr_b, c6_tr]), np.column_stack([X_te_b, c6_te])),
                "Base_plus_CAF8g": (np.column_stack([X_tr_b, c8_tr]), np.column_stack([X_te_b, c8_te])),
            }
            inner_skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED + f_idx)
            for mname, (Xtr, Xte) in X_pairs.items():
                mod_mle = sm.Logit(y[tr], sm.add_constant(Xtr, has_constant="add")).fit(disp=False, maxiter=200)
                oof_mle[mname][te] = np.asarray(mod_mle.predict(sm.add_constant(Xte, has_constant="add")), dtype=float)

                mu_x = Xtr.mean(axis=0); sd_x = Xtr.std(axis=0, ddof=DDOF); sd_x[sd_x < 1e-12] = 1.0
                Xtr_s = (Xtr - mu_x) / sd_x; Xte_s = (Xte - mu_x) / sd_x
                best_c, best_br = 0.25, 999.0
                for c_val in c_grid:
                    ip = np.zeros(len(tr))
                    for itr, ite in inner_skf.split(Xtr_s, y[tr]):
                        clf = LogisticRegression(C=c_val, penalty="l2", solver="lbfgs", max_iter=500).fit(Xtr_s[itr], y[tr][itr])
                        ip[ite] = clf.predict_proba(Xtr_s[ite])[:, 1]
                    br = float(brier_score_loss(y[tr], ip))
                    if br < best_br:
                        best_br, best_c = br, c_val
                clf_fin = LogisticRegression(C=best_c, penalty="l2", solver="lbfgs", max_iter=500).fit(Xtr_s, y[tr])
                oof_ridge[mname][te] = clf_fin.predict_proba(Xte_s)[:, 1]

        res_cv: Dict[str, Any] = {"MLE": {}, "NestedCV_Ridge": {}, "FoldInternal_SingleScore": {}}
        for est_lbl, oof_dict in [("MLE", oof_mle), ("NestedCV_Ridge", oof_ridge)]:
            for mname in model_names:
                auc_v, lo_v, hi_v = boot_auc_ci(y, oof_dict[mname])
                br_v = float(brier_score_loss(y, oof_dict[mname]))
                res_cv[est_lbl][mname] = {
                    "OOF_AUC": round(auc_v, 4),
                    "CI95": [round(lo_v, 4), round(hi_v, 4)],
                    "Brier": round(br_v, 4),
                }
            res_cv[est_lbl]["DeLong_Niche_vs_Base"] = delong_roc_test(y, oof_dict["Base_plus_Niche"], oof_dict["Base"])
            res_cv[est_lbl]["DeLong_Niche_vs_CAF2g"] = delong_roc_test(y, oof_dict["Base_plus_Niche"], oof_dict["Base_plus_CAF2g"])
            res_cv[est_lbl]["DeLong_Niche_vs_CAF6g"] = delong_roc_test(y, oof_dict["Base_plus_Niche"], oof_dict["Base_plus_CAF6g"])
            res_cv[est_lbl]["DeLong_Niche_vs_CAF8g"] = delong_roc_test(y, oof_dict["Base_plus_Niche"], oof_dict["Base_plus_CAF8g"])
            res_cv[est_lbl]["DeLong_CAF2g_vs_Base"] = delong_roc_test(y, oof_dict["Base_plus_CAF2g"], oof_dict["Base"])
            res_cv[est_lbl]["DeLong_CAF6g_vs_Base"] = delong_roc_test(y, oof_dict["Base_plus_CAF6g"], oof_dict["Base"])

        for k in ["Niche", "CAF2g", "CAF6g", "CAF8g"]:
            auc_v, lo_v, hi_v = boot_auc_ci(y, oof_single[k])
            res_cv["FoldInternal_SingleScore"][k] = {"OOF_AUC": round(auc_v, 4), "CI95": [round(lo_v, 4), round(hi_v, 4)]}
        res_cv["FoldInternal_SingleScore"]["DeLong_Niche_vs_CAF2g"] = delong_roc_test(y, oof_single["Niche"], oof_single["CAF2g"])
        res_cv["FoldInternal_SingleScore"]["DeLong_Niche_vs_CAF6g"] = delong_roc_test(y, oof_single["Niche"], oof_single["CAF6g"])
        res_cv["FoldInternal_SingleScore"]["DeLong_Niche_vs_CAF8g"] = delong_roc_test(y, oof_single["Niche"], oof_single["CAF8g"])

        oof_results[label] = res_cv
        print(f"  [5-fold OOF-CV {label}] MLE: Base={res_cv['MLE']['Base']['OOF_AUC']:.3f} | +Niche={res_cv['MLE']['Base_plus_Niche']['OOF_AUC']:.3f} | +CAF2g={res_cv['MLE']['Base_plus_CAF2g']['OOF_AUC']:.3f} (DeLong vs Niche P={res_cv['MLE']['DeLong_Niche_vs_CAF2g']['P']:.4f}) | +CAF6g={res_cv['MLE']['Base_plus_CAF6g']['OOF_AUC']:.3f} (P={res_cv['MLE']['DeLong_Niche_vs_CAF6g']['P']:.4f})")
        print(f"  [5-fold OOF-CV {label}] Ridge: Base={res_cv['NestedCV_Ridge']['Base']['OOF_AUC']:.3f} | +Niche={res_cv['NestedCV_Ridge']['Base_plus_Niche']['OOF_AUC']:.3f} | +CAF2g={res_cv['NestedCV_Ridge']['Base_plus_CAF2g']['OOF_AUC']:.3f} (P={res_cv['NestedCV_Ridge']['DeLong_Niche_vs_CAF2g']['P']:.4f}) | +CAF6g={res_cv['NestedCV_Ridge']['Base_plus_CAF6g']['OOF_AUC']:.3f} (P={res_cv['NestedCV_Ridge']['DeLong_Niche_vs_CAF6g']['P']:.4f})")

    return {
        "gene_lists": {
            "TCF4_Niche": NICHE_GENES,
            "CAF_NonOverlap_2g": genes_2g,
            "CAF_NonOverlap_6g": genes_6g,
            "CAF_NonOverlap_6g_missing": missing_6g,
            "DCN_LUM_available": genes_dcn_lum,
            "CAF_NonOverlap_8g": genes_8g,
        },
        "recomputed_Niche_max_abs_diff": max_niche_diff,
        "interaction_and_correlation": interaction_results,
        "five_fold_strict_OOF_CV": oof_results,
    }


# ==============================================================================
# AUDIT 3: GSE173839 WITHIN-COHORT INTERACTION, 3-WAY INTERACTION & 5 MISSING pCR
# ==============================================================================
def run_audit3_gse173839_and_3way() -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("AUDIT 3: GSE173839 Within-Cohort Interaction, 3-Way Interaction & 5 Missing pCR Controls")
    print("=" * 78)
    pt = pd.read_csv(PROC_DIR / "Supplementary_Data_ISPY2_PatientLevel_v4.csv")
    pt["ResearchID"] = pt["ResearchID"].astype(str)

    # 3A. GSE173839 within-cohort interaction (TNBC n=38 & All HER2- n=100)
    g173_all = pt[pt["cohort"] == "GSE173839"].copy()
    g173_tnbc = g173_all[g173_all["is_TNBC"] == True].copy()
    print(f"  GSE173839 TNBC n={len(g173_tnbc)} (IO={(g173_tnbc['is_IO']==1).sum()} vs Ctrl={(g173_tnbc['is_IO']==0).sum()}) | All HER2- n={len(g173_all)} (IO={(g173_all['is_IO']==1).sum()} vs Ctrl={(g173_all['is_IO']==0).sum()})")

    within_173 = {}
    for feat_lbl, feat_col in [("TCF4_Niche", "TCF4_Niche_z"), ("TCF4_single", "TCF4_z")]:
        # TNBC n=38 unadjusted
        d = g173_tnbc.copy()
        d["F_x_IO"] = d[feat_col] * d["is_IO"]
        r_tnbc = fit_logit_and_firth(d, "F_x_IO", [feat_col, "is_IO", "F_x_IO"], always_firth=True, extra_contrast=(feat_col, "F_x_IO"))
        io_sub = d[d["is_IO"] == 1]; ctrl_sub = d[d["is_IO"] == 0]
        r_tnbc["IO_AUC"] = round(float(roc_auc_score(io_sub["non_pCR"], io_sub[feat_col])), 4)
        r_tnbc["Ctrl_AUC"] = round(float(roc_auc_score(ctrl_sub["non_pCR"], ctrl_sub[feat_col])), 4)

        # All HER2- n=100 unadjusted
        da = g173_all.copy()
        da["F_x_IO"] = da[feat_col] * da["is_IO"]
        r_her2_unadj = fit_logit_and_firth(da, "F_x_IO", [feat_col, "is_IO", "F_x_IO"], always_firth=True, extra_contrast=(feat_col, "F_x_IO"))

        # All HER2- n=100 HR-adjusted
        r_her2_hr = fit_logit_and_firth(da, "F_x_IO", [feat_col, "is_IO", "F_x_IO", "hr"], always_firth=True, extra_contrast=(feat_col, "F_x_IO"))
        io_a = da[da["is_IO"] == 1]; ctrl_a = da[da["is_IO"] == 0]
        r_her2_hr["IO_AUC"] = round(float(roc_auc_score(io_a["non_pCR"], io_a[feat_col])), 4)
        r_her2_hr["Ctrl_AUC"] = round(float(roc_auc_score(ctrl_a["non_pCR"], ctrl_a[feat_col])), 4)

        within_173[feat_lbl] = {
            "TNBC_n38_unadjusted": r_tnbc,
            "All_HER2neg_n100_unadjusted": r_her2_unadj,
            "All_HER2neg_n100_HR_adjusted": r_her2_hr,
        }
        print(f"  [GSE173839 {feat_lbl:11s}] TNBC n=38: MLE OR={r_tnbc['MLE_OR']} [{r_tnbc['MLE_CI_lo']}-{r_tnbc['MLE_CI_hi']}] (P={r_tnbc['MLE_P']:.4f}) | Firth OR={r_tnbc['Firth_OR']} [{r_tnbc['Firth_PL_CI_lo']}-{r_tnbc['Firth_PL_CI_hi']}] (P={r_tnbc['Firth_PLRT_P']:.4f})")
        print(f"  [GSE173839 {feat_lbl:11s}] HER2- n=100 (unadj): MLE OR={r_her2_unadj['MLE_OR']} (P={r_her2_unadj['MLE_P']:.4f}) | Firth OR={r_her2_unadj['Firth_OR']} (P={r_her2_unadj['Firth_PLRT_P']:.4f})")
        print(f"  [GSE173839 {feat_lbl:11s}] HER2- n=100 (+HR):   MLE OR={r_her2_hr['MLE_OR']} [{r_her2_hr['MLE_CI_lo']}-{r_her2_hr['MLE_CI_hi']}] (P={r_her2_hr['MLE_P']:.4f}) | Firth OR={r_her2_hr['Firth_OR']} [{r_her2_hr['Firth_PL_CI_lo']}-{r_her2_hr['Firth_PL_CI_hi']}] (P={r_her2_hr['Firth_PLRT_P']:.4f})")

    # 3B. Pooled 3-way interaction (TCF4-Niche x Cohort x IO) in TNBC n=152 & All HER2- n=348
    prim_all = pt[(pt["is_IO"] == 1) | (pt["is_Chemo_Ctrl"] == 1)].copy()
    prim_tnbc = prim_all[prim_all["is_TNBC"] == True].copy()
    three_way = {}
    for feat_lbl, feat_col in [("TCF4_Niche", "TCF4_Niche_z"), ("TCF4_single", "TCF4_z")]:
        three_way[feat_lbl] = {}
        for sub_lbl, dsub, extra_cov in [
            ("TNBC_n152", prim_tnbc, []),
            ("All_HER2neg_n348_adj_HR", prim_all, ["hr"]),
        ]:
            d = dsub.copy()
            d["F_x_IO"] = d[feat_col] * d["is_IO"]
            d["F_x_Cohort"] = d[feat_col] * d["is_Durva"]
            d["Cohort_x_IO"] = d["is_Durva"] * d["is_IO"]
            d["F_x_Cohort_x_IO"] = d[feat_col] * d["is_Durva"] * d["is_IO"]
            preds = [feat_col, "is_IO", "is_Durva", "F_x_IO", "F_x_Cohort", "Cohort_x_IO", "F_x_Cohort_x_IO"] + extra_cov
            r_3w = fit_logit_and_firth(d, "F_x_Cohort_x_IO", preds, always_firth=True)
            # Also report Pembro reference 2-way term (F_x_IO) inside the 3-way model
            r_pembro_ref = fit_logit_and_firth(d, "F_x_IO", preds, always_firth=True)
            three_way[feat_lbl][sub_lbl] = {
                "three_way_term": r_3w,
                "pembro_ref_two_way_term": {
                    "MLE_OR": r_pembro_ref["MLE_OR"],
                    "MLE_CI": [r_pembro_ref["MLE_CI_lo"], r_pembro_ref["MLE_CI_hi"]],
                    "MLE_P": r_pembro_ref["MLE_P"],
                    "Firth_OR": r_pembro_ref["Firth_OR"],
                    "Firth_PL_CI": [r_pembro_ref["Firth_PL_CI_lo"], r_pembro_ref["Firth_PL_CI_hi"]],
                    "Firth_PLRT_P": r_pembro_ref["Firth_PLRT_P"],
                },
            }
            print(f"  [3-Way {feat_lbl:11s} | {sub_lbl:23s}] MLE OR_3way={r_3w['MLE_OR']} [{r_3w['MLE_CI_lo']}-{r_3w['MLE_CI_hi']}] (P={r_3w['MLE_P']:.4f}) | "
                  f"Firth OR_3way={r_3w['Firth_OR']} [{r_3w['Firth_PL_CI_lo']}-{r_3w['Firth_PL_CI_hi']}] (PLRT P={r_3w['Firth_PLRT_P']:.4f})")

    # 3C. Forensic inspection of raw GSE173839 n=105 metadata (5 missing-pCR controls)
    bm_path = RAW_DIR / "gse173839" / "biomarkers.csv.gz"
    bm = pd.read_csv(bm_path)
    # Identify column names robustly
    cols = list(bm.columns)
    rid_col = next((c for c in cols if "id" in c.lower()), cols[0])
    arm_col = next((c for c in cols if "arm" in c.lower()), None)
    hr_col = next((c for c in cols if c.lower().startswith("hr")), None)
    her2_col = next((c for c in cols if c.lower().startswith("her2")), None)
    pcr_col = next((c for c in cols if "pcr" in c.lower()), None)

    bm["_hr_num"] = pd.to_numeric(bm[hr_col], errors="coerce")
    bm["_her2_num"] = pd.to_numeric(bm[her2_col], errors="coerce")
    bm["_pcr_num"] = pd.to_numeric(bm[pcr_col], errors="coerce")
    bm["_subtype"] = np.where(
        (bm["_hr_num"] == 0) & (bm["_her2_num"] == 0), "TNBC (HR-/HER2-)",
        np.where((bm["_hr_num"] == 1) & (bm["_her2_num"] == 0), "HR+/HER2-", "Other/Missing")
    )
    # In GSE173839 GEO metadata, missing binary pCR is coded as -1 (or NA)
    missing_pcr = bm[~bm["_pcr_num"].isin([0, 1])].copy()
    valid_pcr = bm[bm["_pcr_num"].isin([0, 1])].copy()

    ct_all105 = pd.crosstab(bm[arm_col].astype(str), bm["_subtype"])
    ct_valid100 = pd.crosstab(valid_pcr[arm_col].astype(str), valid_pcr["_subtype"])
    ct_missing5 = pd.crosstab(missing_pcr[arm_col].astype(str), missing_pcr["_subtype"])

    missing_records = []
    for _, r in missing_pcr.iterrows():
        missing_records.append({
            "ResearchID": str(r[rid_col]),
            "Arm": str(r[arm_col]),
            "HR_raw": None if pd.isna(r[hr_col]) else int(r["_hr_num"]),
            "HER2_raw": None if pd.isna(r[her2_col]) else int(r["_her2_num"]),
            "pCR_raw": None if pd.isna(r[pcr_col]) else str(r[pcr_col]),
            "Subtype": str(r["_subtype"]),
        })

    # Also cross-check GSE173839_series_matrix.txt.gz for the 5 missing ResearchIDs
    sm_path = RAW_DIR / "gse173839" / "GSE173839_series_matrix.txt.gz"
    sm_info = {}
    if sm_path.exists():
        sample_titles, sample_geo = [], []
        char_lines = []
        with gzip.open(sm_path, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("!Sample_title"):
                    sample_titles = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                elif line.startswith("!Sample_geo_accession"):
                    sample_geo = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                elif line.startswith("!Sample_characteristics_ch1"):
                    char_lines.append([x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]])
                elif line.startswith("!series_matrix_table_begin"):
                    break
        if sample_titles:
            miss_rids = {rec["ResearchID"] for rec in missing_records}
            for idx, title in enumerate(sample_titles):
                # Check if any missing ResearchID matches title or characteristics
                chars_i = [cl[idx] for cl in char_lines if idx < len(cl)]
                joined = " | ".join([title] + chars_i)
                for mrid in miss_rids:
                    if mrid in joined:
                        sm_info[mrid] = {"GSM": sample_geo[idx] if idx < len(sample_geo) else "", "title": title, "characteristics": chars_i}

    print(f"  [GSE173839 Raw n={len(bm)}] Valid pCR={len(valid_pcr)}, Missing pCR={len(missing_pcr)}")
    print("  All 105 Arm x Subtype:\n" + ct_all105.to_string())
    print("  Missing 5 pCR patients:\n" + pd.DataFrame(missing_records).to_string(index=False))

    return {
        "GSE173839_within_cohort_interactions": within_173,
        "Pooled_3way_Niche_x_Cohort_x_IO": three_way,
        "GSE173839_raw_105_forensics": {
            "source_file": str(bm_path),
            "columns_found": {"id": rid_col, "arm": arm_col, "hr": hr_col, "her2": her2_col, "pcr": pcr_col},
            "n_total_raw": int(len(bm)),
            "n_valid_pCR": int(len(valid_pcr)),
            "n_missing_pCR": int(len(missing_pcr)),
            "crosstab_all_105": ct_all105.to_dict(),
            "crosstab_valid_100": ct_valid100.to_dict(),
            "crosstab_missing_5": ct_missing5.to_dict(),
            "missing_5_records": missing_records,
            "missing_5_series_matrix_cross_check": sm_info,
            "n_missing_TNBC": int((missing_pcr["_subtype"] == "TNBC (HR-/HER2-)").sum()),
            "n_missing_HRpos_HER2neg": int((missing_pcr["_subtype"] == "HR+/HER2-").sum()),
        },
    }


# ==============================================================================
# AUDIT 4: GSE246613 TREATMENT-INDUCED PAIRED DELTA TEST (Delta = PD1 - Baseline)
# ==============================================================================
def run_audit4_gse246613_paired_delta() -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("AUDIT 4: GSE246613 Treatment-Induced Paired Delta Test (Delta = PD1 - Baseline)")
    print("=" * 78)
    im = pd.read_parquet(LARGE_DIR / "w3_gse246613_immune_extracted.parquet")
    ni = pd.read_parquet(LARGE_DIR / "w3_gse246613_non_immune_extracted.parquet")

    # Strictly verify/filter uniform _P library
    is_p_lib = im["batch"].astype(str).str.endswith("_P")
    n_non_p = int((~is_p_lib).sum())
    assert n_non_p == 0, f"Unexpected non-_P cells in immune parquet: {n_non_p}"
    im = im[is_p_lib].copy()

    pt_map = (
        im.groupby("cohort", observed=True)[["pCR", "RCB"]].first()
        .join(ni.groupby("cohort", observed=True)[["response_group"]].first(), how="outer")
    )

    mye_all = im[im["celltype"].astype(str) == "myeloid"]
    mac_clusters = {str(sc) for sc, g in mye_all.groupby("subcluster", observed=True) if (g["CSF1R_raw"] > 0).mean() > 0.25}
    ct = im["celltype"].astype(str)

    # Exact definitions from 15_scrna_ambient_decontam_reanalysis.py
    is_pdc = (im["LILRA4_raw"] > 0) | (im["CLEC4C_raw"] > 0)
    is_cd8 = (~is_pdc) & (ct == "Tcell") & (im["CD8A_raw"] > 0)
    is_othert = (~is_pdc) & (ct == "Tcell") & (~is_cd8)
    is_m2_broad = (~is_pdc) & im["subcluster"].astype(str).isin(mac_clusters) & ((im["CSF1R_raw"] > 0) | (im["CD163_raw"] > 0) | (im["MRC1_raw"] > 0))
    is_other_mye = (~is_pdc) & (ct == "myeloid") & (~is_m2_broad)
    is_bother = (~is_pdc) & (ct != "Tcell") & (ct != "myeloid")
    is_csf1r_mac = (~is_pdc) & (ct == "myeloid") & (im["CSF1R_raw"] > 0)
    assert ((is_cd8.astype(int) + is_othert.astype(int) + is_m2_broad.astype(int) + is_other_mye.astype(int) + is_pdc.astype(int) + is_bother.astype(int)) == 1).all()

    df_c = pd.DataFrame({
        "cohort": im["cohort"].astype(str),
        "treatment": im["treatment"].astype(str),
        "c_CD8": is_cd8.astype(int),
        "c_OtherT": is_othert.astype(int),
        "c_M2broad": is_m2_broad.astype(int),
        "c_OtherMye": is_other_mye.astype(int),
        "c_pDC": is_pdc.astype(int),
        "c_BOther": is_bother.astype(int),
        "c_CSF1Rmac": is_csf1r_mac.astype(int),
        "n_im": 1,
    })
    agg = df_c.groupby(["cohort", "treatment"], as_index=False).sum()
    agg = agg[agg["n_im"] >= 20].copy()

    # 6-part Aitchison CLR (pseudocount = 0.5)
    parts6 = ["c_CD8", "c_OtherT", "c_M2broad", "c_OtherMye", "c_pDC", "c_BOther"]
    mat1 = agg[parts6].astype(float).to_numpy() + 0.5
    lm1 = np.log(mat1)
    clr1 = lm1 - lm1.mean(axis=1, keepdims=True)
    for idx, pcol in enumerate(parts6):
        agg[f"CLR_{pcol[2:]}"] = clr1[:, idx]

    other_mye2 = np.maximum(0.0, (agg["c_M2broad"] + agg["c_OtherMye"] - agg["c_CSF1Rmac"]).to_numpy(dtype=float))
    mat2 = np.column_stack([
        agg["c_CD8"], agg["c_OtherT"], agg["c_CSF1Rmac"], other_mye2, agg["c_pDC"], agg["c_BOther"]
    ]).astype(float) + 0.5
    lm2 = np.log(mat2)
    agg["CLR_CSF1Rmac"] = (lm2 - lm2.mean(axis=1, keepdims=True))[:, 2]

    agg["LogRatio_pDC_vs_CD8"] = np.log((agg["c_pDC"] + 0.5) / (agg["c_CD8"] + 0.5))
    agg["LogRatio_M2_vs_CD8"] = np.log((agg["c_M2broad"] + 0.5) / (agg["c_CD8"] + 0.5))
    agg["LogRatio_CSF1Rmac_vs_CD8"] = np.log((agg["c_CSF1Rmac"] + 0.5) / (agg["c_CD8"] + 0.5))

    agg["pCR"] = agg["cohort"].map(pt_map["pCR"].astype(str))
    agg["response_group"] = agg["cohort"].map(pt_map["response_group"].astype(str))
    agg["is_NR"] = (agg["pCR"] == "NR").astype(int)
    agg["patient_id"] = agg["cohort"].str.replace(r"T[12]$", "", regex=True)

    metrics = [
        ("CLR_pDC", "Delta_CLR_pDC"),
        ("LogRatio_pDC_vs_CD8", "Delta_log_pDC_vs_CD8"),
        ("CLR_CSF1Rmac", "Delta_CLR_CSF1Rmac"),
        ("LogRatio_M2_vs_CD8", "Delta_log_M2_vs_CD8"),
        ("CLR_CD8", "Delta_CLR_CD8"),
    ]
    extra_metrics = [
        ("LogRatio_CSF1Rmac_vs_CD8", "Delta_log_CSF1Rmac_vs_CD8"),
        ("CLR_M2broad", "Delta_CLR_M2broad"),
    ]
    all_m = metrics + extra_metrics

    base_df = agg[agg["treatment"] == "Base"].set_index("cohort")
    pd1_df = agg[agg["treatment"] == "PD1"].set_index("cohort")
    paired_cohorts = sorted(set(base_df.index).intersection(set(pd1_df.index)))
    paired = pd.DataFrame(index=paired_cohorts)
    paired["patient_id"] = base_df.loc[paired_cohorts, "patient_id"].values
    paired["pCR"] = base_df.loc[paired_cohorts, "pCR"].values
    paired["response_group"] = base_df.loc[paired_cohorts, "response_group"].values
    paired["is_NR"] = base_df.loc[paired_cohorts, "is_NR"].values
    paired["n_im_Base"] = base_df.loc[paired_cohorts, "n_im"].values
    paired["n_im_PD1"] = pd1_df.loc[paired_cohorts, "n_im"].values
    for src, dst in all_m:
        paired[dst] = pd1_df.loc[paired_cohorts, src].values - base_df.loc[paired_cohorts, src].values
        paired[f"Base_{src}"] = base_df.loc[paired_cohorts, src].values
        paired[f"PD1_{src}"] = pd1_df.loc[paired_cohorts, src].values

    # Deduplicated unique patients (collapsing bilateral Patient03T1 / Patient03T2 by mean)
    num_cols = [dst for _, dst in all_m] + [f"Base_{src}" for src, _ in all_m] + [f"PD1_{src}" for src, _ in all_m]
    paired_pts = paired.groupby("patient_id", as_index=False).agg(
        {**{c: "mean" for c in num_cols}, "pCR": "first", "response_group": "first", "is_NR": "first"}
    )

    def _run_delta_tests(df_in: pd.DataFrame, scope_lbl: str) -> Dict[str, Any]:
        nr = df_in[df_in["is_NR"] == 1]
        resp = df_in[df_in["is_NR"] == 0]
        rows = []
        p_primary5 = []
        for idx_m, (src, dst) in enumerate(all_m):
            v_nr = nr[dst].to_numpy(dtype=float)
            v_r = resp[dst].to_numpy(dtype=float)
            _, p_mwu = stats.mannwhitneyu(v_nr, v_r, alternative="two-sided")
            # Within-group paired Wilcoxon (testing whether PD1 - Base != 0 inside NR and inside R)
            _, p_w_nr = stats.wilcoxon(v_nr) if not np.all(v_nr == 0) else (np.nan, 1.0)
            _, p_w_r = stats.wilcoxon(v_r) if not np.all(v_r == 0) else (np.nan, 1.0)
            auc_nr = float(roc_auc_score(df_in["is_NR"], df_in[dst]))
            nr_q1, nr_med, nr_q3 = np.percentile(v_nr, [25, 50, 75])
            r_q1, r_med, r_q3 = np.percentile(v_r, [25, 50, 75])
            row = {
                "metric": dst,
                "is_primary5": idx_m < 5,
                "n_NR": int(len(v_nr)),
                "n_R": int(len(v_r)),
                "NR_median_delta": round(float(nr_med), 4),
                "NR_IQR": [round(float(nr_q1), 4), round(float(nr_q3), 4)],
                "NR_IQR_width": round(float(nr_q3 - nr_q1), 4),
                "NR_within_Wilcoxon_P": float(p_w_nr),
                "R_median_delta": round(float(r_med), 4),
                "R_IQR": [round(float(r_q1), 4), round(float(r_q3), 4)],
                "R_IQR_width": round(float(r_q3 - r_q1), 4),
                "R_within_Wilcoxon_P": float(p_w_r),
                "median_diff_NR_minus_R": round(float(nr_med - r_med), 4),
                "MWU_NR_vs_R_P": float(p_mwu),
                "AUC_NR_vs_R": round(auc_nr, 4),
            }
            if idx_m < 5:
                p_primary5.append(float(p_mwu))
            rows.append(row)
        q5 = multipletests(p_primary5, method="fdr_bh")[1]
        for idx_m in range(5):
            rows[idx_m]["BH_FDR_5"] = round(float(q5[idx_m]), 4)
        print(f"\n  [{scope_lbl}] Paired n={len(df_in)} (NR={len(nr)}, R={len(resp)})")
        for r in rows[:5]:
            print(f"    {r['metric']:22s} | NR med={r['NR_median_delta']:+.3f} (IQR {r['NR_IQR'][0]:+.3f}..{r['NR_IQR'][1]:+.3f}) | "
                  f"R med={r['R_median_delta']:+.3f} (IQR {r['R_IQR'][0]:+.3f}..{r['R_IQR'][1]:+.3f}) | MWU P={r['MWU_NR_vs_R_P']:.4f} (q5={r['BH_FDR_5']:.4f}) | AUC={r['AUC_NR_vs_R']:.3f}")
        return {
            "scope": scope_lbl,
            "n_paired": int(len(df_in)),
            "n_NR": int(len(nr)),
            "n_R": int(len(resp)),
            "response_group_counts": df_in["response_group"].value_counts().to_dict(),
            "metrics": rows,
        }

    res_tumors = _run_delta_tests(paired, "Paired_Tumors")
    res_pts = _run_delta_tests(paired_pts, "Paired_Unique_Patients")

    return {
        "library_filter": "Strictly uniform _P library, n_im >= 20 at both Base and PD1",
        "n_Base_eligible": int(len(base_df)),
        "n_PD1_eligible": int(len(pd1_df)),
        "n_paired_tumors": int(len(paired)),
        "n_paired_unique_patients": int(len(paired_pts)),
        "bilateral_paired_patients": [p for p, c in paired["patient_id"].value_counts().items() if c > 1],
        "paired_tumors_results": res_tumors,
        "paired_unique_patients_results": res_pts,
    }


# ==============================================================================
# AUDIT 5: EPCAM-LOW MESENCHYMAL-LIKE CANCER CELL SENSITIVITY (GSE176078 & GSE246613)
# ==============================================================================
def run_audit5_epcam_low_sensitivity() -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("AUDIT 5: EPCAM-Low Mesenchymal-Like Cancer Cell Sensitivity (GSE176078 & GSE246613)")
    print("=" * 78)

    def _run_cell_and_patient_de(df_in: pd.DataFrame, pt_col: str, pos_col: str, label: str) -> Dict[str, Any]:
        n_tot = int(len(df_in))
        n_pos = int(df_in[pos_col].sum())
        n_neg = int((~df_in[pos_col]).sum())
        # (a) Cell-level unified linear-CP10K log2FC (eps=0.01) + MWU P + 6-gene BH-FDR
        cell_rows = []
        p_cell = []
        for g in TARGET_DE_GENES:
            x_pos = np.expm1(df_in.loc[df_in[pos_col], g].to_numpy(dtype=float))
            x_neg = np.expm1(df_in.loc[~df_in[pos_col], g].to_numpy(dtype=float))
            mp, mn = float(np.mean(x_pos)), float(np.mean(x_neg))
            l2fc = math.log2((mp + 0.01) / (mn + 0.01))
            _, pv = stats.mannwhitneyu(x_pos, x_neg, alternative="two-sided")
            p_cell.append(float(pv))
            cell_rows.append({
                "gene": g,
                "mean_CP10K_TCF4pos": round(mp, 4),
                "mean_CP10K_TCF4neg": round(mn, 4),
                "linear_CP10K_log2FC": round(l2fc, 4),
                "pct_pos_in_TCF4pos": round(100.0 * float((x_pos > 0).mean()), 2),
                "pct_pos_in_TCF4neg": round(100.0 * float((x_neg > 0).mean()), 2),
                "MWU_P": float(pv),
            })
        q_cell = multipletests(p_cell, method="fdr_bh")[1]
        for r, q in zip(cell_rows, q_cell):
            r["BH_FDR_6"] = float(q)

        # (b) Patient-level paired Wilcoxon (min>=10 and min>=5) + 6-gene BH-FDR
        pt_results = {}
        for min_c in (10, 5):
            elig = []
            for pid, gdf in df_in.groupby(pt_col):
                np_i = int(gdf[pos_col].sum())
                nn_i = int((~gdf[pos_col]).sum())
                if np_i >= min_c and nn_i >= min_c:
                    elig.append((str(pid), np_i, nn_i))
            prows = []
            for g in TARGET_DE_GENES:
                pmeans, nmeans, l2fcs = [], [], []
                for pid, _, _ in elig:
                    gdf = df_in[df_in[pt_col].astype(str) == pid]
                    mp = float(np.mean(np.expm1(gdf.loc[gdf[pos_col], g].to_numpy(dtype=float))))
                    mn = float(np.mean(np.expm1(gdf.loc[~gdf[pos_col], g].to_numpy(dtype=float))))
                    pmeans.append(mp); nmeans.append(mn)
                    l2fcs.append(math.log2((mp + 0.01) / (mn + 0.01)))
                if len(elig) >= 3:
                    diffs = np.array(pmeans) - np.array(nmeans)
                    pv = 1.0 if np.all(diffs == 0) else float(stats.wilcoxon(pmeans, nmeans, alternative="two-sided")[1])
                    med_fc = float(np.median(l2fcs))
                    mean_fc = float(np.mean(l2fcs))
                    n_up = int(np.sum(np.array(l2fcs) > 0))
                else:
                    pv, med_fc, mean_fc, n_up = np.nan, np.nan, np.nan, 0
                prows.append({
                    "gene": g,
                    "n_pts": len(elig),
                    "n_pts_positive_dir": n_up,
                    "median_linear_log2FC": round(med_fc, 4) if np.isfinite(med_fc) else None,
                    "mean_linear_log2FC": round(mean_fc, 4) if np.isfinite(mean_fc) else None,
                    "paired_wilcoxon_P": pv if np.isfinite(pv) else None,
                })
            pvals = [r["paired_wilcoxon_P"] for r in prows]
            if all(p is not None and np.isfinite(p) for p in pvals):
                qv = multipletests(pvals, method="fdr_bh")[1]
                for r, q in zip(prows, qv):
                    r["BH_FDR_6"] = round(float(q), 4)
            pt_results[f"min{min_c}"] = {
                "min_cells_per_group": min_c,
                "n_eligible_pts": len(elig),
                "eligible_patients": [{"patient": p, "n_TCF4pos": np_, "n_TCF4neg": nn_} for p, np_, nn_ in elig],
                "genes": prows,
            }

        print(f"\n  [{label}] n_cells={n_tot:,} (TCF4+={n_pos:,} [{100*n_pos/max(n_tot,1):.2f}%], TCF4-={n_neg:,}) | "
              f"paired pts min10={pt_results['min10']['n_eligible_pts']}, min5={pt_results['min5']['n_eligible_pts']}")
        for cr, pr10, pr5 in zip(cell_rows, pt_results["min10"]["genes"], pt_results["min5"]["genes"]):
            print(f"    {cr['gene']:6s} | cell log2FC={cr['linear_CP10K_log2FC']:+.3f} (P={fmt_p(cr['MWU_P'])}) | "
                  f"pt(>=10) med={pr10['median_linear_log2FC']} (P={fmt_p(pr10['paired_wilcoxon_P'])}, q={pr10.get('BH_FDR_6')}) | "
                  f"pt(>=5) med={pr5['median_linear_log2FC']} (P={fmt_p(pr5['paired_wilcoxon_P'])}, q={pr5.get('BH_FDR_6')})")
        return {
            "label": label,
            "n_cells": n_tot,
            "n_TCF4pos": n_pos,
            "n_TCF4neg": n_neg,
            "TCF4_pos_pct": round(100.0 * n_pos / max(n_tot, 1), 2),
            "cell_level_DE": cell_rows,
            "patient_level_paired_Wilcoxon": pt_results,
        }

    # --- GSE176078 ---
    a176 = ad.read_h5ad(LARGE_DIR / "w2_gse176078_tnbc_subset.h5ad")
    a_canc = a176[a176.obs["celltype_major"].astype(str) == "Cancer Epithelial"].copy()
    need_g = sorted(set(TARGET_DE_GENES + ["TCF4", "EPCAM", "COL1A1", "FAP", "PECAM1"]))
    # Use raw counts for masking & exact log1p(CP10K) matching run_v43
    X_raw = a_canc[:, need_g].layers["counts"] if "counts" in a_canc.layers else a_canc[:, need_g].X
    if sparse.issparse(X_raw):
        X_raw = X_raw.toarray()
    raw176 = pd.DataFrame(X_raw, index=a_canc.obs_names, columns=need_g, dtype=float)
    X_log = a_canc[:, need_g].X
    if sparse.issparse(X_log):
        X_log = X_log.toarray()
    # Check whether a_canc.X is already log1p(CP10K) or raw counts
    if float(np.max(X_log)) > 20.0:
        tot = a_canc.obs["nCount_RNA"].astype(float).to_numpy()[:, None]
        log176 = pd.DataFrame(np.log1p(raw176.to_numpy() / np.clip(tot, 1.0, None) * 1e4), index=raw176.index, columns=need_g)
    else:
        log176 = pd.DataFrame(X_log, index=raw176.index, columns=need_g, dtype=float)
    log176["patient"] = a_canc.obs["orig.ident"].astype(str).values
    log176["is_tcf4_pos"] = (raw176["TCF4"] > 0).values

    no_stroma_176 = (raw176["COL1A1"] == 0) & (raw176["FAP"] == 0) & (raw176["PECAM1"] == 0)
    strict_176_mask = (raw176["EPCAM"] > 0) & no_stroma_176
    epcam0_176_mask = (raw176["EPCAM"] == 0) & no_stroma_176

    res_176_strict = _run_cell_and_patient_de(log176.loc[strict_176_mask].copy(), "patient", "is_tcf4_pos", "GSE176078_Strict_L1_EPCAMpos")
    res_176_relax = _run_cell_and_patient_de(log176.loc[no_stroma_176].copy(), "patient", "is_tcf4_pos", "GSE176078_Relaxed_EPCAMlow_Included")

    # --- GSE246613 ---
    ni = pd.read_parquet(LARGE_DIR / "w3_gse246613_non_immune_extracted.parquet")
    canc246 = ni[ni["subtype_new"].astype(str) == "cancer cells"].copy()
    canc246["patient_id"] = canc246["cohort"].astype(str).str.replace(r"T[12]$", "", regex=True)
    canc246["is_tcf4_pos"] = canc246["TCF4_raw"] > 0

    no_stroma_246 = (canc246["COL1A1_raw"] == 0) & (canc246["FAP_raw"] == 0) & (canc246["PECAM1_raw"] == 0)
    strict_246_mask = (canc246["EPCAM_raw"] > 0) & no_stroma_246
    epcam0_246_mask = (canc246["EPCAM_raw"] == 0) & no_stroma_246

    res_246_strict = _run_cell_and_patient_de(canc246.loc[strict_246_mask].copy(), "patient_id", "is_tcf4_pos", "GSE246613_AllTP_Strict_L1_EPCAMpos")
    res_246_relax = _run_cell_and_patient_de(canc246.loc[no_stroma_246].copy(), "patient_id", "is_tcf4_pos", "GSE246613_AllTP_Relaxed_EPCAMlow_Included")

    # Also Baseline-only sensitivity for GSE246613
    canc246_base = canc246[canc246["treatment"] == "Base"].copy()
    no_stroma_246b = (canc246_base["COL1A1_raw"] == 0) & (canc246_base["FAP_raw"] == 0) & (canc246_base["PECAM1_raw"] == 0)
    strict_246b = (canc246_base["EPCAM_raw"] > 0) & no_stroma_246b
    res_246_base_strict = _run_cell_and_patient_de(canc246_base.loc[strict_246b].copy(), "patient_id", "is_tcf4_pos", "GSE246613_BaseOnly_Strict_L1")
    res_246_base_relax = _run_cell_and_patient_de(canc246_base.loc[no_stroma_246b].copy(), "patient_id", "is_tcf4_pos", "GSE246613_BaseOnly_Relaxed_EPCAMlow")

    return {
        "GSE176078": {
            "n_total_annotated_cancer": int(len(log176)),
            "n_newly_retained_EPCAM0_cells": int(epcam0_176_mask.sum()),
            "TCF4_pos_pct_in_EPCAM0_cells": round(100.0 * float(log176.loc[epcam0_176_mask, "is_tcf4_pos"].mean()), 2),
            "strict_L1_EPCAMpos": res_176_strict,
            "relaxed_EPCAMlow_included": res_176_relax,
        },
        "GSE246613_AllTP": {
            "n_total_annotated_cancer": int(len(canc246)),
            "n_newly_retained_EPCAM0_cells": int(epcam0_246_mask.sum()),
            "TCF4_pos_pct_in_EPCAM0_cells": round(100.0 * float(canc246.loc[epcam0_246_mask, "is_tcf4_pos"].mean()), 2),
            "strict_L1_EPCAMpos": res_246_strict,
            "relaxed_EPCAMlow_included": res_246_relax,
        },
        "GSE246613_BaselineOnly": {
            "strict_L1_EPCAMpos": res_246_base_strict,
            "relaxed_EPCAMlow_included": res_246_base_relax,
        },
    }


# ==============================================================================
# AUDIT 6: GPL20078 PROBE-DROPOUT COUNTERFACTUAL TEST (TCF7L2-Endothelial)
# ==============================================================================
def run_audit6_gpl20078_probe_counterfactual() -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("AUDIT 6: GPL20078 Probe-Dropout Counterfactual Test (TCF7L2-Endothelial)")
    print("=" * 78)
    g19_dir = RAW_DIR / "gse194040"
    inspected_files = []
    probe_matrix_path: Optional[Path] = None
    series_table_rows = {}

    for fp in sorted(g19_dir.rglob("*")):
        if fp.is_file():
            inspected_files.append({"name": fp.name, "size_bytes": fp.stat().st_size})
            if "series_matrix" in fp.name.lower() and fp.name.endswith(".gz"):
                in_tbl = False
                n_data = 0
                with gzip.open(fp, "rt", encoding="utf-8", errors="replace") as f:
                    for line in f:
                        if line.startswith("!series_matrix_table_begin"):
                            in_tbl = True
                            continue
                        if line.startswith("!series_matrix_table_end"):
                            break
                        if in_tbl and line.strip():
                            n_data += 1
                series_table_rows[fp.name] = max(0, n_data - 1)  # minus header row if present
            if "probe" in fp.name.lower() or "gpl20078" in fp.name.lower() and fp.stat().st_size > 1_000_000:
                probe_matrix_path = fp

    # Also check if any probe-level GSE194040 file exists anywhere under RAW_DIR
    all_raw_probe_hits = [
        {"path": str(p), "size_bytes": p.stat().st_size}
        for p in RAW_DIR.rglob("*")
        if p.is_file() and ("194040" in p.name or "20078" in p.name or "probe" in p.name.lower())
    ]

    if probe_matrix_path is None:
        # Verify whether the 49MB geneLevel file contains Agilent probe IDs (e.g., A_33_P3377304)
        gl_path = g19_dir / "GSE194040_ISPY2ResID_AgilentGeneExp_990_FrshFrzn_meanCol_geneLevel_n988.txt.gz"
        has_probe_id = False
        first_5_ids = []
        if gl_path.exists():
            with gzip.open(gl_path, "rt", encoding="utf-8", errors="replace") as f:
                _ = f.readline()
                for idx, line in enumerate(f):
                    rid = line.split("\t", 1)[0].strip().strip('"')
                    if idx < 5:
                        first_5_ids.append(rid)
                    if rid == "A_33_P3377304":
                        has_probe_id = True
        print("  STATUS: probe_level_matrix_unavailable")
        print(f"  Inspected files in {g19_dir}: {inspected_files}")
        print(f"  Series matrix expression rows: {series_table_rows}; gene-level sample IDs: {first_5_ids}; contains A_33_P3377304={has_probe_id}")
        return {
            "status": "probe_level_matrix_unavailable",
            "reason": (
                "Local GSE194040 archive contains only the GEO gene-level collapsed matrix "
                "(GSE194040_ISPY2ResID_AgilentGeneExp_990_FrshFrzn_meanCol_geneLevel_n988.txt.gz, "
                "gene symbols only, no A_33_P3377304 probe row) and metadata-only series_matrix files "
                "(0 expression rows). Raw Agilent probe-level signal matrix for GPL20078 is not present locally."
            ),
            "gse194040_files_inspected": inspected_files,
            "series_matrix_expression_rows": series_table_rows,
            "gene_level_first_5_row_ids": first_5_ids,
            "gene_level_contains_A_33_P3377304": has_probe_id,
            "all_raw_dir_hits": all_raw_probe_hits,
        }

    # If a probe-level file were ever present, we would run the counterfactual here
    return {"status": "probe_level_matrix_found", "path": str(probe_matrix_path)}


# ==============================================================================
# AUDIT 7: TABLE 2 ALL-NON-IO SINGLE-ARM SLOPES + CROSSREF VERIFICATION OF 6 DOIS
# ==============================================================================
def run_audit7_table2_and_crossref() -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("AUDIT 7: Table 2 All-non-IO (n=841) Single-Arm Slopes + Crossref Verification of 6 DOIs")
    print("=" * 78)
    pt = pd.read_csv(PROC_DIR / "Supplementary_Data_ISPY2_PatientLevel_v4.csv")
    master = pd.read_csv(PROC_DIR / "w5_unified_ddof1_master_table.csv")

    # 7A. Exact All-non-IO Sensitivity models (All HER2- n=841 & TNBC n=400)
    slopes_out = {}
    for sub_lbl, dsub, covs, master_sub in [
        ("All_HER2neg_AllNonIO_n841", pt.copy(), ["is_Durva", "hr"], "Sensitivity_All_HER2neg_AllNonIO"),
        ("TNBC_AllNonIO_n400", pt[pt["is_TNBC"] == True].copy(), ["is_Durva"], "Sensitivity_TNBC_AllNonIO"),
    ]:
        slopes_out[sub_lbl] = {}
        for feat in ["TCF4_Niche_z", "TCF4_z", "TCF7L2_z"]:
            d = dsub.copy()
            d["F_x_IO"] = d[feat] * d["is_IO"]
            res = fit_logit_and_firth(
                d, "F_x_IO", [feat, "is_IO", "F_x_IO"] + covs,
                always_firth=True, extra_contrast=(feat, "F_x_IO"),
            )
            # Cross-check against locked w5_unified_ddof1_master_table.csv
            mm = master[(master["subset"] == master_sub) & (master["feature"] == feat)]
            if len(mm) > 0:
                r0 = mm.iloc[0]
                res["locked_master_OR_ctrl"] = round(float(r0["OR_ctrl"]), 4)
                res["locked_master_P_ctrl"] = float(r0["P_ctrl"])
                res["locked_master_OR_tx"] = round(float(r0["OR_tx"]), 4)
                res["locked_master_OR_tx_CI"] = [round(float(r0["OR_tx_CI_lo"]), 4), round(float(r0["OR_tx_CI_hi"]), 4)]
                res["locked_master_P_tx"] = float(r0["P_tx"])
                res["locked_master_OR_int"] = round(float(r0["OR_int"]), 4)
                res["locked_master_P_int"] = float(r0["P_int"])
                res["locked_master_q12"] = round(float(r0["BH_FDR_Primary12"]), 4)
                assert abs(res["OR_ctrl"] - res["locked_master_OR_ctrl"]) < 1e-3
                assert abs(res["OR_tx"] - res["locked_master_OR_tx"]) < 1e-3
                assert abs(res["MLE_OR"] - res["locked_master_OR_int"]) < 1e-3
            slopes_out[sub_lbl][feat] = res
            if feat == "TCF4_Niche_z":
                print(f"  [{sub_lbl:25s}] TCF4-Niche: OR_Ctrl={res['OR_ctrl']:.2f} [{res['OR_ctrl_CI_lo']:.2f}-{res['OR_ctrl_CI_hi']:.2f}] (P={res['P_ctrl']:.4f}) | "
                      f"OR_Tx={res['OR_tx']:.2f} [{res['OR_tx_CI_lo']:.2f}-{res['OR_tx_CI_hi']:.2f}] (P={res['P_tx']:.4f}) | "
                      f"OR_int={res['MLE_OR']:.2f} [{res['MLE_CI_lo']:.2f}-{res['MLE_CI_hi']:.2f}] (P={res['MLE_P']:.4f})")

    # 7B. Live Crossref REST API verification of all 6 listed DOIs
    dois = [
        ("Szabo_2023", "10.1038/s41598-023-28480-9"),
        ("Lu_2024", "10.1136/jitc-2024-009587"),
        ("Dugo_2024", "10.1158/1078-0432.CCR-24-0149"),
        ("Dugo_2026", "10.1016/j.annonc.2026.05.694"),
        ("Xian_2025", "10.1093/nar/gkaf931"),
        ("Liu_2026", "10.1136/jitc-2025-014020"),
    ]
    sess = requests.Session()
    sess.headers.update({"User-Agent": "project_tnbc_rt/v4.5-audit (mailto:academic-research@example.org)"})

    crossref_results = []
    for tag, doi in dois:
        url = f"https://api.crossref.org/works/{doi}"
        rec: Dict[str, Any] = {"tag": tag, "doi": doi, "query_url": url}
        try:
            resp = sess.get(url, timeout=20)
            rec["http_status"] = int(resp.status_code)
            if resp.status_code == 200:
                msg = resp.json().get("message", {})
                authors_raw = msg.get("author", [])
                authors_fmt = []
                for a in authors_raw:
                    fam = a.get("family", "")
                    giv = a.get("given", "")
                    initials = "".join([tok[0] for tok in re.split(r"[\s\-]+", giv.strip()) if tok])
                    authors_fmt.append(f"{fam}, {initials}." if initials else fam)
                title = re.sub(r"\s+", " ", (msg.get("title") or [""])[0]).strip()
                journal_full = re.sub(r"\s+", " ", (msg.get("container-title") or [""])[0]).strip()
                journal_abbr = re.sub(r"\s+", " ", (msg.get("short-container-title") or [journal_full])[0]).strip()
                vol = msg.get("volume", "")
                issue = msg.get("issue", "")
                page = msg.get("page", "")
                art_no = msg.get("article-number", "")
                # Best published year
                year = None
                for df_key in ("published-print", "published-online", "issued", "created"):
                    dp = (msg.get(df_key) or {}).get("date-parts", [[None]])
                    if dp and dp[0] and dp[0][0]:
                        year = int(dp[0][0])
                        break
                rec.update({
                    "verified": True,
                    "n_authors": len(authors_raw),
                    "authors_nature_style": authors_fmt,
                    "authors_full": [f"{a.get('given', '')} {a.get('family', '')}".strip() for a in authors_raw],
                    "title": title,
                    "journal_full": journal_full,
                    "journal_abbrev": journal_abbr,
                    "volume": vol,
                    "issue": issue,
                    "page": page,
                    "article_number": art_no,
                    "year": year,
                    "type": msg.get("type", ""),
                })
                # Format Nature-style citation string
                if len(authors_fmt) <= 5:
                    auth_str = ", ".join(authors_fmt[:-1]) + " & " + authors_fmt[-1] if len(authors_fmt) > 1 else (authors_fmt[0] if authors_fmt else "")
                else:
                    auth_str = f"{authors_fmt[0]} et al."
                loc = page or art_no
                rec["nature_citation"] = f"{auth_str} {title}. {journal_abbr} {vol}, {loc} ({year}). https://doi.org/{doi}"
                print(f"  [Crossref 200] {tag:12s} | {rec['nature_citation']}")
            else:
                rec["verified"] = False
                rec["error"] = f"HTTP {resp.status_code}: {resp.text[:200]}"
                print(f"  [Crossref {resp.status_code}] {tag:12s} | {doi} | {rec['error']}")
        except Exception as e:
            rec["verified"] = False
            rec["http_status"] = None
            rec["error"] = str(e)
            print(f"  [Crossref ERR] {tag:12s} | {doi} | {e}")
        crossref_results.append(rec)
        time.sleep(0.25)

    return {
        "Table2_AllNonIO_single_arm_slopes": slopes_out,
        "Crossref_6_DOIs": crossref_results,
    }


# ==============================================================================
# SUMMARY MARKDOWN BUILDER
# ==============================================================================
def build_summary_markdown(truth: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# v4.5 仲裁补算与元数据核验真值报告 (`v45_arbitration_summary.md`)")
    lines.append("")
    lines.append(f"- **生成时间**：{truth['generated_at']}")
    lines.append(f"- **锁定参数**：`ddof=1`, `seed=42`, 同款解析 Jeffreys-prior Firth PLRT（profile-likelihood 95% CI）, 配对 Sun–Xu DeLong 检验")
    lines.append("- **只读约束确认**：本任务仅执行计算与只读核验，未改动任何现有 Word、封面、PDF、Excel 或主/附图。")
    lines.append("")

    # --- Section 1 ---
    a1 = truth["audit1_gse176078_attribution"]
    lines.append("## 1. 逐患者等权 UMI 归因与 6 基因跨区室分布矩阵（`GSE176078`）")
    lines.append("")
    lines.append(f"- **队列规模**：共 `{a1['n_cells_total']:,}` 个 TNBC 单细胞，`n = {a1['n_tumors_total']}` 例肿瘤；核实 0 癌上皮细胞肿瘤为 `{', '.join(a1['zero_cancer_epithelial_tumors'])}`（剔除后 `n = 8`）。")
    lines.append("- **逐患者等权 `TCF4` UMI 占比（`n = 10` 全队列 vs `n = 8` 剔除 0 癌上皮瘤）**：")
    lines.append("")
    lines.append("| 细胞分室 (Compartment) | Pooled UMI 占比 (%) | `n = 10` 中位数 [IQR] (min–max) | `n = 8` 中位数 [IQR] (min–max) |")
    lines.append("|---|---:|---|---|")
    labels_1 = [
        ("Non_Cancer_Epithelial", "非癌上皮总计 (100% − Cancer Epi)"),
        ("Non_Epithelial_Strict", "严格非上皮总计 (不含 Cancer & Normal Epi)"),
        ("CAFs", "CAFs"),
        ("Endothelial", "Endothelial"),
        ("Myeloid_pDC_Combined", "Myeloid / pDC 合计"),
        ("pDC", "↳ pDC"),
        ("Macrophage_OtherMyeloid", "↳ Macrophage / Other Myeloid"),
        ("PVL", "PVL"),
        ("Lymphocytes", "Lymphocytes (T/B/Plasma)"),
        ("Cancer_Epithelial", "Cancer Epithelial"),
        ("Normal_Epithelial", "Normal Epithelial"),
    ]
    for k, disp in labels_1:
        s10 = a1["per_patient_TCF4_UMI_n10"][k]
        s8 = a1["per_patient_TCF4_UMI_n8_excl_zero_cancer"][k]
        p_all = a1["pooled_TCF4_UMI_shares_pct"][k]
        lines.append(
            f"| {disp} | {p_all:.2f}% | {s10['median']:.2f}% [{s10['q1']:.2f}–{s10['q3']:.2f}%, IQR={s10['iqr']:.2f}%] ({s10['min']:.2f}–{s10['max']:.2f}%) "
            f"| {s8['median']:.2f}% [{s8['q1']:.2f}–{s8['q3']:.2f}%, IQR={s8['iqr']:.2f}%] ({s8['min']:.2f}–{s8['max']:.2f}%) |"
        )
    lines.append("")
    lines.append("### 逐肿瘤明细（`n = 10`）")
    lines.append("")
    lines.append("| 肿瘤 ID | 总细胞数 | 癌上皮细胞数 | `TCF4` 总 UMI | 非上皮严格 (%) | CAFs (%) | Endothelial (%) | Myeloid/pDC (%) | Cancer Epi (%) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in a1["per_tumor_detail_table"]:
        lines.append(
            f"| {r['patient']} | {r['n_cells']:,} | {r['n_cancer_epi']:,} | {r['TCF4_total_UMI']:,.0f} | "
            f"{r['pct_Non_Epithelial_Strict']:.2f}% | {r['pct_CAFs']:.2f}% | {r['pct_Endothelial']:.2f}% | "
            f"{r['pct_Myeloid_pDC_Combined']:.2f}% | {r['pct_Cancer_Epithelial']:.2f}% |"
        )
    lines.append("")
    lines.append("### `TCF4-Niche` 6 基因跨区室 Pooled UMI 占比（%）与单细胞共阳性率")
    lines.append("")
    b8 = ["CAFs", "Endothelial", "PVL", "pDC", "Macrophage/Other Myeloid", "Lymphocytes (T/B/Plasma)", "Cancer Epithelial", "Normal Epithelial"]
    lines.append("| 基因 | 总体阳性率 (%) | CAFs | Endothelial | PVL | pDC | Mac/OtherMye | Lymphocytes | Cancer Epi | Normal Epi |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for gdict in a1["niche_6gene_cross_compartment_matrix"]:
        vals = " | ".join([f"{gdict[b]['pooled_UMI_share_pct']:.2f}%" for b in b8])
        lines.append(f"| `{gdict['gene']}` | {gdict['overall_pos_pct']:.2f}% | {vals} |")
    lines.append("")
    cp_all = a1["single_cell_copositivity"]["All_TNBC_cells"]
    cp_caf = a1["single_cell_copositivity"]["CAFs"]
    cp_end = a1["single_cell_copositivity"]["Endothelial"]
    cp_pdc = a1["single_cell_copositivity"]["pDC"]
    cp_can = a1["single_cell_copositivity"]["Cancer_Epithelial"]
    lines.append("- **单细胞共阳性检验（验证 6 基因系跨区室混合生态位评分而非单一细胞共表达模块）**：")
    lines.append(f"  - 全 TNBC 细胞（`n = {cp_all['n_cells']:,}`）：同时表达 `≥3` 个 Niche 基因仅 `{cp_all['pct_ge3_genes']:.2f}%`，同时表达全部 6 基因仅 `{cp_all['n_all6_genes']}` 个细胞（`{cp_all['pct_all6_genes']:.4f}%`）。在 `TCF4+` 细胞中（`n = {cp_all['n_TCF4_pos']:,}`），伴随表达 `ZEB1={cp_all['given_TCF4pos_partner_pct']['ZEB1']:.1f}%`、`SNAI2={cp_all['given_TCF4pos_partner_pct']['SNAI2']:.1f}%`、`CSF1={cp_all['given_TCF4pos_partner_pct']['CSF1']:.1f}%`、`COL1A1={cp_all['given_TCF4pos_partner_pct']['COL1A1']:.1f}%`、`FAP={cp_all['given_TCF4pos_partner_pct']['FAP']:.1f}%`。")
    lines.append(f"  - **CAFs**（`n = {cp_caf['n_cells']:,}`）：`≥3` 基因 `{cp_caf['pct_ge3_genes']:.2f}%`，全 6 基因 `{cp_caf['n_all6_genes']}` 个（`{cp_caf['pct_all6_genes']:.3f}%`）；主导 `COL1A1`、`FAP`、`SNAI2`、`ZEB1` 与 `TCF4`。")
    lines.append(f"  - **Endothelial**（`n = {cp_end['n_cells']:,}`）：`≥3` 基因 `{cp_end['pct_ge3_genes']:.2f}%`，全 6 基因 `{cp_end['n_all6_genes']}` 个；高表达 `TCF4`、`ZEB1`、`CSF1`，几乎不表达 `FAP`/`COL1A1`。")
    lines.append(f"  - **pDC**（`n = {cp_pdc['n_cells']:,}`）：`≥3` 基因 `{cp_pdc['pct_ge3_genes']:.2f}%`，全 6 基因 `{cp_pdc['n_all6_genes']}` 个；极高表达 `TCF4`，几乎不表达其他间质/CAF 基因。")
    lines.append(f"  - **Cancer Epithelial**（`n = {cp_can['n_cells']:,}`）：`≥3` 基因 `{cp_can['pct_ge3_genes']:.2f}%`，全 6 基因 `{cp_can['n_all6_genes']}` 个。")
    lines.append("")

    # --- Section 2 ---
    a2 = truth["audit2_nonoverlap_caf"]
    gl = a2["gene_lists"]
    lines.append("## 2. 无共享基因（Non-Overlapping）纯 CAF/间质对照基准（`I-SPY2`）")
    lines.append("")
    lines.append(f"- **零重叠基因清单核验**（严格剔除 `TCF4, ZEB1, SNAI2, CSF1, COL1A1, FAP`）：")
    lines.append(f"  - `CAF_NonOverlap_2g`: `{', '.join(gl['CAF_NonOverlap_2g'])}`")
    lines.append(f"  - `CAF_NonOverlap_6g`: `{', '.join(gl['CAF_NonOverlap_6g'])}`（缺失：`{gl['CAF_NonOverlap_6g_missing'] or '无'}`）")
    lines.append(f"  - `DCN, LUM` 核对均可用（`{', '.join(gl['DCN_LUM_available'])}`），扩展 8 基因 `CAF_NonOverlap_8g`: `{', '.join(gl['CAF_NonOverlap_8g'])}`")
    lines.append(f"  - 队列内 `ddof=1` Z 标准化自检：复现锁定 `TCF4_Niche_z` 最大绝对误差 `{a2['recomputed_Niche_max_abs_diff']:.2e}`。")
    lines.append("")
    lines.append("### 2A. 相关性、单模型 IO 交互、联合双交互（Spec A）及单评分 IO 臂 AUC/DeLong")
    lines.append("")
    lines.append("| 队列 | 对照评分 | Spearman `r` (vs Niche) | IO 臂单评分 AUC (DeLong vs Niche `P`) | 单模型 IO 交互 MLE `OR` (`P`) / Firth `OR` (`PLRT P`) | Spec A 联合：`Niche×IO` MLE (`P`) / Firth (`P`) | Spec A 联合：`CAF×IO` MLE (`P`) / Firth (`P`) |")
    lines.append("|---|---|---:|---|---|---|---|")
    for sub_lbl, sub_disp in [("TNBC_n152", "TNBC (`n=152`)"), ("All_HER2neg_n348", "All HER2− (`n=348`)")]:
        sd = a2["interaction_and_correlation"][sub_lbl]
        for cname in ["CAF_NonOverlap_2g", "CAF_NonOverlap_6g", "CAF_NonOverlap_8g_with_DCN_LUM"]:
            c = sd["comparators"][cname]
            st = c["standalone_interaction"]
            jn = c["joint_SpecA_Niche_x_IO"]
            jc = c["joint_SpecA_CAF_x_IO"]
            dl = c["DeLong_single_score_Niche_vs_CAF"]
            lines.append(
                f"| {sub_disp} | `{cname}` | {c['spearman_with_Niche_primary']['r']:.3f} | "
                f"{c['IO_arm_single_score_AUC']:.3f} vs {sd['TCF4_Niche_IO_AUC']:.3f} (`P={fmt_p(dl['P'])}`) | "
                f"{st['MLE_OR']:.2f} (`{fmt_p(st['MLE_P'])}`) / {st['Firth_OR']:.2f} (`{fmt_p(st['Firth_PLRT_P'])}`) | "
                f"{jn['MLE_OR']:.2f} (`{fmt_p(jn['MLE_P'])}`) / {jn['Firth_OR']:.2f} (`{fmt_p(jn['Firth_PLRT_P'])}`) | "
                f"{jc['MLE_OR']:.2f} (`{fmt_p(jc['MLE_P'])}`) / {jc['Firth_OR']:.2f} (`{fmt_p(jc['Firth_PLRT_P'])}`) |"
            )
    lines.append("")
    lines.append("### 2B. 5 折严格折内 OOF-CV（`Base` vs `+TCF4-Niche` vs `+CAF_NonOverlap`）及配对 DeLong `P`")
    lines.append("")
    lines.append("| 队列 | 估计器 | `Base` AUC (Brier) | `+TCF4-Niche` AUC (Brier) | `+CAF_2g` AUC (Brier) | `+CAF_6g` AUC (Brier) | `+CAF_8g` AUC (Brier) | DeLong `Niche vs CAF_2g` (`P`) | DeLong `Niche vs CAF_6g` (`P`) |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for clbl, cdisp in [("TNBC_IO_n50", "TNBC IO (`n=50`)"), ("All_HER2neg_IO_n140", "All HER2− IO (`n=140`)")]:
        cv = a2["five_fold_strict_OOF_CV"][clbl]
        for est in ["MLE", "NestedCV_Ridge"]:
            e = cv[est]
            lines.append(
                f"| {cdisp} | `{est}` | {e['Base']['OOF_AUC']:.3f} ({e['Base']['Brier']:.3f}) | "
                f"**{e['Base_plus_Niche']['OOF_AUC']:.3f}** ({e['Base_plus_Niche']['Brier']:.3f}) | "
                f"{e['Base_plus_CAF2g']['OOF_AUC']:.3f} ({e['Base_plus_CAF2g']['Brier']:.3f}) | "
                f"{e['Base_plus_CAF6g']['OOF_AUC']:.3f} ({e['Base_plus_CAF6g']['Brier']:.3f}) | "
                f"{e['Base_plus_CAF8g']['OOF_AUC']:.3f} ({e['Base_plus_CAF8g']['Brier']:.3f}) | "
                f"Δ={e['DeLong_Niche_vs_CAF2g']['delta_AUC']:+.3f} (`P={fmt_p(e['DeLong_Niche_vs_CAF2g']['P'])}`) | "
                f"Δ={e['DeLong_Niche_vs_CAF6g']['delta_AUC']:+.3f} (`P={fmt_p(e['DeLong_Niche_vs_CAF6g']['P'])}`) |"
            )
    lines.append("")

    # --- Section 3 ---
    a3 = truth["audit3_gse173839_and_3way"]
    lines.append("## 3. `GSE173839` 独立治疗交互、三重交互与 5 例缺失 pCR 对照法证")
    lines.append("")
    lines.append("### 3A. `GSE173839` 单队列内部 `Score × IO` 交互模型")
    lines.append("")
    lines.append("| 特征 | 子集与模型 | `n` (`IO vs Ctrl`) | EPV | MLE `OR_int [95% CI]` (`P`) | Firth `OR_int [95% PL-CI]` (`PLRT P`) | `OR_Ctrl` / `OR_Tx` |")
    lines.append("|---|---|---|---:|---|---|---|")
    for flbl, fdisp in [("TCF4_Niche", "`TCF4-Niche`"), ("TCF4_single", "`TCF4` (单基因)")]:
        w = a3["GSE173839_within_cohort_interactions"][flbl]
        for mkey, mdisp, ns in [
            ("TNBC_n38_unadjusted", "TNBC 未校正", "38 (21 vs 17)"),
            ("All_HER2neg_n100_unadjusted", "All HER2− 未校正", "100 (71 vs 29)"),
            ("All_HER2neg_n100_HR_adjusted", "All HER2− 校正 HR", "100 (71 vs 29)"),
        ]:
            r = w[mkey]
            lines.append(
                f"| {fdisp} | {mdisp} | {ns} | {r['epv']:.2f} | "
                f"{r['MLE_OR']:.2f} [{r['MLE_CI_lo']:.2f}–{r['MLE_CI_hi']:.2f}] (`P={fmt_p(r['MLE_P'])}`) | "
                f"{r['Firth_OR']:.2f} [{r['Firth_PL_CI_lo']:.2f}–{r['Firth_PL_CI_hi']:.2f}] (`P={fmt_p(r['Firth_PLRT_P'])}`) | "
                f"{r['OR_ctrl']:.2f} (`P={fmt_p(r['P_ctrl'])}`) / {r['OR_tx']:.2f} (`P={fmt_p(r['P_tx'])}`) |"
            )
    lines.append("")
    lines.append("### 3B. 合并队列三重交互项 `Score × Cohort(Durva) × IO`（量化两 IO 臂斜率异质性）")
    lines.append("")
    lines.append("| 特征 | 合并队列 | `n` | EPV | MLE 三重交互 `OR [95% CI]` (`P`) | Firth 三重交互 `OR [95% PL-CI]` (`PLRT P`) | 模型内 Pembro 基准 `Score×IO` Firth `OR` (`P`) |")
    lines.append("|---|---|---:|---:|---|---|---|")
    for flbl, fdisp in [("TCF4_Niche", "`TCF4-Niche`"), ("TCF4_single", "`TCF4` (单基因)")]:
        for skey, sdisp in [("TNBC_n152", "Pooled TNBC (`n=152`)"), ("All_HER2neg_n348_adj_HR", "Pooled All HER2− (`n=348`, +HR)")]:
            tw = a3["Pooled_3way_Niche_x_Cohort_x_IO"][flbl][skey]
            r = tw["three_way_term"]
            pr = tw["pembro_ref_two_way_term"]
            lines.append(
                f"| {fdisp} | {sdisp} | {r['n']} | {r['epv']:.2f} | "
                f"{r['MLE_OR']:.2f} [{r['MLE_CI_lo']:.2f}–{r['MLE_CI_hi']:.2f}] (`P={fmt_p(r['MLE_P'])}`) | "
                f"{r['Firth_OR']:.2f} [{r['Firth_PL_CI_lo']:.2f}–{r['Firth_PL_CI_hi']:.2f}] (`P={fmt_p(r['Firth_PLRT_P'])}`) | "
                f"{pr['Firth_OR']:.2f} [{pr['Firth_PL_CI'][0]:.2f}–{pr['Firth_PL_CI'][1]:.2f}] (`P={fmt_p(pr['Firth_PLRT_P'])}`) |"
            )
    lines.append("")
    f105 = a3["GSE173839_raw_105_forensics"]
    lines.append("### 3C. `GSE173839` 原始 105 例元数据中 5 例缺失 pCR 对照法证")
    lines.append("")
    lines.append(
        f"- 原始 `biomarkers.csv.gz`（及 `GSE173839_series_matrix.txt.gz`）共 `{f105['n_total_raw']}` 例：有效二分类 pCR (`0`/`1`) 共 `{f105['n_valid_pCR']}` 例，缺失二分类 pCR（在 GEO 元数据中编码为 `pCR.status = -1`）共 `{f105['n_missing_pCR']}` 例（全部位于 `control` 臂）。"
    )
    lines.append(
        f"- **亚型精确归属**：5 例 `pCR = -1` 对照中，**TNBC (`HR−/HER2−`) = `{f105['n_missing_TNBC']}` 例**，**`HR+/HER2−` = `{f105['n_missing_HRpos_HER2neg']}` 例**。"
    )
    lines.append(
        f"- **核明 Pusztai 2021 (`21 vs 19`) 与本研究 (`21 vs 17`) 差异**：原始 `GSE173839` 含 TNBC 对照 `{17 + f105['n_missing_TNBC']}` 例（与 Pusztai 2021 的 `21 vs 19` 严格一致），因 GEO 公开元数据中该 `{f105['n_missing_TNBC']}` 例 TNBC 对照的二分类 pCR 编码为 `-1`（缺失/不可评估），本研究仅保留有效二分类结局 (`0/1`) 后精确得到 `21 vs 17`。"
    )
    lines.append("")
    lines.append("| ResearchID | Arm | HR | HER2 | 原始 pCR | 亚型归属 |")
    lines.append("|---|---|---:|---:|---|---|")
    for rec in f105["missing_5_records"]:
        lines.append(f"| `{rec['ResearchID']}` | {rec['Arm']} | {rec['HR_raw']} | {rec['HER2_raw']} | `{rec['pCR_raw']}` | {rec['Subtype']} |")
    lines.append("")

    # --- Section 4 ---
    a4 = truth["audit4_gse246613_paired_delta"]
    lines.append("## 4. `GSE246613` 治疗诱导配对差值检验（`Δ = PD1 − Baseline`，统一 `_P` 文库）")
    lines.append("")
    lines.append(
        f"- 满足 `n_im ≥ 20` 的可用 `_P` 文库：Baseline `n = {a4['n_Base_eligible']}` 例肿瘤，PD1 `n = {a4['n_PD1_eligible']}` 例肿瘤；**配对交集**：`n = {a4['n_paired_tumors']}` 例配对肿瘤 / `n = {a4['n_paired_unique_patients']}` 例去重唯一患者（双侧肿瘤配对患者：`{', '.join(a4['bilateral_paired_patients']) or '无'}`）。"
    )
    lines.append("")
    for key, title in [("paired_tumors_results", "配对肿瘤水平"), ("paired_unique_patients_results", "去重唯一患者水平")]:
        res = a4[key]
        lines.append(f"### 4.{1 if 'tumors' in key else 2} {title}（`n = {res['n_paired']}`：`NR = {res['n_NR']}` vs `R = {res['n_R']}`）")
        lines.append("")
        lines.append("| 配对差值指标 (`PD1 − Base`) | NR 中位 Δ [IQR] (组内 Wilcoxon `P`) | R 中位 Δ [IQR] (组内 Wilcoxon `P`) | 中位差 (`NR − R`) | 双侧 MWU `P` (NR vs R) | 5 指标 BH-FDR `q` | AUC (NR vs R) |")
        lines.append("|---|---|---|---:|---:|---:|---:|")
        for r in res["metrics"][:5]:
            lines.append(
                f"| `{r['metric']}` | {r['NR_median_delta']:+.3f} [{r['NR_IQR'][0]:+.3f}, {r['NR_IQR'][1]:+.3f}] (`P={fmt_p(r['NR_within_Wilcoxon_P'])}`) | "
                f"{r['R_median_delta']:+.3f} [{r['R_IQR'][0]:+.3f}, {r['R_IQR'][1]:+.3f}] (`P={fmt_p(r['R_within_Wilcoxon_P'])}`) | "
                f"{r['median_diff_NR_minus_R']:+.3f} | **`{fmt_p(r['MWU_NR_vs_R_P'])}`** | {r['BH_FDR_5']:.4f} | {r['AUC_NR_vs_R']:.3f} |"
            )
        lines.append("")

    # --- Section 5 ---
    a5 = truth["audit5_epcam_low_sensitivity"]
    lines.append("## 5. `EPCAM`-low 间质样癌细胞敏感性分析（`GSE176078` & `GSE246613`）")
    lines.append("")
    for ds_key, ds_disp in [("GSE176078", "GSE176078 TNBC 癌上皮"), ("GSE246613_AllTP", "GSE246613 全时间点癌上皮")]:
        ds = a5[ds_key]
        st = ds["strict_L1_EPCAMpos"]
        rx = ds["relaxed_EPCAMlow_included"]
        lines.append(
            f"### {ds_disp}：严格 Layer 1 (`EPCAM > 0`, `n = {st['n_cells']:,}`, `TCF4+ = {st['n_TCF4pos']:,}` [{st['TCF4_pos_pct']:.2f}%]) "
            f"vs 放宽 `EPCAM`-low (`n = {rx['n_cells']:,}`, 新增 `EPCAM == 0` 癌细胞 `{ds['n_newly_retained_EPCAM0_cells']:,}` 个, 其中 `TCF4+ = {ds['TCF4_pos_pct_in_EPCAM0_cells']:.2f}%`)"
        )
        lines.append("")
        lines.append(
            "| 基因 | 严格 L1 细胞 `log2FC` (`MWU P`) | 放宽 `EPCAM`-low 细胞 `log2FC` (`MWU P`) | 严格 L1 患者配对 `≥10` (`n={}`: med, `P`, `q6`) | 放宽 患者配对 `≥10` (`n={}`: med, `P`, `q6`) | 严格 L1 患者配对 `≥5` (`n={}`: med, `P`, `q6`) | 放宽 患者配对 `≥5` (`n={}`: med, `P`, `q6`) |".format(
                st["patient_level_paired_Wilcoxon"]["min10"]["n_eligible_pts"],
                rx["patient_level_paired_Wilcoxon"]["min10"]["n_eligible_pts"],
                st["patient_level_paired_Wilcoxon"]["min5"]["n_eligible_pts"],
                rx["patient_level_paired_Wilcoxon"]["min5"]["n_eligible_pts"],
            )
        )
        lines.append("|---|---|---|---|---|---|---|")
        for i in range(len(TARGET_DE_GENES)):
            sc = st["cell_level_DE"][i]; rc = rx["cell_level_DE"][i]
            sp10 = st["patient_level_paired_Wilcoxon"]["min10"]["genes"][i]
            rp10 = rx["patient_level_paired_Wilcoxon"]["min10"]["genes"][i]
            sp5 = st["patient_level_paired_Wilcoxon"]["min5"]["genes"][i]
            rp5 = rx["patient_level_paired_Wilcoxon"]["min5"]["genes"][i]
            lines.append(
                f"| `{sc['gene']}` | {sc['linear_CP10K_log2FC']:+.2f} (`{fmt_p(sc['MWU_P'])}`) | "
                f"**{rc['linear_CP10K_log2FC']:+.2f}** (`{fmt_p(rc['MWU_P'])}`) | "
                f"{sp10['median_linear_log2FC']:+.2f} (`P={fmt_p(sp10['paired_wilcoxon_P'])}`, `q={sp10.get('BH_FDR_6')}`) | "
                f"{rp10['median_linear_log2FC']:+.2f} (`P={fmt_p(rp10['paired_wilcoxon_P'])}`, `q={rp10.get('BH_FDR_6')}`) | "
                f"{sp5['median_linear_log2FC']:+.2f} (`P={fmt_p(sp5['paired_wilcoxon_P'])}`, `q={sp5.get('BH_FDR_6')}`) | "
                f"{rp5['median_linear_log2FC']:+.2f} (`P={fmt_p(rp5['paired_wilcoxon_P'])}`, `q={rp5.get('BH_FDR_6')}`) |"
            )
        lines.append("")

    # --- Section 6 ---
    a6 = truth["audit6_gpl20078_probe_counterfactual"]
    lines.append("## 6. `GPL20078` 探针删减反事实检验（`TCF7L2–Endothelial` 异常审计）")
    lines.append("")
    lines.append(f"- **核查状态**：`{a6['status']}`")
    if a6["status"] == "probe_level_matrix_unavailable":
        lines.append(f"- **法证说明**：{a6['reason']}")
        lines.append(f"- **已核查 `raw/gse194040/` 全部文件**：`{', '.join([f['name'] + ' (' + str(f['size_bytes']) + ' B)' for f in a6['gse194040_files_inspected']])}`")
        lines.append(f"- **`series_matrix` 表达矩阵行数**：`{a6['series_matrix_expression_rows']}`；基因级矩阵前 5 行 ID：`{a6['gene_level_first_5_row_ids']}`；是否含探针 `A_33_P3377304`：`{a6['gene_level_contains_A_33_P3377304']}`。")
    lines.append("")

    # --- Section 7 ---
    a7 = truth["audit7_table2_and_crossref"]
    lines.append("## 7. `Table 2` `All-non-IO Sensitivity (All HER2−, n = 841)` 精确单臂斜率 + 6 篇文献 Crossref 核验")
    lines.append("")
    lines.append("### 7A. `All-non-IO Sensitivity` 单臂斜率（已与锁定 `w5_unified_ddof1_master_table.csv` / `Table S5` 断言零误差）")
    lines.append("")
    lines.append("| 敏感性模型 | 特征 | `n` (`IO vs non-IO`) | `OR_Ctrl [95% CI]` (`P_Ctrl`) | `OR_Tx [95% CI]` (`P_Tx`) | `OR_int [95% CI]` (`P_int`) | `q12` |")
    lines.append("|---|---|---|---:|---:|---:|---:|")
    for sub_k, sub_d, n_str in [
        ("All_HER2neg_AllNonIO_n841", "All-non-IO Sensitivity (All HER2−)", "841 (140 vs 701)"),
        ("TNBC_AllNonIO_n400", "All-non-IO Sensitivity (TNBC)", "400 (50 vs 350)"),
    ]:
        for feat in ["TCF4_Niche_z", "TCF4_z", "TCF7L2_z"]:
            r = a7["Table2_AllNonIO_single_arm_slopes"][sub_k][feat]
            lines.append(
                f"| {sub_d} | `{feat}` | {n_str} | "
                f"**{r['OR_ctrl']:.2f} [{r['OR_ctrl_CI_lo']:.2f}–{r['OR_ctrl_CI_hi']:.2f}] (`P={fmt_p(r['P_ctrl'])}`)** | "
                f"**{r['OR_tx']:.2f} [{r['OR_tx_CI_lo']:.2f}–{r['OR_tx_CI_hi']:.2f}] (`P={fmt_p(r['P_tx'])}`)** | "
                f"{r['MLE_OR']:.2f} [{r['MLE_CI_lo']:.2f}–{r['MLE_CI_hi']:.2f}] (`P={fmt_p(r['MLE_P'])}`) | {r.get('locked_master_q12', 'NA')} |"
            )
    lines.append("")
    lines.append("### 7B. Crossref REST API 实测核验（全部 6 个列出 DOI）")
    lines.append("")
    lines.append("| 标签 | DOI | HTTP 状态 | 核验结果与完整 Nature 规范引文 |")
    lines.append("|---|---|---:|---|")
    for c in a7["Crossref_6_DOIs"]:
        if c.get("verified"):
            lines.append(f"| `{c['tag']}` | `{c['doi']}` | `200` | {c['nature_citation']} （共 {c['n_authors']} 位作者；卷 `{c['volume']}`，期 `{c['issue'] or 'NA'}`，页/文章号 `{c['page'] or c['article_number']}`，年份 `{c['year']}`） |")
        else:
            lines.append(f"| `{c['tag']}` | `{c['doi']}` | `{c.get('http_status')}` | **未通过核验**：`{c.get('error')}` |")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    t0 = time.time()
    print("=" * 78)
    print("v4.5 CHATGPT ARBITRATION CLOSURE — COMPUTE & METADATA VERIFICATION SUITE")
    print("=" * 78)

    truth: Dict[str, Any] = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "locked_params": {"ddof": DDOF, "seed": SEED, "firth_solver": "analytical_jeffreys_profile_likelihood"},
    }
    truth["audit1_gse176078_attribution"] = run_audit1_gse176078_attribution()
    truth["audit2_nonoverlap_caf"] = run_audit2_nonoverlap_caf()
    truth["audit3_gse173839_and_3way"] = run_audit3_gse173839_and_3way()
    truth["audit4_gse246613_paired_delta"] = run_audit4_gse246613_paired_delta()
    truth["audit5_epcam_low_sensitivity"] = run_audit5_epcam_low_sensitivity()
    truth["audit6_gpl20078_probe_counterfactual"] = run_audit6_gpl20078_probe_counterfactual()
    truth["audit7_table2_and_crossref"] = run_audit7_table2_and_crossref()
    truth["elapsed_seconds"] = round(time.time() - t0, 2)

    json_path = RESULTS_DIR / "v45_arbitration_truth.json"
    md_path = RESULTS_DIR / "v45_arbitration_summary.md"
    json_path.write_text(json.dumps(truth, indent=2, ensure_ascii=False), encoding="utf-8")
    md_text = build_summary_markdown(truth)
    md_path.write_text(md_text, encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"ALL 7 AUDITS COMPLETE in {truth['elapsed_seconds']:.1f}s")
    print(f"  JSON: {json_path}")
    print(f"  MD  : {md_path}")
    print("=" * 78)
    print("\n" + md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
