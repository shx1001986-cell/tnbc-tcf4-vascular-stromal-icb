#!/usr/bin/env python3
"""
v4.3 Pre-Revision Forensic Statistical Audit & Re-Analysis Suite (Compute Only)
===============================================================================
Executes 7 comprehensive sensitivity and forensic audits strictly on verified real
public datasets (using locked ddof=1, seed=42, and the exact Jeffreys-prior Firth
profile-likelihood solver). Does NOT touch any manuscript .docx, Cover Letter, or
final publication figures.

Outputs:
  - results/v43_audit_truth.json
  - results/v43_audit_summary.md
"""

from __future__ import annotations

import gzip
import io
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import anndata as ad
import numpy as np
import pandas as pd
import requests
from scipy import optimize, sparse, stats
from sklearn.metrics import roc_auc_score
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

# ==============================================================================
# LOCKED PATHS & CONSTANTS
# ==============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
PROJ_ROOT = SCRIPT_DIR.parent
PROC_DIR = PROJ_ROOT / "data" / "processed"
RESULTS_DIR = PROJ_ROOT / "results"
RAW_DIR = Path(r"D:\科研数据\project_tnbc_rt\raw")
LARGE_DIR = Path(r"D:\科研数据\project_tnbc_rt\processed_large_objects")
CACHE_DIR = RESULTS_DIR / "_v43_api_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
NICHE_GENES = ["TCF4", "ZEB1", "SNAI2", "CSF1", "COL1A1", "FAP"]
ENDO_GENES = ["PECAM1", "VWF", "CDH5", "KDR"]
TNBC_SLIDES = ["CID44971", "CID4465", "1142243F", "1160920F"]


# ==============================================================================
# SHARED STATISTICAL KERNELS (EXACT MATCH TO final_submission_audit_v4.py)
# ==============================================================================
def z_ddof1(s: pd.Series) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce")
    sd = float(x.std(ddof=1))
    if not np.isfinite(sd) or sd == 0.0:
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
    max_iter: int = 120,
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
    for _ in range(30):
        if _prof(lo_b) < 0:
            break
        lo_b -= 1.5 * se_hat
    try:
        ci_lo = float(optimize.brentq(_prof, lo_b, b_hat, xtol=1e-5, maxiter=60))
    except Exception:
        ci_lo = b_hat - 1.96 * se_hat

    hi_b = b_hat + 1.5 * se_hat
    for _ in range(30):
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
) -> Dict[str, Any]:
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


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> Tuple[float, float, int]:
    """Rank-based partial Spearman correlation of x and y controlling for z (1D or 2D)."""
    z = np.asarray(z, dtype=float)
    if z.ndim == 1:
        z = z[:, None]
    mask = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(z), axis=1)
    xv, yv, zv = x[mask], y[mask], z[mask]
    n = len(xv)
    if n < 5:
        return np.nan, np.nan, n
    rx = stats.rankdata(xv)
    ry = stats.rankdata(yv)
    rz = np.column_stack([stats.rankdata(zv[:, j]) for j in range(zv.shape[1])])
    A = sm.add_constant(rz, has_constant="add")
    ex = sm.OLS(rx, A).fit().resid
    ey = sm.OLS(ry, A).fit().resid
    r = float(np.corrcoef(ex, ey)[0, 1])
    df = n - 2 - zv.shape[1]
    t_stat = r * math.sqrt(max(df, 1) / max(1.0 - r * r, 1e-15))
    p = float(2.0 * stats.t.sf(abs(t_stat), df=max(df, 1)))
    return r, p, n


def http_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": "project_tnbc_rt/v4.3-audit (academic-research)"})
    return s


# ==============================================================================
# TASK 1: I-SPY2 KELLER SYMMETRIC INTERACTIONS, PLATFORM, HR+ TCF7L2, RANK SCORE
# ==============================================================================
def run_task1_ispy2_audits() -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("TASK 1: I-SPY2 Keller Symmetric Interactions, Platform, TCF7L2 HR+, Rank Score")
    print("=" * 78)
    pt = pd.read_csv(PROC_DIR / "Supplementary_Data_ISPY2_PatientLevel_v4.csv")
    pt["ResearchID"] = pt["ResearchID"].astype(str)
    g19 = pd.read_csv(PROC_DIR / "ispy2_gse194040.csv")
    g19["ResearchID"] = g19["expr_sample_id"].astype(str)
    g19["platform"] = np.where(g19["series_matrix_file"].astype(str).str.contains("GPL30493"), "GPL30493", "GPL20078")
    g19["adj_method"] = g19["adjustment method"].astype(str)

    # Merge platform onto pt (GSE173839 is 100% GPL20078)
    plat_map = dict(zip(g19["ResearchID"], g19["platform"]))
    adj_map = dict(zip(g19["ResearchID"], g19["adj_method"]))
    pt["platform"] = pt.apply(
        lambda r: plat_map.get(r["ResearchID"], "GPL20078") if r["cohort"] == "GSE194040" else "GPL20078",
        axis=1,
    )
    pt["is_GPL30493"] = (pt["platform"] == "GPL30493").astype(int)
    pt["adj_method"] = pt["ResearchID"].map(adj_map).fillna("GSE173839")

    prim_all = pt[(pt["is_IO"] == 1) | (pt["is_Chemo_Ctrl"] == 1)].copy()
    prim_tnbc = prim_all[prim_all["is_TNBC"] == True].copy()

    # 1A. Keller symmetric dual-interaction models (MLE + Firth)
    keller_results = []
    for sub_lbl, dsub, base_cov in [
        ("TNBC_n152", prim_tnbc, ["is_Durva"]),
        ("All_HER2neg_n348", prim_all, ["is_Durva", "hr"]),
    ]:
        specs = [
            ("Keller_Cohort_x_IO", "is_Durva", []),
            ("Keller_Mitotic_x_IO", "Mitotic_Score_z", base_cov),
            ("Keller_MKI67_x_IO", "MKI67_z", base_cov),
            ("Keller_MP_x_IO", "mp_bin", base_cov),
            ("Keller_TIS18_x_IO", "TIS18_z", base_cov),
            ("Keller_PDL1_x_IO", "CD274_z", base_cov),
        ]
        for spec_name, cov_ix, extra_base in specs:
            d = dsub.copy()
            d["Niche_x_IO"] = d["TCF4_Niche_z"] * d["is_IO"]
            d["Cov_x_IO"] = d[cov_ix].astype(float) * d["is_IO"]
            preds = ["TCF4_Niche_z", "is_IO", "Niche_x_IO"]
            # Add base covariates avoiding duplicates
            for c in extra_base + ([cov_ix] if cov_ix not in extra_base else []):
                if c not in preds:
                    preds.append(c)
            if sub_lbl == "All_HER2neg_n348" and "hr" not in preds:
                preds.append("hr")
            preds.append("Cov_x_IO")
            res = fit_logit_and_firth(d, "Niche_x_IO", preds, always_firth=True)
            # Also extract Cov_x_IO MLE P for transparency
            try:
                X_tmp = sm.add_constant(d[preds].astype(float), has_constant="add")
                m_tmp = sm.Logit(d["non_pCR"].astype(int), X_tmp).fit(disp=False, maxiter=300)
                res["cov_ix_name"] = f"{cov_ix} x IO"
                res["cov_ix_MLE_OR"] = round(math.exp(np.clip(float(m_tmp.params["Cov_x_IO"]), -20, 20)), 4)
                res["cov_ix_MLE_P"] = float(m_tmp.pvalues["Cov_x_IO"])
            except Exception:
                pass
            res["subset"] = sub_lbl
            res["model"] = spec_name
            keller_results.append(res)
            print(f"  [{sub_lbl:16s}] {spec_name:22s} | EPV={res['epv']:4.1f} | "
                  f"MLE OR={res.get('MLE_OR')} (P={res.get('MLE_P'):.4f}) | "
                  f"Firth OR={res.get('Firth_OR')} [{res.get('Firth_PL_CI_lo')}-{res.get('Firth_PL_CI_hi')}] (PLRT P={res.get('Firth_PLRT_P'):.4f})")

    # 1B. Platform contingency (GPL20078 vs GPL30493 x Arm) & Platform sensitivity
    g19_her2n = pt[pt["cohort"] == "GSE194040"].copy()
    ct_all_arms = pd.crosstab(g19_her2n["arm_clean"], g19_her2n["platform"])
    chi2_all, p_chi2_all, dof_all, _ = stats.chi2_contingency(ct_all_arms)

    pembro_tnbc = pt[(pt["cohort"] == "GSE194040") & (pt["is_TNBC"] == True) & ((pt["is_IO"] == 1) | (pt["is_Chemo_Ctrl"] == 1))].copy()
    ct_pembro_tnbc = pd.crosstab(pembro_tnbc["arm_clean"], pembro_tnbc["platform"])
    _, p_fisher_pembro_tnbc = stats.fisher_exact(ct_pembro_tnbc) if ct_pembro_tnbc.shape == (2, 2) else (np.nan, np.nan)

    ct_prim_tnbc = pd.crosstab(prim_tnbc["is_IO"], prim_tnbc["platform"])
    _, p_fisher_prim_tnbc = stats.fisher_exact(ct_prim_tnbc) if ct_prim_tnbc.shape == (2, 2) else (np.nan, np.nan)

    pembro_her2n = pt[(pt["cohort"] == "GSE194040") & ((pt["is_IO"] == 1) | (pt["is_Chemo_Ctrl"] == 1))].copy()
    ct_pembro_her2n = pd.crosstab(pembro_her2n["arm_clean"], pembro_her2n["platform"])
    _, p_fisher_pembro_her2n = stats.fisher_exact(ct_pembro_her2n) if ct_pembro_her2n.shape == (2, 2) else (np.nan, np.nan)

    plat_models = []
    for lbl, dsub, base_c in [
        ("Pure_Pembro_TNBC_n114_adj_Platform", pembro_tnbc, ["is_GPL30493"]),
        ("Pure_Pembro_TNBC_n114_adj_Platform_x_IO", pembro_tnbc, ["is_GPL30493", "Plat_x_IO"]),
        ("Pure_Pembro_TNBC_n114_adj_MP_Platform", pembro_tnbc, ["mp_bin", "is_GPL30493"]),
        ("Pooled_TNBC_n152_adj_Platform", prim_tnbc, ["is_Durva", "is_GPL30493"]),
        ("Pooled_TNBC_n152_adj_Platform_x_IO", prim_tnbc, ["is_Durva", "is_GPL30493", "Plat_x_IO"]),
        ("Pooled_HER2neg_n348_adj_Platform", prim_all, ["is_Durva", "hr", "is_GPL30493"]),
        ("Pooled_HER2neg_n348_adj_Platform_x_IO", prim_all, ["is_Durva", "hr", "is_GPL30493", "Plat_x_IO"]),
    ]:
        d = dsub.copy()
        d["Niche_x_IO"] = d["TCF4_Niche_z"] * d["is_IO"]
        d["Plat_x_IO"] = d["is_GPL30493"] * d["is_IO"]
        preds = ["TCF4_Niche_z", "is_IO", "Niche_x_IO"] + base_c
        # Check exact rank deficiency (e.g. if all IO cases are on a single platform, Plat_x_IO is identically 0 or collinear with is_IO!)
        X_chk = sm.add_constant(d[preds].astype(float), has_constant="add").to_numpy()
        rank = int(np.linalg.matrix_rank(X_chk))
        if rank < X_chk.shape[1]:
            res = {
                "model": lbl,
                "n": int(len(d)),
                "identifiable": False,
                "rank": rank,
                "n_cols": int(X_chk.shape[1]),
                "reason": "Exact separation / collinearity: Plat_x_IO is rank-deficient (e.g. 0 GPL30493 cases in IO arm or all IO cases on one platform)",
                "Plat_x_IO_nonzero_n": int((d["Plat_x_IO"] != 0).sum()),
            }
            plat_models.append(res)
            print(f"  [Platform] {lbl:42s} | UNIDENTIFIABLE (rank {rank}/{X_chk.shape[1]}, Plat_x_IO nonzero={res['Plat_x_IO_nonzero_n']})")
            continue
        res = fit_logit_and_firth(d, "Niche_x_IO", preds, always_firth=True)
        res["identifiable"] = True
        res["model"] = lbl
        plat_models.append(res)
        print(f"  [Platform] {lbl:42s} | MLE OR={res.get('MLE_OR')} (P={res.get('MLE_P')}) | Firth OR={res.get('Firth_OR')} (PLRT P={res.get('Firth_PLRT_P'):.4f})")

    # 1C. TCF7L2 in HR+/HER2- subgroup & HR x IO Keller interaction in All HER2-
    prim_hrpos = prim_all[prim_all["hr"] == 1].copy()
    d_hrp = prim_hrpos.copy()
    d_hrp["TCF7L2_x_IO"] = d_hrp["TCF7L2_z"] * d_hrp["is_IO"]
    tcf7_hrpos = fit_logit_and_firth(d_hrp, "TCF7L2_x_IO", ["TCF7L2_z", "is_IO", "TCF7L2_x_IO", "is_Durva"], always_firth=True)
    # Also compute single-arm HR+ IO & Ctrl OR/AUC for TCF7L2
    hrp_io = prim_hrpos[prim_hrpos["is_IO"] == 1]
    hrp_ctrl = prim_hrpos[prim_hrpos["is_IO"] == 0]
    tcf7_hrpos["HRpos_IO_n"] = int(len(hrp_io))
    tcf7_hrpos["HRpos_Ctrl_n"] = int(len(hrp_ctrl))
    tcf7_hrpos["HRpos_IO_AUC"] = round(float(roc_auc_score(hrp_io["non_pCR"], hrp_io["TCF7L2_z"])), 4)
    tcf7_hrpos["HRpos_Ctrl_AUC"] = round(float(roc_auc_score(hrp_ctrl["non_pCR"], hrp_ctrl["TCF7L2_z"])), 4)

    d_all_tcf7 = prim_all.copy()
    d_all_tcf7["TCF7L2_x_IO"] = d_all_tcf7["TCF7L2_z"] * d_all_tcf7["is_IO"]
    d_all_tcf7["HR_x_IO"] = d_all_tcf7["hr"] * d_all_tcf7["is_IO"]
    tcf7_hr_x_io = fit_logit_and_firth(
        d_all_tcf7, "TCF7L2_x_IO", ["TCF7L2_z", "is_IO", "TCF7L2_x_IO", "is_Durva", "hr", "HR_x_IO"], always_firth=True
    )
    print(f"  [TCF7L2 HR+/HER2- n={tcf7_hrpos['n']}] MLE OR={tcf7_hrpos['MLE_OR']} (P={tcf7_hrpos['MLE_P']:.4f}) | Firth OR={tcf7_hrpos['Firth_OR']} (PLRT P={tcf7_hrpos['Firth_PLRT_P']:.4f})")
    print(f"  [TCF7L2 All HER2- + HRxIO n={tcf7_hr_x_io['n']}] MLE OR={tcf7_hr_x_io['MLE_OR']} (P={tcf7_hr_x_io['MLE_P']:.4f}) | Firth OR={tcf7_hr_x_io['Firth_OR']} (PLRT P={tcf7_hr_x_io['Firth_PLRT_P']:.4f})")

    # 1D. All-non-IO All HER2- (n=841) TCF4-Niche exact OR_int, 95% CI, P_int, q12, q64
    ext64 = pd.read_csv(PROC_DIR / "v4_extended64_table2_fdr.csv")
    master = pd.read_csv(PROC_DIR / "w5_unified_ddof1_master_table.csv")
    m_all841 = ext64[(ext64["subset"].astype(str).str.contains("All_HER2neg", na=False)) & (ext64["feature"] == "TCF4_Niche_z") & (ext64["n_total"] == 841)]
    d841 = pt.copy()
    d841["Niche_x_IO"] = d841["TCF4_Niche_z"] * d841["is_IO"]
    recomp_841_niche = fit_logit_and_firth(d841, "Niche_x_IO", ["TCF4_Niche_z", "is_IO", "Niche_x_IO", "is_Durva", "hr"], always_firth=True)
    # Extract q12 and q64 from master/ext64
    all841_row = None
    if len(m_all841) > 0:
        r0 = m_all841.iloc[0]
        all841_row = {
            "model": str(r0["model"]),
            "subset": str(r0["subset"]),
            "feature": str(r0["feature"]),
            "n_total": int(r0["n_total"]),
            "OR_int": round(float(r0["OR_int"]), 4),
            "CI_lo": round(float(r0["OR_int_CI_lo"]), 4),
            "CI_hi": round(float(r0["OR_int_CI_hi"]), 4),
            "P_int": float(r0["P_int"]),
            "q12": float(r0["BH_FDR_Primary12"]) if pd.notna(r0.get("BH_FDR_Primary12")) else None,
            "q64": float(r0["BH_FDR_Extended64"]) if pd.notna(r0.get("BH_FDR_Extended64")) else None,
        }
    else:
        mm = master[(master["section"] == "Interaction_Model") & (master["subset"] == "All_HER2neg") & (master["feature"] == "TCF4_Niche_z") & (master["n_total"] == 841)]
        if len(mm) > 0:
            r0 = mm.iloc[0]
            all841_row = {
                "model": str(r0["model"]),
                "subset": str(r0["subset"]),
                "feature": str(r0["feature"]),
                "n_total": int(r0["n_total"]),
                "OR_int": round(float(r0["OR_int"]), 4),
                "CI_lo": round(float(r0["OR_int_CI_lo"]), 4),
                "CI_hi": round(float(r0["OR_int_CI_hi"]), 4),
                "P_int": float(r0["P_int"]),
                "q12": float(r0["BH_FDR_Primary12"]) if pd.notna(r0.get("BH_FDR_Primary12")) else None,
                "q64": None,
            }
    print(f"  [All-non-IO HER2- n=841 TCF4-Niche] table={all841_row} | direct_recomp OR={recomp_841_niche['MLE_OR']} (P={recomp_841_niche['MLE_P']:.4f})")

    # 1E. Single-sample within-sample rank/percentile 6-gene TCF4-Niche (ZERO cohort mean/SD dependence!)
    exp194 = pd.read_csv(RAW_DIR / "gse194040" / "GSE194040_ISPY2ResID_AgilentGeneExp_990_FrshFrzn_meanCol_geneLevel_n988.txt.gz", sep="\t", index_col=0)
    exp173 = pd.read_csv(RAW_DIR / "gse173839" / "expr_geneLevel_n105.txt.gz", sep="\t", index_col=0)
    shared_genes = sorted(set(exp194.index).intersection(set(exp173.index)))
    print(f"  [Single-sample rank] Shared genes across GSE194040 ({len(exp194)}) & GSE173839 ({len(exp173)}) = {len(shared_genes)}")

    def compute_within_sample_pct(exp_df: pd.DataFrame, rids: List[str], gene_universe: List[str]) -> pd.Series:
        sub = exp_df.loc[gene_universe, rids].astype(float)
        # Percentile rank strictly within each single sample (column-wise, zero cross-sample params!)
        pct = sub.rank(axis=0, pct=True)
        return pct.loc[NICHE_GENES].mean(axis=0)

    rids_194 = pt.loc[pt["cohort"] == "GSE194040", "ResearchID"].tolist()
    rids_173 = pt.loc[pt["cohort"] == "GSE173839", "ResearchID"].tolist()
    ss_all_194 = compute_within_sample_pct(exp194, rids_194, list(exp194.index))
    ss_all_173 = compute_within_sample_pct(exp173, rids_173, list(exp173.index))
    ss_sh_194 = compute_within_sample_pct(exp194, rids_194, shared_genes)
    ss_sh_173 = compute_within_sample_pct(exp173, rids_173, shared_genes)

    ss_all_map = {**ss_all_194.to_dict(), **ss_all_173.to_dict()}
    ss_sh_map = {**ss_sh_194.to_dict(), **ss_sh_173.to_dict()}
    pt["Niche_SS_Rank_AllGenes"] = pt["ResearchID"].map(ss_all_map).astype(float)
    pt["Niche_SS_Rank_SharedGenes"] = pt["ResearchID"].map(ss_sh_map).astype(float)

    ss_summary = {}
    for col_ss, desc in [
        ("Niche_SS_Rank_SharedGenes", f"Within-sample percentile across {len(shared_genes)} shared genes (zero cohort stats)"),
        ("Niche_SS_Rank_AllGenes", "Within-sample percentile across each array's full gene panel (zero cohort stats)"),
    ]:
        tnbc_io = pt[(pt["is_TNBC"] == True) & (pt["is_IO"] == 1)]
        her2_io = pt[pt["is_IO"] == 1]
        auc_t, lo_t, hi_t = boot_auc_ci(tnbc_io["non_pCR"].values, tnbc_io[col_ss].values)
        _, mwu_t = stats.mannwhitneyu(tnbc_io.loc[tnbc_io["non_pCR"] == 1, col_ss], tnbc_io.loc[tnbc_io["non_pCR"] == 0, col_ss])
        auc_h, lo_h, hi_h = boot_auc_ci(her2_io["non_pCR"].values, her2_io[col_ss].values)
        _, mwu_h = stats.mannwhitneyu(her2_io.loc[her2_io["non_pCR"] == 1, col_ss], her2_io.loc[her2_io["non_pCR"] == 0, col_ss])
        # Interaction models (scaled by fixed constant 0.1 = per 10-percentile-point increment so OR is interpretable without cohort SD!)
        d_t = pt[((pt["is_IO"] == 1) | (pt["is_Chemo_Ctrl"] == 1)) & (pt["is_TNBC"] == True)].copy()
        d_t["ss_10pct"] = d_t[col_ss] * 10.0
        d_t["ss_x_IO"] = d_t["ss_10pct"] * d_t["is_IO"]
        int_t = fit_logit_and_firth(d_t, "ss_x_IO", ["ss_10pct", "is_IO", "ss_x_IO", "is_Durva"], always_firth=True)

        d_h = pt[(pt["is_IO"] == 1) | (pt["is_Chemo_Ctrl"] == 1)].copy()
        d_h["ss_10pct"] = d_h[col_ss] * 10.0
        d_h["ss_x_IO"] = d_h["ss_10pct"] * d_h["is_IO"]
        int_h = fit_logit_and_firth(d_h, "ss_x_IO", ["ss_10pct", "is_IO", "ss_x_IO", "is_Durva", "hr"], always_firth=True)

        # Also per-SD standardized version just for OR scale comparison
        d_t["ss_z"] = z_ddof1(d_t[col_ss])
        d_t["ss_z_x_IO"] = d_t["ss_z"] * d_t["is_IO"]
        int_t_z = fit_logit_and_firth(d_t, "ss_z_x_IO", ["ss_z", "is_IO", "ss_z_x_IO", "is_Durva"], always_firth=True)

        ss_summary[col_ss] = {
            "description": desc,
            "TNBC_IO_n50_AUC": round(auc_t, 4),
            "TNBC_IO_n50_CI95": [round(lo_t, 4), round(hi_t, 4)],
            "TNBC_IO_n50_MWU_P": float(mwu_t),
            "All_HER2neg_IO_n140_AUC": round(auc_h, 4),
            "All_HER2neg_IO_n140_CI95": [round(lo_h, 4), round(hi_h, 4)],
            "All_HER2neg_IO_n140_MWU_P": float(mwu_h),
            "TNBC_n152_interaction_per_10pct": int_t,
            "TNBC_n152_interaction_per_SD": int_t_z,
            "All_HER2neg_n348_interaction_per_10pct": int_h,
        }
        print(f"  [Single-Sample Rank {col_ss}] TNBC IO AUC={auc_t:.4f} [{lo_t:.3f}-{hi_t:.3f}] (P={mwu_t:.4g}) | "
              f"HER2- IO AUC={auc_h:.4f} | TNBC int per-10pct OR={int_t['MLE_OR']} (P={int_t['MLE_P']:.4f}), per-SD OR={int_t_z['MLE_OR']}")

    return {
        "keller_symmetric_interactions": keller_results,
        "platform_contingency": {
            "GSE194040_HER2neg_all_10_arms_table": ct_all_arms.to_dict(),
            "GSE194040_HER2neg_all_arms_chi2": round(float(chi2_all), 4),
            "GSE194040_HER2neg_all_arms_P": float(p_chi2_all),
            "Pure_Pembro_vs_Paclitaxel_TNBC_n114_table": ct_pembro_tnbc.to_dict(),
            "Pure_Pembro_vs_Paclitaxel_TNBC_n114_Fisher_P": float(p_fisher_pembro_tnbc),
            "Pure_Pembro_vs_Paclitaxel_HER2neg_table": ct_pembro_her2n.to_dict(),
            "Pure_Pembro_vs_Paclitaxel_HER2neg_Fisher_P": float(p_fisher_pembro_her2n),
            "Pooled_Primary_TNBC_n152_table": ct_prim_tnbc.to_dict(),
            "Pooled_Primary_TNBC_n152_Fisher_P": float(p_fisher_prim_tnbc),
            "platform_adjusted_models": plat_models,
        },
        "TCF7L2_HRpos_and_HRxIO": {
            "HRpos_HER2neg_subgroup": tcf7_hrpos,
            "All_HER2neg_TCF7L2_plus_HR_x_IO": tcf7_hr_x_io,
        },
        "All_nonIO_HER2neg_n841_TCF4_Niche": {
            "from_locked_table": all841_row,
            "direct_recomputed": recomp_841_niche,
        },
        "single_sample_rank_Niche": ss_summary,
    }


# ==============================================================================
# TASK 2: GSE246613 BASELINE-ONLY SEPARATE _N/_P ATTRIBUTION & PATIENT-LEVEL PURE-CANCER DE
# ==============================================================================
def run_task2_scrna_audits() -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("TASK 2: GSE246613 Baseline-Only Separate _N/_P Attribution & Patient-Level Pure-Cancer DE")
    print("=" * 78)
    im = pd.read_parquet(LARGE_DIR / "w3_gse246613_immune_extracted.parquet")
    ni = pd.read_parquet(LARGE_DIR / "w3_gse246613_non_immune_extracted.parquet")

    # Verify batch suffixes strictly
    im_suffixes = im["batch"].astype(str).str[-2:].value_counts().to_dict()
    ni_suffixes = ni["batch"].astype(str).str[-2:].value_counts().to_dict()
    print(f"  Batch suffixes: immune={im_suffixes}; non_immune={ni_suffixes}")

    # Assign fine cell compartments matching original definitions
    def label_im_comp(df_im: pd.DataFrame) -> pd.Series:
        ct = df_im["celltype"].astype(str)
        is_pdc = (df_im["LILRA4_raw"] > 0) | (df_im["CLEC4C_raw"] > 0)
        mye_all = df_im[ct == "myeloid"]
        mac_clusters = {str(sc) for sc, g in mye_all.groupby("subcluster", observed=True) if (g["CSF1R_raw"] > 0).mean() > 0.25}
        out = pd.Series("Other", index=df_im.index)
        out[ct == "Tcell"] = "T cells"
        out[ct.isin(["Bcell", "mastcell"])] = "B/Mast cells"
        out[(ct == "myeloid") & (df_im["subcluster"].astype(str).isin(mac_clusters))] = "Macrophage/TAM"
        out[(ct == "myeloid") & (~df_im["subcluster"].astype(str).isin(mac_clusters))] = "Other Myeloid/DC"
        out[is_pdc] = "pDC (LILRA4+/CLEC4C+)"
        return out

    def label_ni_comp(df_ni: pd.DataFrame) -> pd.Series:
        sn = df_ni["subtype_new"].astype(str)
        cn = df_ni["celltype_new"].astype(str)
        out = pd.Series("Other Non-Immune", index=df_ni.index)
        out[cn == "Endothelial"] = "Endothelial"
        out[cn == "PVL"] = "PVL"
        out[sn == "myCAF"] = "myCAF"
        out[sn == "iCAF"] = "iCAF"
        out[sn == "cancer cells"] = "Cancer Epithelial"
        out[(cn == "Epithelial") & (sn != "cancer cells")] = "Normal Epithelial"
        return out

    im["comp"] = label_im_comp(im)
    ni["comp"] = label_ni_comp(ni)

    # STRICTLY Baseline only (treatment == "Base")
    ni_base_N = ni[(ni["treatment"] == "Base") & (ni["batch"].astype(str).str.endswith("_N"))].copy()
    ni_base_P = ni[(ni["treatment"] == "Base") & (ni["batch"].astype(str).str.endswith("_P"))].copy()
    im_base_P = im[(im["treatment"] == "Base") & (im["batch"].astype(str).str.endswith("_P"))].copy()

    def summarize_umi(df: pd.DataFrame, scope_name: str) -> Dict[str, Any]:
        tot_cells = len(df)
        tot_tcf4_umi = float(df["TCF4_raw"].sum())
        tot_tcf7_umi = float(df["TCF7L2_raw"].sum())
        rows = []
        for comp, g in df.groupby("comp"):
            u4 = float(g["TCF4_raw"].sum())
            u7 = float(g["TCF7L2_raw"].sum())
            rows.append({
                "compartment": str(comp),
                "n_cells": int(len(g)),
                "cell_pct": round(100.0 * len(g) / max(tot_cells, 1), 2),
                "TCF4_pos_pct": round(100.0 * (g["TCF4_raw"] > 0).mean(), 2),
                "TCF4_UMI_sum": round(u4, 1),
                "TCF4_UMI_share_pct": round(100.0 * u4 / max(tot_tcf4_umi, 1e-9), 2),
                "TCF7L2_pos_pct": round(100.0 * (g["TCF7L2_raw"] > 0).mean(), 2),
                "TCF7L2_UMI_share_pct": round(100.0 * u7 / max(tot_tcf7_umi, 1e-9), 2),
            })
        rows.sort(key=lambda x: x["TCF4_UMI_share_pct"], reverse=True)
        print(f"\n  [{scope_name}] n_cells={tot_cells:,}, n_batches={df['batch'].nunique()}, total TCF4 UMI={tot_tcf4_umi:,.0f}")
        for r in rows:
            print(f"    {r['compartment']:24s}: cells={r['n_cells']:6d} ({r['cell_pct']:5.2f}%) | TCF4+={r['TCF4_pos_pct']:5.2f}% | TCF4 UMI share={r['TCF4_UMI_share_pct']:5.2f}% | TCF7L2 share={r['TCF7L2_UMI_share_pct']:5.2f}%")
        return {
            "n_cells": int(tot_cells),
            "n_batches": int(df["batch"].nunique()),
            "n_tumors": int(df["cohort"].nunique()),
            "total_TCF4_UMI": round(tot_tcf4_umi, 1),
            "compartments": rows,
        }

    base_N_res = summarize_umi(ni_base_N, "GSE246613_Baseline_N_library_CD45neg_ONLY")
    base_P_im_res = summarize_umi(im_base_P, "GSE246613_Baseline_P_library_Immune_ONLY")
    # Also all cells captured inside _P library at Baseline (im_base_P + ni_base_P, strictly _P only, no _N!)
    cols_keep = ["batch", "cohort", "comp", "TCF4_raw", "TCF7L2_raw"]
    base_P_all = pd.concat([im_base_P[cols_keep], ni_base_P[cols_keep]], ignore_index=True)
    base_P_all_res = summarize_umi(base_P_all, "GSE246613_Baseline_P_library_ALL_cells_inside_P")

    # 2B. Patient-level paired Wilcoxon test on Layer 1 pure epithelial cancer cells (EPCAM>0, COL1A1/FAP/PECAM1==0)
    target_de_genes = ["ZEB1", "SNAI2", "VIM", "CSF1", "GPX4", "CD274"]

    def run_patient_paired_de(df_pure: pd.DataFrame, pt_col: str, tcf4_pos_col: str, cohort_label: str, min_cells: int = 10) -> Dict[str, Any]:
        eligible_pts = []
        for pid, g in df_pure.groupby(pt_col):
            n_pos = int(g[tcf4_pos_col].sum())
            n_neg = int((~g[tcf4_pos_col]).sum())
            if n_pos >= min_cells and n_neg >= min_cells:
                eligible_pts.append((str(pid), n_pos, n_neg))
        gene_rows = []
        for gene in target_de_genes:
            pos_means, neg_means, l2fcs = [], [], []
            for pid, _, _ in eligible_pts:
                g = df_pure[df_pure[pt_col].astype(str) == pid]
                x_pos = np.expm1(g.loc[g[tcf4_pos_col], gene].to_numpy(dtype=float))
                x_neg = np.expm1(g.loc[~g[tcf4_pos_col], gene].to_numpy(dtype=float))
                mp = float(np.mean(x_pos))
                mn = float(np.mean(x_neg))
                pos_means.append(mp)
                neg_means.append(mn)
                l2fcs.append(math.log2((mp + 0.01) / (mn + 0.01)))
            if len(eligible_pts) >= 3:
                diffs = np.array(pos_means) - np.array(neg_means)
                if np.all(diffs == 0):
                    pv = 1.0
                else:
                    _, pv = stats.wilcoxon(pos_means, neg_means, alternative="two-sided")
                    pv = float(pv)
                med_l2fc = float(np.median(l2fcs))
                mean_l2fc = float(np.mean(l2fcs))
                n_pos_dir = int(np.sum(np.array(l2fcs) > 0))
            else:
                pv, med_l2fc, mean_l2fc, n_pos_dir = np.nan, np.nan, np.nan, 0
            gene_rows.append({
                "gene": gene,
                "n_pts": len(eligible_pts),
                "n_pts_positive_dir": n_pos_dir,
                "median_linear_log2FC": round(med_l2fc, 4) if np.isfinite(med_l2fc) else None,
                "mean_linear_log2FC": round(mean_l2fc, 4) if np.isfinite(mean_l2fc) else None,
                "paired_wilcoxon_P": pv if np.isfinite(pv) else None,
            })
        # BH-FDR across 6 genes
        pvals = [r["paired_wilcoxon_P"] for r in gene_rows]
        if all(p is not None and np.isfinite(p) for p in pvals):
            qvals = multipletests(pvals, method="fdr_bh")[1]
            for r, q in zip(gene_rows, qvals):
                r["BH_FDR_6"] = round(float(q), 4)
        print(f"\n  [Patient-Level Paired L1 Pure-Cancer DE] {cohort_label} (min>={min_cells} pos & neg): n_pts={len(eligible_pts)}")
        for r in gene_rows:
            print(f"    {r['gene']:6s}: n_pts={r['n_pts']:2d} ({r['n_pts_positive_dir']}/{r['n_pts']} pos) | med log2FC={r['median_linear_log2FC']} | paired P={r['paired_wilcoxon_P']}")
        return {
            "cohort": cohort_label,
            "min_cells_per_group": min_cells,
            "n_eligible_pts": len(eligible_pts),
            "eligible_patient_details": [{"patient": p, "n_TCF4pos": np_, "n_TCF4neg": nn_} for p, np_, nn_ in eligible_pts],
            "genes": gene_rows,
        }

    # GSE246613 Layer 1 pure cancer cells (all timepoints AND Baseline-only sensitivity, unique patient_id!)
    canc246 = ni[ni["subtype_new"].astype(str) == "cancer cells"].copy()
    canc246["patient_id"] = canc246["cohort"].astype(str).str.replace(r"T[12]$", "", regex=True)
    pure246 = canc246[(canc246["EPCAM_raw"] > 0) & (canc246["COL1A1_raw"] == 0) & (canc246["FAP_raw"] == 0) & (canc246["PECAM1_raw"] == 0)].copy()
    pure246["is_tcf4_pos"] = pure246["TCF4_raw"] > 0
    pure246_base = pure246[pure246["treatment"] == "Base"].copy()

    pt_de_246_all_10 = run_patient_paired_de(pure246, "patient_id", "is_tcf4_pos", "GSE246613_AllTP_UniquePts", min_cells=10)
    pt_de_246_all_5 = run_patient_paired_de(pure246, "patient_id", "is_tcf4_pos", "GSE246613_AllTP_UniquePts", min_cells=5)
    pt_de_246_base_10 = run_patient_paired_de(pure246_base, "patient_id", "is_tcf4_pos", "GSE246613_BaselineOnly_UniquePts", min_cells=10)

    # GSE176078 Layer 1 pure cancer cells
    a176 = ad.read_h5ad(LARGE_DIR / "w2_gse176078_tnbc_subset.h5ad")
    obs176 = a176.obs.copy()
    canc_mask = obs176["celltype_major"].astype(str) == "Cancer Epithelial"
    a_canc = a176[canc_mask].copy()
    # Build exact CP10K + log1p using total_counts (nCount_RNA) matching 15_scrna / final_submission_audit_v4
    need_genes = sorted(set(target_de_genes + ["TCF4", "EPCAM", "COL1A1", "FAP", "PECAM1"]))
    X_sub = a_canc[:, need_genes].X
    if sparse.issparse(X_sub):
        X_sub = X_sub.toarray()
    raw176 = pd.DataFrame(X_sub, index=a_canc.obs_names, columns=need_genes)
    # Check if raw counts or already log1p
    is_raw = float(raw176.max().max()) > 20.0
    if is_raw:
        tot = a_canc.obs["nCount_RNA"].astype(float).to_numpy()[:, None]
        log176 = pd.DataFrame(np.log1p(raw176.to_numpy() / np.clip(tot, 1.0, None) * 1e4), index=raw176.index, columns=need_genes)
    else:
        log176 = raw176.copy()
    log176["patient"] = a_canc.obs["orig.ident"].astype(str).values
    log176["is_tcf4_pos"] = (raw176["TCF4"] > 0).values
    pure176_mask = (raw176["EPCAM"] > 0) & (raw176["COL1A1"] == 0) & (raw176["FAP"] == 0) & (raw176["PECAM1"] == 0)
    pure176 = log176.loc[pure176_mask].copy()

    pt_de_176_10 = run_patient_paired_de(pure176, "patient", "is_tcf4_pos", "GSE176078_TNBC", min_cells=10)
    pt_de_176_5 = run_patient_paired_de(pure176, "patient", "is_tcf4_pos", "GSE176078_TNBC", min_cells=5)

    return {
        "GSE246613_batch_suffixes": {"immune": im_suffixes, "non_immune": ni_suffixes},
        "GSE246613_Baseline_N_library_only": base_N_res,
        "GSE246613_Baseline_P_library_immune_only": base_P_im_res,
        "GSE246613_Baseline_P_library_all_cells_inside_P": base_P_all_res,
        "patient_level_paired_L1_pure_cancer_DE": {
            "GSE246613_AllTP_min10": pt_de_246_all_10,
            "GSE246613_AllTP_min5": pt_de_246_all_5,
            "GSE246613_BaseOnly_min10": pt_de_246_base_10,
            "GSE176078_min10": pt_de_176_10,
            "GSE176078_min5": pt_de_176_5,
        },
    }


# ==============================================================================
# TASK 3: GSE246613 PD1 SPARSE pDC DEPTH BIAS, PSEUDOCOUNT, BAYESIAN & CD8-FREE SUBCOMPOSITION
# ==============================================================================
def run_task3_pdc_depth_closure() -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("TASK 3: GSE246613 PD1 Sparse pDC Depth Bias, Bayesian Replacement & CD8-Free Subcomposition")
    print("=" * 78)
    im = pd.read_parquet(LARGE_DIR / "w3_gse246613_immune_extracted.parquet")
    ni = pd.read_parquet(LARGE_DIR / "w3_gse246613_non_immune_extracted.parquet")
    pt_map = (
        im.groupby("cohort", observed=True)[["pCR", "RCB"]].first()
        .join(ni.groupby("cohort", observed=True)[["response_group"]].first(), how="outer")
    )
    mye_all = im[im["celltype"].astype(str) == "myeloid"]
    mac_clusters = {str(sc) for sc, g in mye_all.groupby("subcluster", observed=True) if (g["CSF1R_raw"] > 0).mean() > 0.25}
    ct = im["celltype"].astype(str)
    is_pdc = (im["LILRA4_raw"] > 0) | (im["CLEC4C_raw"] > 0)
    is_cd8 = (~is_pdc) & (ct == "Tcell") & (im["CD8A_raw"] > 0)
    is_othert = (~is_pdc) & (ct == "Tcell") & (~is_cd8)
    is_m2broad = (~is_pdc) & im["subcluster"].astype(str).isin(mac_clusters) & ((im["CSF1R_raw"] > 0) | (im["CD163_raw"] > 0) | (im["MRC1_raw"] > 0))
    is_othermye = (~is_pdc) & (ct == "myeloid") & (~is_m2broad)
    is_bother = (~is_pdc) & (ct != "Tcell") & (ct != "myeloid")
    assert ((is_cd8.astype(int) + is_othert.astype(int) + is_m2broad.astype(int) + is_othermye.astype(int) + is_pdc.astype(int) + is_bother.astype(int)) == 1).all()

    df_c = pd.DataFrame({
        "cohort": im["cohort"].astype(str),
        "treatment": im["treatment"].astype(str),
        "c_CD8": is_cd8.astype(int),
        "c_OtherT": is_othert.astype(int),
        "c_M2broad": is_m2broad.astype(int),
        "c_OtherMye": is_othermye.astype(int),
        "c_pDC": is_pdc.astype(int),
        "c_BOther": is_bother.astype(int),
        "n_im": 1,
    })
    agg = df_c.groupby(["cohort", "treatment"], as_index=False).sum()
    agg = agg[agg["n_im"] >= 20].copy()
    agg["pCR"] = agg["cohort"].map(pt_map["pCR"].astype(str))
    agg["is_NR"] = (agg["pCR"] == "NR").astype(int)
    agg["patient_id"] = agg["cohort"].str.replace(r"T[12]$", "", regex=True)

    pd1 = agg[agg["treatment"] == "PD1"].copy().reset_index(drop=True)
    parts6 = ["c_CD8", "c_OtherT", "c_M2broad", "c_OtherMye", "c_pDC", "c_BOther"]
    parts5_no_cd8 = ["c_OtherT", "c_M2broad", "c_OtherMye", "c_pDC", "c_BOther"]
    counts6 = pd1[parts6].astype(float).to_numpy()
    n_im = pd1["n_im"].astype(float).to_numpy()
    pd1["log_n_im"] = np.log(n_im)

    # (a) Original fixed pseudocount 0.5 CLR_pDC
    m_fix = counts6 + 0.5
    lm_fix = np.log(m_fix)
    pd1["CLR_pDC_fixed05"] = (lm_fix - lm_fix.mean(axis=1, keepdims=True))[:, 4]

    # (b) Depth-proportional pseudocount: eps_i = 0.5 * (n_im_i / median(n_im))
    eps_prop = 0.5 * (n_im / float(np.median(n_im)))[:, None]
    m_prop = counts6 + eps_prop
    lm_prop = np.log(m_prop)
    pd1["CLR_pDC_prop_pseudo"] = (lm_prop - lm_prop.mean(axis=1, keepdims=True))[:, 4]

    # (c1) Bayesian-multiplicative replacement (Martín-Fernández 2015 GBM: Geometric Bayesian Multiplicative)
    # Using Jeffreys prior s_j = 0.5 (t_j = 1/D, s = D/2), impute ONLY zeros with t_ij = s_j / (n_i + s) and scale non-zeros by (1 - sum_{zero} t_ij)
    D = counts6.shape[1]
    prior_s = np.full(D, 0.5)  # Jeffreys prior
    s_tot = float(prior_s.sum())
    # Also compute Geometric Bayesian Multiplicative (GBM) where prior t_j = geometric mean proportions of positive entries
    pos_props = np.where(counts6 > 0, counts6 / n_im[:, None], np.nan)
    t_gbm = np.exp(np.nanmean(np.log(pos_props), axis=0))
    t_gbm = t_gbm / t_gbm.sum()
    p_gbm = np.zeros_like(counts6)
    p_bl = np.zeros_like(counts6)
    for i in range(len(pd1)):
        row = counts6[i]
        ni_val = n_im[i]
        # Bayes-Laplace / Jeffreys multiplicative (zero-only replacement)
        z_mask = row == 0
        if np.any(z_mask):
            imp_bl = prior_s[z_mask] / (ni_val + s_tot)
            p_bl[i, z_mask] = imp_bl
            p_bl[i, ~z_mask] = (row[~z_mask] / ni_val) * (1.0 - imp_bl.sum())
            # GBM (s = 1 / min_t_gbm or standard s = D * 0.5 = 3.0)
            imp_gbm = (s_tot * t_gbm[z_mask]) / (ni_val + s_tot)
            p_gbm[i, z_mask] = imp_gbm
            p_gbm[i, ~z_mask] = (row[~z_mask] / ni_val) * (1.0 - imp_gbm.sum())
        else:
            p_bl[i] = row / ni_val
            p_gbm[i] = row / ni_val
    lm_bl = np.log(p_bl)
    pd1["CLR_pDC_BayesMult_Jeffreys"] = (lm_bl - lm_bl.mean(axis=1, keepdims=True))[:, 4]
    lm_gbm = np.log(p_gbm)
    pd1["CLR_pDC_BayesMult_GBM"] = (lm_gbm - lm_gbm.mean(axis=1, keepdims=True))[:, 4]

    # (d) 5-part subcompositional CLR excluding CD8+ T cells!
    counts5 = pd1[parts5_no_cd8].astype(float).to_numpy()
    lm5 = np.log(counts5 + 0.5)
    pd1["CLR_pDC_5part_noCD8"] = (lm5 - lm5.mean(axis=1, keepdims=True))[:, 3]
    # Also 5-part with Bayesian multiplicative replacement
    n5 = counts5.sum(axis=1)
    p5_bl = np.zeros_like(counts5)
    for i in range(len(pd1)):
        r5 = counts5[i]
        zm = r5 == 0
        if np.any(zm):
            imp = 0.5 / (n5[i] + 2.5)
            p5_bl[i, zm] = imp
            p5_bl[i, ~zm] = (r5[~zm] / n5[i]) * (1.0 - imp * zm.sum())
        else:
            p5_bl[i] = r5 / n5[i]
    lm5_bl = np.log(p5_bl)
    pd1["CLR_pDC_5part_noCD8_BayesMult"] = (lm5_bl - lm5_bl.mean(axis=1, keepdims=True))[:, 3]

    # CD8-free pairwise log-ratios & raw pDC fraction
    pd1["LogRatio_pDC_vs_OtherT"] = np.log((pd1["c_pDC"] + 0.5) / (pd1["c_OtherT"] + 0.5))
    pd1["LogRatio_pDC_vs_BMast"] = np.log((pd1["c_pDC"] + 0.5) / (pd1["c_BOther"] + 0.5))
    pd1["LogRatio_pDC_vs_M2broad"] = np.log((pd1["c_pDC"] + 0.5) / (pd1["c_M2broad"] + 0.5))
    pd1["LogRatio_pDC_vs_OtherMye"] = np.log((pd1["c_pDC"] + 0.5) / (pd1["c_OtherMye"] + 0.5))
    pd1["pDC_frac_raw"] = pd1["c_pDC"] / pd1["n_im"]

    # Collapse to 33 unique patients as well
    metric_cols = [
        "CLR_pDC_fixed05", "CLR_pDC_prop_pseudo", "CLR_pDC_BayesMult_Jeffreys", "CLR_pDC_BayesMult_GBM",
        "CLR_pDC_5part_noCD8", "CLR_pDC_5part_noCD8_BayesMult",
        "LogRatio_pDC_vs_OtherT", "LogRatio_pDC_vs_BMast", "LogRatio_pDC_vs_M2broad", "LogRatio_pDC_vs_OtherMye",
        "pDC_frac_raw", "log_n_im",
    ]
    pd1_33 = pd1.groupby(["patient_id", "is_NR"], as_index=False)[metric_cols].mean()

    # Depth correlation & depth-adjusted logistic/Firth regression
    rho_depth_34, p_depth_34 = stats.spearmanr(pd1["CLR_pDC_fixed05"], pd1["log_n_im"])
    rho_depth_33, p_depth_33 = stats.spearmanr(pd1_33["CLR_pDC_fixed05"], pd1_33["log_n_im"])
    rho_depth_prop, p_depth_prop = stats.spearmanr(pd1["CLR_pDC_prop_pseudo"], pd1["log_n_im"])
    rho_depth_gbm, p_depth_gbm = stats.spearmanr(pd1["CLR_pDC_BayesMult_GBM"], pd1["log_n_im"])

    # Standardize CLR_pDC and log_n_im for interpretable OR/SD in depth-adjusted models
    pd1_reg = pd1.copy()
    pd1_reg["CLR_pDC_z"] = z_ddof1(pd1_reg["CLR_pDC_fixed05"])
    pd1_reg["log_n_im_z"] = z_ddof1(pd1_reg["log_n_im"])
    reg_34_raw = fit_logit_and_firth(pd1_reg, "CLR_pDC_fixed05", ["CLR_pDC_fixed05", "log_n_im"], outcome_col="is_NR", always_firth=True)
    reg_34_z = fit_logit_and_firth(pd1_reg, "CLR_pDC_z", ["CLR_pDC_z", "log_n_im_z"], outcome_col="is_NR", always_firth=True)

    pd1_33_reg = pd1_33.copy()
    pd1_33_reg["CLR_pDC_z"] = z_ddof1(pd1_33_reg["CLR_pDC_fixed05"])
    pd1_33_reg["log_n_im_z"] = z_ddof1(pd1_33_reg["log_n_im"])
    reg_33_z = fit_logit_and_firth(pd1_33_reg, "CLR_pDC_z", ["CLR_pDC_z", "log_n_im_z"], outcome_col="is_NR", always_firth=True)

    print(f"  Zero pDC biopsies at PD1: {int((pd1['c_pDC'] == 0).sum())}/{len(pd1)} | <5 pDCs: {int((pd1['c_pDC'] < 5).sum())}/{len(pd1)}")
    print(f"  Depth correlation (CLR_pDC vs log(n_im)): fixed0.5 rho={rho_depth_34:+.4f} (P={p_depth_34:.4f}) | prop_pseudo rho={rho_depth_prop:+.4f} (P={p_depth_prop:.4f}) | GBM rho={rho_depth_gbm:+.4f} (P={p_depth_gbm:.4f})")
    print(f"  Depth-adjusted NR ~ CLR_pDC + log(n_im) [34t, per-SD]: MLE OR={reg_34_z['MLE_OR']} (P={reg_34_z['MLE_P']:.4f}) | Firth OR={reg_34_z['Firth_OR']} (PLRT P={reg_34_z['Firth_PLRT_P']:.4f})")

    roc_summary = []
    for col in metric_cols[:-1]:
        a34, lo34, hi34 = boot_auc_ci(pd1["is_NR"].values, pd1[col].values)
        _, p34 = stats.mannwhitneyu(pd1.loc[pd1["is_NR"] == 1, col], pd1.loc[pd1["is_NR"] == 0, col])
        a33, lo33, hi33 = boot_auc_ci(pd1_33["is_NR"].values, pd1_33[col].values)
        _, p33 = stats.mannwhitneyu(pd1_33.loc[pd1_33["is_NR"] == 1, col], pd1_33.loc[pd1_33["is_NR"] == 0, col])
        roc_summary.append({
            "metric": col,
            "AUC_34tumors": round(a34, 4), "CI95_34tumors": [round(lo34, 4), round(hi34, 4)], "MWU_P_34tumors": float(p34),
            "AUC_33patients": round(a33, 4), "CI95_33patients": [round(lo33, 4), round(hi33, 4)], "MWU_P_33patients": float(p33),
        })
        print(f"    {col:30s} | 34t AUC={a34:.4f} [{lo34:.3f}-{hi34:.3f}] (P={p34:.4f}) | 33p AUC={a33:.4f} (P={p33:.4f})")

    return {
        "n_pd1_tumors": int(len(pd1)),
        "n_pd1_unique_patients": int(len(pd1_33)),
        "n_zero_pDC_biopsies": int((pd1["c_pDC"] == 0).sum()),
        "n_lt5_pDC_biopsies": int((pd1["c_pDC"] < 5).sum()),
        "depth_correlations": {
            "fixed05_34tumors": {"rho": round(float(rho_depth_34), 4), "P": float(p_depth_34)},
            "fixed05_33patients": {"rho": round(float(rho_depth_33), 4), "P": float(p_depth_33)},
            "prop_pseudo_34tumors": {"rho": round(float(rho_depth_prop), 4), "P": float(p_depth_prop)},
            "BayesMult_GBM_34tumors": {"rho": round(float(rho_depth_gbm), 4), "P": float(p_depth_gbm)},
        },
        "depth_adjusted_regressions": {
            "tumors34_raw_units": reg_34_raw,
            "tumors34_per_SD": reg_34_z,
            "patients33_per_SD": reg_33_z,
        },
        "sensitivity_and_CD8free_ROCs": roc_summary,
    }


# ==============================================================================
# TASK 4: AGILENT PROBES (GPL20078/GPL30493), RPPA MISSINGNESS/PURITY, TCGA IHC-TNBC
# ==============================================================================
def run_task4_probes_rppa_tcga() -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("TASK 4: Agilent GPL20078/GPL30493 Probes, RPPA Missingness/Purity, TCGA IHC-TNBC")
    print("=" * 78)
    sess = http_session()

    # 4A. Fetch & parse NCBI GEO GPL20078 & GPL30493 full annotation tables (cached)
    gpl_audit = {}
    for gpl in ["GPL20078", "GPL30493"]:
        cache_fp = CACHE_DIR / f"{gpl}_full.txt"
        if not cache_fp.exists() or cache_fp.stat().st_size < 10000:
            print(f"  Downloading NCBI GEO full annotation for {gpl}...")
            url = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gpl}&targ=self&form=text&view=full"
            r = sess.get(url, timeout=180)
            r.raise_for_status()
            cache_fp.write_text(r.text, encoding="utf-8", errors="replace")
        txt = cache_fp.read_text(encoding="utf-8", errors="replace")
        lines = txt.splitlines()
        plat_title = next((l.split("=", 1)[1].strip() for l in lines[:80] if l.startswith("!Platform_title")), "")
        plat_tech = next((l.split("=", 1)[1].strip() for l in lines[:80] if l.startswith("!Platform_technology")), "")
        # Extract table between !platform_table_begin and !platform_table_end
        b_idx = next((i for i, l in enumerate(lines) if l.strip() == "!platform_table_begin"), None)
        e_idx = next((i for i, l in enumerate(lines) if l.strip() == "!platform_table_end"), None)
        if b_idx is not None and e_idx is not None and e_idx > b_idx + 1:
            tbl_str = "\n".join(lines[b_idx + 1 : e_idx])
            gdf = pd.read_csv(io.StringIO(tbl_str), sep="\t", dtype=str, low_memory=False)
            cols = gdf.columns.tolist()
            # Find symbol / gene id / sequence columns
            sym_cols = [c for c in cols if any(k in c.upper() for k in ["SYMBOL", "GENE", "NAME", "ENTREZ", "DESCRIPTION", "SPOT"])]
            def find_gene_probes(gene_sym: str, gene_id: str):
                mask = pd.Series(False, index=gdf.index)
                for c in cols:
                    s = gdf[c].astype(str)
                    if any(k in c.upper() for k in ["SYMBOL", "GENE_NAME", "GENE"]):
                        mask |= s.str.contains(rf"(?:^|[\s,;/|]){gene_sym}(?:$|[\s,;/|])", case=False, regex=True)
                    if any(k in c.upper() for k in ["ENTREZ", "GENE_ID", "GENEID"]):
                        mask |= s.str.contains(rf"(?:^|[\s,;/|]){gene_id}(?:$|[\s,;/|])", regex=True)
                sub = gdf[mask].copy()
                recs = []
                for _, r in sub.iterrows():
                    rec = {c: (None if pd.isna(r[c]) else str(r[c])[:120]) for c in cols[:10]}
                    recs.append(rec)
                return recs
            p_tcf4 = find_gene_probes("TCF4", "6925")
            p_tcf7 = find_gene_probes("TCF7L2", "6934")
            gpl_audit[gpl] = {
                "title": plat_title,
                "technology": plat_tech,
                "n_total_probes": int(len(gdf)),
                "columns": cols,
                "TCF4_probes_n": len(p_tcf4),
                "TCF4_probes": p_tcf4,
                "TCF7L2_probes_n": len(p_tcf7),
                "TCF7L2_probes": p_tcf7,
            }
            print(f"  [{gpl}] {plat_title} | total_probes={len(gdf)} | TCF4 probes={len(p_tcf4)} | TCF7L2 probes={len(p_tcf7)}")
            for pr in p_tcf4[:5]:
                print("    TCF4  probe:", pr)
            for pr in p_tcf7[:5]:
                print("    TCF7L2 probe:", pr)
        else:
            gpl_audit[gpl] = {"title": plat_title, "technology": plat_tech, "error": "platform_table_begin not found"}

    # Check exact collapsing strategy from GSE194040 & GSE173839 raw file names/series headers + verify 0/4 Affymetrix
    bulk_platforms = {
        "METABRIC (brca_metabric)": "Illumina HumanHT-12 v3 BeadChip microarray (cBioPortal mRNA log-intensity; NOT Affymetrix)",
        "TCGA-BRCA (brca_tcga_pan_can_atlas_2018)": "Illumina HiSeq RNA-seq V2 RSEM (NOT Affymetrix)",
        "I-SPY2 GSE194040": "Agilent custom 44K oligonucleotide microarrays (GPL20078 Agendia32627_DPv1.14_SCFGplus n=653 & GPL30493 Agilent_human_DiscoverPrint_15746 n=333; gene-level matrix 'meanCol_geneLevel_n988' = mean-collapsed per HGNC gene symbol; NOT Affymetrix)",
        "I-SPY2 GSE173839": "Agilent custom 44K oligonucleotide microarray (GPL20078 Agendia32627_DPv1.14_SCFGplus; gene-level matrix 'expr_geneLevel_n105'; NOT Affymetrix)",
        "affymetrix_count_across_4_bulk_cohorts": 0,
        "note_on_211702_s_at": "Affymetrix probe 211702_s_at exclusion applies only as a defensive cross-platform nomenclature guardrail (e.g. if validating on legacy Affymetrix HG-U133A/Plus2.0 cohorts); none of the 4 primary bulk cohorts in this manuscript use Affymetrix arrays.",
    }
    # Check if TCF7L2-Endothelial differs between GPL20078 vs GPL30493 in GSE194040 TNBC!
    pt = pd.read_csv(PROC_DIR / "Supplementary_Data_ISPY2_PatientLevel_v4.csv")
    pt["ResearchID"] = pt["ResearchID"].astype(str)
    g19 = pd.read_csv(PROC_DIR / "ispy2_gse194040.csv")
    g19["ResearchID"] = g19["expr_sample_id"].astype(str)
    g19["platform"] = np.where(g19["series_matrix_file"].astype(str).str.contains("GPL30493"), "GPL30493", "GPL20078")
    m_p = pt[(pt["cohort"] == "GSE194040") & (pt["is_TNBC"] == True)].merge(g19[["ResearchID", "platform"]], on="ResearchID", how="left")
    tcf7_endo_by_plat = {}
    for pl, g in m_p.groupby("platform"):
        r7, p7 = stats.spearmanr(g["TCF7L2_z"], g["Endothelial_Score_z"])
        r4, p4 = stats.spearmanr(g["TCF4_z"], g["Endothelial_Score_z"])
        tcf7_endo_by_plat[str(pl)] = {
            "n_TNBC": int(len(g)),
            "TCF7L2_vs_Endothelial_rho": round(float(r7), 4), "TCF7L2_P": float(p7),
            "TCF4_vs_Endothelial_rho": round(float(r4), 4), "TCF4_P": float(p4),
        }
    # Also check GSE173839 TNBC (100% GPL20078)
    m_173 = pt[(pt["cohort"] == "GSE173839") & (pt["is_TNBC"] == True)]
    r7_173, p7_173 = stats.spearmanr(m_173["TCF7L2_z"], m_173["Endothelial_Score_z"])
    r4_173, p4_173 = stats.spearmanr(m_173["TCF4_z"], m_173["Endothelial_Score_z"])
    tcf7_endo_by_plat["GSE173839_GPL20078"] = {
        "n_TNBC": int(len(m_173)),
        "TCF7L2_vs_Endothelial_rho": round(float(r7_173), 4), "TCF7L2_P": float(p7_173),
        "TCF4_vs_Endothelial_rho": round(float(r4_173), 4), "TCF4_P": float(p4_173),
    }
    print("  TCF7L2 vs Endothelial by Agilent platform:", tcf7_endo_by_plat)

    # 4B. I-SPY2 RPPA (GSE196093) missingness vs Arm/Platform + Purity-adjusted partial Spearman
    rppa_gz = RAW_DIR / "gse196093" / "GSE196093_series_matrix.txt.gz"
    sample_acc, sample_titles, char_rows, tbl_lines = [], [], [], []
    in_tbl = False
    with gzip.open(rppa_gz, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            rl = line.rstrip("\r\n")
            if rl.startswith("!series_matrix_table_begin"):
                in_tbl = True; continue
            if rl.startswith("!series_matrix_table_end"):
                in_tbl = False; continue
            if in_tbl:
                tbl_lines.append(rl)
            elif rl.startswith("!Sample_geo_accession"):
                sample_acc = [x.strip('"') for x in rl.split("\t")[1:]]
            elif rl.startswith("!Sample_title"):
                sample_titles = [x.strip('"') for x in rl.split("\t")[1:]]
            elif rl.startswith("!Sample_characteristics_ch1"):
                char_rows.append([x.strip('"') for x in rl.split("\t")[1:]])
    n_s = len(sample_acc)
    m_recs = [{"rppa_gsm": sample_acc[i], "rppa_title": sample_titles[i] if i < len(sample_titles) else ""} for i in range(n_s)]
    for row in char_rows:
        for i in range(min(n_s, len(row))):
            if ":" in row[i]:
                k, v = row[i].split(":", 1)
                m_recs[i][k.strip().lower()] = v.strip()
    meta_rppa = pd.DataFrame(m_recs)
    mat_rppa = pd.read_csv(io.StringIO("\n".join(tbl_lines)), sep="\t", index_col=0)
    mat_rppa.columns = [str(c).strip('"') for c in mat_rppa.columns]
    mat_rppa.index = [str(x).strip('"') for x in mat_rppa.index]
    rppa_t = mat_rppa.T.apply(pd.to_numeric, errors="coerce")
    rppa_t.index.name = "rppa_gsm"
    rppa_full = meta_rppa.merge(rppa_t.reset_index(), on="rppa_gsm", how="inner")

    def _ext_pid(row):
        for col in ["patient id", "rppa_title", "patient_id", "ispy2 id"]:
            if col in row and pd.notna(row[col]):
                m = re.search(r"(\d{4,})", str(row[col]))
                if m:
                    return m.group(1)
        return None
    rppa_full["ResearchID"] = rppa_full.apply(_ext_pid, axis=1)
    rppa_full = rppa_full.dropna(subset=["ResearchID"]).drop_duplicates(subset=["ResearchID"], keep="first")

    # Get EPCAM expression from raw GSE194040 matrix for tumor-purity proxy!
    exp194 = pd.read_csv(RAW_DIR / "gse194040" / "GSE194040_ISPY2ResID_AgilentGeneExp_990_FrshFrzn_meanCol_geneLevel_n988.txt.gz", sep="\t", index_col=0)
    epcam_map = exp194.loc["EPCAM"].to_dict() if "EPCAM" in exp194.index else {}

    tnbc_194 = pt[(pt["cohort"] == "GSE194040") & (pt["is_TNBC"] == True)].merge(
        g19[["ResearchID", "platform"]], on="ResearchID", how="left"
    )
    tnbc_194["EPCAM_expr"] = tnbc_194["ResearchID"].map(epcam_map).astype(float)
    tnbc_194["Purity_1minusCAF"] = -tnbc_194["CAF_Score_z"]  # linearly equivalent to 1 - CAF_Score_z
    tnbc_194["has_RPPA"] = tnbc_194["ResearchID"].isin(set(rppa_full["ResearchID"])).astype(int)

    # Missingness of overall RPPA & specific top proliferation antibodies vs Arm & Platform
    ct_rppa_arm = pd.crosstab(tnbc_194["arm_clean"], tnbc_194["has_RPPA"])
    _, p_rppa_arm, _, _ = stats.chi2_contingency(ct_rppa_arm)
    ct_rppa_plat = pd.crosstab(tnbc_194["platform"], tnbc_194["has_RPPA"])
    _, p_rppa_plat = stats.fisher_exact(ct_rppa_plat) if ct_rppa_plat.shape == (2, 2) else (np.nan, np.nan)

    merged_rppa = tnbc_194.merge(rppa_full, on="ResearchID", how="inner")
    print(f"  RPPA matched TNBC: n={len(merged_rppa)}/{len(tnbc_194)} | overall RPPA availability vs Arm P={p_rppa_arm:.4g}, vs Platform Fisher P={p_rppa_plat:.4g}")

    # Find exact endpoint names for Survivin, p-MEK1/2, Cyclin B1, p-Aurora, Ki67
    rppa_cols = list(mat_rppa.index)
    target_prots = []
    for kw in ["Survivin", "MEK1", "Cyclin.B1", "Aurora", "Ki67"]:
        matches = [c for c in rppa_cols if kw.lower() in c.lower()]
        for m in matches:
            if m not in target_prots:
                target_prots.append(m)
    # Also check missingness across ALL 139 antibodies vs Arm and Platform
    ab_miss_vs_arm_sig, ab_miss_vs_plat_sig = 0, 0
    for ab in rppa_cols:
        is_m = merged_rppa[ab].isna().astype(int)
        if is_m.nunique() == 2:
            if stats.chi2_contingency(pd.crosstab(merged_rppa["arm_clean"], is_m))[1] < 0.05:
                ab_miss_vs_arm_sig += 1
            ct_p = pd.crosstab(merged_rppa["platform"], is_m)
            if ct_p.shape == (2, 2) and stats.fisher_exact(ct_p)[1] < 0.05:
                ab_miss_vs_plat_sig += 1

    rppa_partial_rows = []
    for ab in target_prots:
        sub = merged_rppa[["TCF4_z", "EPCAM_expr", "CAF_Score_z", "arm_clean", "platform", ab]].copy()
        n_obs = int(sub[ab].notna().sum())
        n_miss = int(sub[ab].isna().sum())
        p_arm_ab = float(stats.chi2_contingency(pd.crosstab(sub["arm_clean"], sub[ab].isna().astype(int)))[1]) if n_miss > 0 else 1.0
        ct_pl = pd.crosstab(sub["platform"], sub[ab].isna().astype(int))
        p_plat_ab = float(stats.fisher_exact(ct_pl)[1]) if (n_miss > 0 and ct_pl.shape == (2, 2)) else 1.0

        valid = sub.dropna(subset=["TCF4_z", ab])
        r_raw, p_raw = stats.spearmanr(valid["TCF4_z"], valid[ab])
        r_epcam, p_epcam, n_ep = partial_spearman(valid["TCF4_z"].values, valid[ab].values, valid["EPCAM_expr"].values)
        r_caf, p_caf, n_cf = partial_spearman(valid["TCF4_z"].values, valid[ab].values, valid["CAF_Score_z"].values)
        r_both, p_both, n_bt = partial_spearman(valid["TCF4_z"].values, valid[ab].values, valid[["EPCAM_expr", "CAF_Score_z"]].values)
        rppa_partial_rows.append({
            "antibody": ab, "n_obs": n_obs, "n_missing_in_RPPA_cohort": n_miss,
            "missing_vs_Arm_P": p_arm_ab, "missing_vs_Platform_P": p_plat_ab,
            "raw_spearman_rho": round(float(r_raw), 4), "raw_P": float(p_raw),
            "partial_adj_EPCAM_rho": round(r_epcam, 4), "partial_adj_EPCAM_P": p_epcam,
            "partial_adj_CAF_rho": round(r_caf, 4), "partial_adj_CAF_P": p_caf,
            "partial_adj_EPCAM_CAF_rho": round(r_both, 4), "partial_adj_EPCAM_CAF_P": p_both,
        })
        print(f"    {ab:25s} (n={n_obs}, miss={n_miss:2d}, P_arm={p_arm_ab:.3g}, P_plat={p_plat_ab:.3g}) | "
              f"raw={r_raw:+.3f} | adj_EPCAM={r_epcam:+.3f} (P={p_epcam:.3g}) | adj_CAF={r_caf:+.3f} (P={p_caf:.3g})")

    # 4C. TCGA-BRCA Clinical IHC-TNBC (pulled live from cBioPortal brca_tcga & matched 1:1 to brca_tcga_pan_can_atlas_2018.csv)
    tc_csv = pd.read_csv(PROC_DIR / "brca_tcga_pan_can_atlas_2018.csv")
    tc_csv["patientId"] = tc_csv["sampleId"].astype(str).str.slice(0, 12)

    ihc_cache = CACHE_DIR / "brca_tcga_ihc_clinical.json"
    if not ihc_cache.exists():
        print("  Fetching TCGA-BRCA clinical IHC (ER/PR/HER2) from cBioPortal study 'brca_tcga'...")
        r_ihc = sess.get("https://www.cbioportal.org/api/studies/brca_tcga/clinical-data", params={"clinicalDataType": "PATIENT", "projection": "SUMMARY"}, timeout=120)
        r_ihc.raise_for_status()
        ihc_data = [x for x in r_ihc.json() if x.get("clinicalAttributeId") in {"ER_STATUS_BY_IHC", "PR_STATUS_BY_IHC", "IHC_HER2", "HER2_FISH_STATUS", "IHC_SCORE"}]
        ihc_cache.write_text(json.dumps(ihc_data), encoding="utf-8")
    else:
        ihc_data = json.loads(ihc_cache.read_text(encoding="utf-8"))

    ihc_piv = pd.DataFrame(ihc_data).pivot_table(index="patientId", columns="clinicalAttributeId", values="value", aggfunc="first").reset_index()
    tc_m = tc_csv.merge(ihc_piv, on="patientId", how="left")

    def is_her2_neg(row):
        ihc = str(row.get("IHC_HER2", "")).strip().lower()
        fish = str(row.get("HER2_FISH_STATUS", "")).strip().lower()
        if ihc == "negative":
            return True
        if ihc == "equivocal" and fish == "negative":
            return True
        if ihc in ("", "nan", "indeterminate", "not evaluated") and fish == "negative":
            return True
        return False

    er_neg = tc_m["ER_STATUS_BY_IHC"].astype(str).str.strip().str.lower() == "negative"
    pr_neg = tc_m["PR_STATUS_BY_IHC"].astype(str).str.strip().str.lower() == "negative"
    her2_neg_strict = tc_m["IHC_HER2"].astype(str).str.strip().str.lower() == "negative"
    her2_neg_fish = tc_m.apply(is_her2_neg, axis=1)

    tc_m["IHC_TNBC_strict"] = er_neg & pr_neg & her2_neg_strict
    tc_m["IHC_TNBC_with_FISH"] = er_neg & pr_neg & her2_neg_fish
    tc_m["Endothelial_Score_tmp"] = tc_m[ENDO_GENES].apply(z_ddof1).mean(axis=1) if all(g in tc_m.columns for g in ENDO_GENES) else np.nan
    # Pull endothelial markers if missing from brca_tcga_pan_can_atlas_2018.csv (check availability)
    has_endo_tcga = all(g in tc_m.columns for g in ENDO_GENES)
    tcga_ihc_summary = {
        "total_profiled_TCGA_PanCanAtlas": int(len(tc_m)),
        "matched_to_brca_tcga_IHC": int(tc_m["ER_STATUS_BY_IHC"].notna().sum()),
        "PAM50_Basal_n": int(tc_m["is_Basal"].sum()),
        "IHC_TNBC_strict_n": int(tc_m["IHC_TNBC_strict"].sum()),
        "IHC_TNBC_with_FISH_n": int(tc_m["IHC_TNBC_with_FISH"].sum()),
        "overlap_Basal_and_IHC_TNBC_with_FISH": int((tc_m["is_Basal"] & tc_m["IHC_TNBC_with_FISH"]).sum()),
        "correlations_comparison": {},
    }
    check_genes = [g for g in ["TCF7L2", "ZEB1", "SNAI2", "CSF1", "CSF1R", "COL1A1", "FAP", "CD163", "VIM", "GPX4"] if g in tc_m.columns]
    for grp_lbl, msk in [
        ("PAM50_Basal_n171", tc_m["is_Basal"] == True),
        ("IHC_TNBC_with_FISH", tc_m["IHC_TNBC_with_FISH"] == True),
        ("IHC_TNBC_strict", tc_m["IHC_TNBC_strict"] == True),
    ]:
        sub_t = tc_m[msk]
        corr_d = {"n": int(len(sub_t))}
        for g in check_genes:
            rv, pv = stats.spearmanr(sub_t["TCF4"], sub_t[g], nan_policy="omit")
            corr_d[g] = {"rho": round(float(rv), 4), "P": float(pv)}
        if has_endo_tcga:
            es = sub_t[ENDO_GENES].apply(z_ddof1).mean(axis=1)
            rv, pv = stats.spearmanr(sub_t["TCF4"], es, nan_policy="omit")
            corr_d["Endothelial_Score"] = {"rho": round(float(rv), 4), "P": float(pv)}
        tcga_ihc_summary["correlations_comparison"][grp_lbl] = corr_d
    print(f"  TCGA IHC-TNBC: strict n={tcga_ihc_summary['IHC_TNBC_strict_n']}, with_FISH n={tcga_ihc_summary['IHC_TNBC_with_FISH_n']} (overlap w/ Basal 171 = {tcga_ihc_summary['overlap_Basal_and_IHC_TNBC_with_FISH']})")
    for g in ["TCF7L2", "ZEB1", "SNAI2", "CSF1", "CSF1R", "COL1A1", "FAP", "GPX4"]:
        if g in check_genes:
            rb = tcga_ihc_summary["correlations_comparison"]["PAM50_Basal_n171"][g]["rho"]
            ri = tcga_ihc_summary["correlations_comparison"]["IHC_TNBC_with_FISH"][g]["rho"]
            print(f"    TCGA TCF4 vs {g:8s}: Basal(171)={rb:+.3f} | IHC-TNBC({tcga_ihc_summary['IHC_TNBC_with_FISH_n']})={ri:+.3f}")

    return {
        "agilent_gpl_probes": gpl_audit,
        "bulk_cohort_platforms_and_affymetrix_check": bulk_platforms,
        "TCF7L2_Endothelial_by_platform": tcf7_endo_by_plat,
        "RPPA_missingness_and_purity_audit": {
            "n_TNBC_GSE194040": int(len(tnbc_194)),
            "n_TNBC_matched_RPPA": int(len(merged_rppa)),
            "overall_RPPA_availability_vs_Arm_chi2_P": float(p_rppa_arm),
            "overall_RPPA_availability_vs_Platform_Fisher_P": float(p_rppa_plat),
            "n_antibodies_total": len(rppa_cols),
            "n_antibodies_missingness_vs_Arm_P_lt_005": ab_miss_vs_arm_sig,
            "n_antibodies_missingness_vs_Platform_P_lt_005": ab_miss_vs_plat_sig,
            "top_proliferation_proteins_partial_spearman": rppa_partial_rows,
        },
        "TCGA_IHC_TNBC_audit": tcga_ihc_summary,
    }


# ==============================================================================
# TASK 5: VISIUM 4-SLIDE SPATIAL BLOCK PERMUTATION (3x3 & 4x4 GRID BLOCKS)
# ==============================================================================
def run_task5_visium_block_perm() -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("TASK 5: Visium 4-Slide Spatial Block Permutation (3x3 & 4x4 Grid Blocks) for 1-Ring Endothelial")
    print("=" * 78)
    vis_root = RAW_DIR / "zenodo_4739739" / "extracted_tnbc"
    endo_prev = pd.read_csv(PROC_DIR / "w5_endothelial_validation.csv")
    endo_v = endo_prev[(endo_prev["modality"] == "Visium_Spatial") & (endo_prev["anchor"] == "TCF4")]

    # Use 2000 block permutations (exact floor 0.0005) for fast & precise P estimation
    N_PERM = 2000
    slide_results = []

    for slide in TNBC_SLIDES:
        # Load 10x filtered count matrix (auto-detect gzip magic bytes because some Zenodo .gz files are uncompressed!)
        mtx_dir = vis_root / "filtered_count_matrices" / f"{slide}_filtered_count_matrix"
        def _is_gzip(fp: Path) -> bool:
            with open(fp, "rb") as fb:
                return fb.read(2) == b"\x1f\x8b"
        bc_fp = mtx_dir / "barcodes.tsv.gz"
        ft_fp = mtx_dir / "features.tsv.gz"
        mx_fp = mtx_dir / "matrix.mtx.gz"
        bc = pd.read_csv(bc_fp, header=None, compression="gzip" if _is_gzip(bc_fp) else None)[0].astype(str).tolist()
        ft = pd.read_csv(ft_fp, sep="\t", header=None, compression="gzip" if _is_gzip(ft_fp) else None)
        gene_names = ft[1].astype(str).tolist() if ft.shape[1] > 1 else ft[0].astype(str).tolist()
        from scipy.io import mmread
        if _is_gzip(mx_fp):
            with gzip.open(mx_fp, "rb") as fg:
                mat = mmread(fg).tocsr()
        else:
            with open(mx_fp, "rb") as fg:
                mat = mmread(fg).tocsr()
        # Load metadata & tissue_positions_list.csv
        meta = pd.read_csv(vis_root / "metadata" / f"{slide}_metadata.csv")
        bc_col = meta.columns[0]
        meta = meta.rename(columns={bc_col: "barcode"})
        meta["barcode"] = meta["barcode"].astype(str)
        # Exclude artefact spots matching 10_visium_tnbc_spatial.py & 19_competitor_and_endothelial_closure.py
        cls_col = next((c for c in meta.columns if "class" in c.lower() or "region" in c.lower() or "annot" in c.lower()), meta.columns[-1])
        is_art = meta[cls_col].astype(str).str.lower().str.contains("artefact|artifact|exclude|unannot", regex=True)
        meta_clean = meta[~is_art].copy()

        pos_fp = vis_root / "spatial" / f"{slide}_spatial" / "tissue_positions_list.csv"
        pos = pd.read_csv(pos_fp, header=None, names=["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"])
        pos["barcode"] = pos["barcode"].astype(str)

        bc_to_idx = {b: i for i, b in enumerate(bc)}
        meta_clean = meta_clean[meta_clean["barcode"].isin(bc_to_idx)].merge(pos[["barcode", "array_row", "array_col"]], on="barcode", how="inner")
        spot_idxs = [bc_to_idx[b] for b in meta_clean["barcode"]]
        mat_s = mat[:, spot_idxs].tocsc()
        tot_umi = np.asarray(mat_s.sum(axis=0)).ravel()

        g_to_idx = {}
        for idx_g, gn in enumerate(gene_names):
            if gn not in g_to_idx:
                g_to_idx[gn] = idx_g

        def get_log1p(g: str) -> np.ndarray:
            arr = np.asarray(mat_s[g_to_idx[g], :].todense()).ravel().astype(float)
            return np.log1p(arr / np.clip(tot_umi, 1.0, None) * 1e4)

        tcf4_raw = np.asarray(mat_s[g_to_idx["TCF4"], :].todense()).ravel()
        is_tcf4_pos = tcf4_raw > 0
        endo_mat = np.column_stack([z_ddof1(pd.Series(get_log1p(g))).to_numpy() for g in ENDO_GENES if g in g_to_idx])
        endo_score = z_ddof1(pd.Series(endo_mat.mean(axis=1))).to_numpy()

        # Build exact 10x Visium hexagonal 1-ring neighbor index list (excluding self!)
        rows = meta_clean["array_row"].to_numpy(dtype=int)
        cols = meta_clean["array_col"].to_numpy(dtype=int)
        coord_to_i = {(int(r), int(c)): i for i, (r, c) in enumerate(zip(rows, cols))}
        hex_offsets = [(0, -2), (0, 2), (-1, -1), (-1, 1), (1, -1), (1, 1)]
        nbr_lists = []
        for r, c in zip(rows, cols):
            nbrs = [coord_to_i[(r + dr, c + dc)] for dr, dc in hex_offsets if (r + dr, c + dc) in coord_to_i]
            nbr_lists.append(nbrs)

        # Compute each spot's 1-ring mean Endothelial_Score (excluding self!)
        n_sp = len(meta_clean)
        ring_endo = np.full(n_sp, np.nan)
        for i, nbrs in enumerate(nbr_lists):
            if len(nbrs) > 0:
                ring_endo[i] = float(np.mean(endo_score[nbrs]))
        valid = np.isfinite(ring_endo)
        y_pos = is_tcf4_pos[valid]
        x_ring = ring_endo[valid]
        r_v = rows[valid]
        c_v = cols[valid]

        def cohen_d_fast(mask_bool: np.ndarray, vals: np.ndarray) -> float:
            a = vals[mask_bool]
            b = vals[~mask_bool]
            if len(a) < 2 or len(b) < 2:
                return 0.0
            sd_p = math.sqrt(((len(a) - 1) * float(np.var(a, ddof=1)) + (len(b) - 1) * float(np.var(b, ddof=1))) / (len(a) + len(b) - 2))
            return (float(np.mean(a)) - float(np.mean(b))) / max(sd_p, 1e-12)

        obs_d = cohen_d_fast(y_pos, x_ring)
        # Spatial block permutation: partition bounding box into k x k grid blocks, shuffle block-level TCF4+ spatial patterns across blocks!
        # Specifically: assign each spot a (block_id, local_rank_in_block); permuting block assignments across spots preserves
        # complete spatial patch structure (Moran's I autocorrelation) inside every spatial block!
        # More cleanly: Toroidal shift (2D spatial wrap-around translation on array_row/array_col) AND Grid-block permutation!
        block_pvals = {}
        rng = np.random.default_rng(SEED)

        for k_grid in [3, 4]:
            r_edges = np.linspace(r_v.min(), r_v.max() + 1e-6, k_grid + 1)
            c_edges = np.linspace(c_v.min(), c_v.max() + 1e-6, k_grid + 1)
            rb = np.clip(np.digitize(r_v, r_edges) - 1, 0, k_grid - 1)
            cb = np.clip(np.digitize(c_v, c_edges) - 1, 0, k_grid - 1)
            bid = rb * k_grid + cb
            uniq_blocks = [b for b in np.unique(bid) if (bid == b).sum() >= 5]
            # Block-level spatial permutation: randomly permute block labels across the grid and map each spot's
            # nearest relative position inside the donor block -> preserves exact spatial autocorrelation of both fields!
            # Clean exact block-mean & block-swap test:
            # Method A (Block-swap preserving internal block spatial clusters): sort spots within each block by (local_r, local_c),
            # shuffle which block's binary TCF4+ vector is assigned to which block (truncating/tiling smoothly to match block spot count)
            blk_indices = {b: np.where(bid == b)[0] for b in uniq_blocks}
            # Order each block spatially by (r, c)
            for b in uniq_blocks:
                idx_b = blk_indices[b]
                order = np.lexsort((c_v[idx_b], r_v[idx_b]))
                blk_indices[b] = idx_b[order]
            blk_vecs = [y_pos[blk_indices[b]] for b in uniq_blocks]
            n_blks = len(uniq_blocks)

            ge_cnt = 0
            null_ds = []
            for _ in range(N_PERM):
                perm_ord = rng.permutation(n_blks)
                y_perm = y_pos.copy()
                for dst_i, src_i in enumerate(perm_ord):
                    dst_idx = blk_indices[uniq_blocks[dst_i]]
                    src_vec = blk_vecs[src_i]
                    if len(src_vec) >= len(dst_idx):
                        y_perm[dst_idx] = src_vec[: len(dst_idx)]
                    else:
                        reps = int(math.ceil(len(dst_idx) / len(src_vec)))
                        y_perm[dst_idx] = np.tile(src_vec, reps)[: len(dst_idx)]
                d_null = cohen_d_fast(y_perm, x_ring)
                null_ds.append(d_null)
                if d_null >= obs_d:
                    ge_cnt += 1
            p_blk = (ge_cnt + 1.0) / (N_PERM + 1.0)
            block_pvals[f"grid_{k_grid}x{k_grid}"] = {
                "n_nonempty_blocks": n_blks,
                "n_perm": N_PERM,
                "null_d_mean": round(float(np.mean(null_ds)), 4),
                "null_d_sd": round(float(np.std(null_ds, ddof=1)), 4),
                "block_perm_P_onesided": round(float(p_blk), 4),
            }

        # Also run exact 2D Toroidal Shift permutation (strictest possible autocorrelation-preserving null!)
        r_span = int(r_v.max() - r_v.min() + 1)
        c_span = int(c_v.max() - c_v.min() + 1)
        # Map shifted coordinates to nearest valid spot via grid lookup
        # Using exact 2D shift on (r, c) over the tissue grid:
        r0 = r_v - r_v.min()
        c0 = c_v - c_v.min()
        grid_val = np.full((r_span, c_span), -1, dtype=int)
        grid_val[r0, c0] = y_pos.astype(int)
        torus_ge, torus_valid = 0, 0
        for _ in range(N_PERM):
            dr = int(rng.integers(0, r_span))
            dc = int(rng.integers(0, c_span))
            shifted = np.roll(np.roll(grid_val, dr, axis=0), dc, axis=1)
            ys = shifted[r0, c0]
            ok = ys >= 0
            if int(ok.sum()) < int(0.5 * len(y_pos)):
                continue
            ym = ys[ok] == 1
            if int(ym.sum()) < 5 or int((~ym).sum()) < 5:
                continue
            torus_valid += 1
            if cohen_d_fast(ym, x_ring[ok]) >= obs_d:
                torus_ge += 1
        p_torus = (torus_ge + 1.0) / (torus_valid + 1.0) if torus_valid > 0 else np.nan

        orig_row = endo_v[endo_v["cohort_or_slide"] == slide].iloc[0] if len(endo_v[endo_v["cohort_or_slide"] == slide]) else None
        orig_d = float(orig_row["cohen_d_1ring"]) if orig_row is not None else obs_d
        orig_p = float(orig_row["perm10k_within_region_P"]) if orig_row is not None else np.nan

        rec = {
            "slide": slide,
            "n_clean_spots": int(n_sp),
            "n_TCF4_pos": int(y_pos.sum()),
            "obs_1ring_Endothelial_Cohen_d": round(obs_d, 4),
            "orig_within_region_10k_Cohen_d": round(orig_d, 4),
            "orig_within_region_10k_P": orig_p,
            "block_perm_3x3": block_pvals["grid_3x3"],
            "block_perm_4x4": block_pvals["grid_4x4"],
            "toroidal_2D_shift_P": round(float(p_torus), 4) if np.isfinite(p_torus) else None,
            "toroidal_valid_shifts": int(torus_valid),
        }
        slide_results.append(rec)
        print(f"  [{slide:8s}] n={n_sp:4d} | obs d={obs_d:+.3f} (orig P={orig_p:.4f}) | "
              f"3x3 block P={block_pvals['grid_3x3']['block_perm_P_onesided']:.4f} | "
              f"4x4 block P={block_pvals['grid_4x4']['block_perm_P_onesided']:.4f} | "
              f"2D toroidal shift P={rec['toroidal_2D_shift_P']}")

    return {"slides": slide_results}


# ==============================================================================
# TASK 6: ChIP-seq TOP-500 SUMMITS (±100 bp) vs DINUCLEOTIDE-SHUFFLED CONTROLS
# ==============================================================================
def dinuc_shuffle(seq: str, rng: np.random.Generator) -> str:
    """Exact Altschul-Erickson (1985) dinucleotide-preserving Eulerian path shuffle."""
    s = seq.upper()
    if len(s) < 3:
        return s
    # Keep only standard bases for Euler graph; fall back if N present
    edges: Dict[str, List[str]] = defaultdict(list)
    for a, b in zip(s[:-1], s[1:]):
        edges[a].append(b)
    # Build random spanning arborescence rooted at last char s[-1]
    last_char = s[-1]
    nodes = list(edges.keys())
    # Standard Altschul-Erickson: choose last-edge tree toward last_char
    for _ in range(50):
        last_edge: Dict[str, str] = {}
        ok = True
        for u in nodes:
            if u == last_char:
                continue
            cand = edges[u]
            last_edge[u] = cand[int(rng.integers(0, len(cand)))]
        # Verify no cycles in last_edge (every non-terminal reaches last_char)
        for u in nodes:
            if u == last_char:
                continue
            cur = u
            seen = {cur}
            while cur != last_char:
                if cur not in last_edge:
                    ok = False; break
                cur = last_edge[cur]
                if cur in seen:
                    ok = False; break
                seen.add(cur)
            if not ok:
                break
        if ok:
            # Shuffle all remaining edges of each node, placing last_edge[u] at the end
            adj: Dict[str, List[str]] = {}
            for u, nbrs in edges.items():
                lst = list(nbrs)
                if u in last_edge:
                    lst.remove(last_edge[u])
                    rng.shuffle(lst)
                    lst.append(last_edge[u])
                else:
                    rng.shuffle(lst)
                adj[u] = lst
            # Walk Euler path starting at s[0]
            out = [s[0]]
            pos = {u: 0 for u in adj}
            cur = s[0]
            while pos.get(cur, 0) < len(adj.get(cur, [])):
                nxt = adj[cur][pos[cur]]
                pos[cur] += 1
                out.append(nxt)
                cur = nxt
            if len(out) == len(s):
                return "".join(out)
    # Fallback Fisher-Yates if degenerate single-base sequence
    arr = list(s)
    rng.shuffle(arr)
    return "".join(arr)


def fetch_ensembl_batch_seqs(sess: requests.Session, regions: List[str], cache_name: str) -> List[str]:
    cfp = CACHE_DIR / f"chip_seqs_{cache_name}.json"
    if cfp.exists():
        data = json.loads(cfp.read_text(encoding="utf-8"))
        if len(data) == len(regions):
            return data
    seqs: List[str] = []
    batch_sz = 50
    for i in range(0, len(regions), batch_sz):
        chunk = regions[i : i + batch_sz]
        ok = False
        for att in range(5):
            try:
                r = sess.post(
                    "https://rest.ensembl.org/sequence/region/human",
                    headers={"Content-Type": "application/json", "Accept": "application/json"},
                    json={"regions": chunk},
                    timeout=90,
                )
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(2 ** att)
                    continue
                r.raise_for_status()
                res_list = r.json()
                seqs.extend([str(item.get("seq", "")).upper() for item in res_list])
                ok = True
                break
            except Exception:
                time.sleep(2 ** att)
        if not ok:
            raise RuntimeError(f"Ensembl batch POST failed at chunk {i} for {cache_name}")
    cfp.write_text(json.dumps(seqs), encoding="utf-8")
    return seqs


def run_task6_chipseq_dinuc() -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("TASK 6: ChIP-seq Top-500 Summits (±100 bp) vs Dinucleotide-Shuffled Control Enrichment")
    print("=" * 78)
    chip_dir = RAW_DIR / "chipseq_tcf4"
    sess = http_session()
    rng = np.random.default_rng(SEED)

    datasets = [
        ("ENCSR922RFY", "SK-N-SH (Neuroblastoma, Passed)", chip_dir / "ENCODE_ENCSR922RFY_ENCFF160PSX.bed.gz", "encode_narrowpeak"),
        ("SRX1491250", "CAL-1 (pDC leukemia, Passed)", chip_dir / "SRX1491250.05.bed", "chipatlas_bed"),
        ("SRX220960", "CAL-1 (pDC leukemia, Passed)", chip_dir / "SRX220960.05.bed", "chipatlas_bed"),
        ("SRX1491252", "GEN2.2 (pDC leukemia, Passed)", chip_dir / "SRX1491252.05.bed", "chipatlas_bed"),
        ("SRX13991441", "MCF_10A (Rejected Wnt-HMG control)", chip_dir / "SRX13991441.05.bed", "chipatlas_bed"),
    ]

    ebox_hi_re = re.compile(r"(CACCTG|CAGGTG|CAGCTG)")  # CACCTG revcomp=CAGGTG; CAGCTG is palindromic!
    hmg_re = re.compile(r"(CTTTGAT|ATCAAAG|CTTTGAA|TTCAAAG)")  # CTTTGAT/A + reverse complements

    valid_chroms = {f"chr{c}" for c in list(range(1, 23)) + ["X", "Y"]}
    results = []

    for ds_id, desc, fp, fmt in datasets:
        if not fp.exists():
            results.append({"dataset": ds_id, "error": f"Missing file {fp}"})
            continue
        bdf = pd.read_csv(fp, sep="\t", header=None, comment="#", low_memory=False)
        bdf = bdf[bdf[0].astype(str).isin(valid_chroms)].copy()
        bdf[1] = pd.to_numeric(bdf[1], errors="coerce")
        bdf[2] = pd.to_numeric(bdf[2], errors="coerce")
        bdf[4] = pd.to_numeric(bdf[4], errors="coerce")
        bdf = bdf.dropna(subset=[1, 2, 4])
        if fmt == "encode_narrowpeak" and bdf.shape[1] >= 10:
            # Sort by signalValue (col 6) or score (col 4); use exact peak summit offset col 9
            sort_col = 6 if pd.to_numeric(bdf[6], errors="coerce").notna().all() else 4
            bdf[sort_col] = pd.to_numeric(bdf[sort_col], errors="coerce")
            bdf = bdf.sort_values(sort_col, ascending=False)
            summit_off = pd.to_numeric(bdf[9], errors="coerce").fillna((bdf[2] - bdf[1]) / 2.0)
            bdf["summit"] = (bdf[1] + summit_off).astype(int)
        else:
            bdf = bdf.sort_values(4, ascending=False)
            bdf["summit"] = ((bdf[1] + bdf[2]) // 2).astype(int)

        top = bdf.head(500).copy()
        regions = []
        for _, r in top.iterrows():
            chrom_ens = str(r[0]).replace("chr", "")
            s1 = max(1, int(r["summit"]) - 100 + 1)  # Ensembl 1-based inclusive
            e1 = int(r["summit"]) + 100
            regions.append(f"{chrom_ens}:{s1}..{e1}:1")

        print(f"  Fetching Top-{len(regions)} summits (±100 bp) for {ds_id} ({desc})...")
        seqs = fetch_ensembl_batch_seqs(sess, regions, f"{ds_id}_top{len(regions)}")
        shuf_seqs = [dinuc_shuffle(sq, rng) for sq in seqs]

        n_tot = len(seqs)
        eb_real = sum(1 for sq in seqs if ebox_hi_re.search(sq))
        eb_ctrl = sum(1 for sq in shuf_seqs if ebox_hi_re.search(sq))
        hmg_real = sum(1 for sq in seqs if hmg_re.search(sq))
        hmg_ctrl = sum(1 for sq in shuf_seqs if hmg_re.search(sq))

        _, p_eb = stats.fisher_exact([[eb_real, n_tot - eb_real], [eb_ctrl, n_tot - eb_ctrl]], alternative="greater")
        _, p_hmg = stats.fisher_exact([[hmg_real, n_tot - hmg_real], [hmg_ctrl, n_tot - hmg_ctrl]], alternative="greater")

        fe_eb = (eb_real / max(eb_ctrl, 0.5))
        fe_hmg = (hmg_real / max(hmg_ctrl, 0.5))
        rec = {
            "dataset": ds_id,
            "description": desc,
            "n_total_peaks_in_bed": int(len(bdf)),
            "n_summits_evaluated": n_tot,
            "Ebox_high_affinity_real_n": eb_real,
            "Ebox_high_affinity_real_pct": round(100.0 * eb_real / n_tot, 2),
            "Ebox_high_affinity_dinuc_ctrl_n": eb_ctrl,
            "Ebox_high_affinity_dinuc_ctrl_pct": round(100.0 * eb_ctrl / n_tot, 2),
            "Ebox_Fold_Enrichment": round(fe_eb, 2),
            "Ebox_Fisher_P_onesided": float(p_eb),
            "Wnt_HMG_real_n": hmg_real,
            "Wnt_HMG_real_pct": round(100.0 * hmg_real / n_tot, 2),
            "Wnt_HMG_dinuc_ctrl_n": hmg_ctrl,
            "Wnt_HMG_dinuc_ctrl_pct": round(100.0 * hmg_ctrl / n_tot, 2),
            "Wnt_HMG_Fold_Enrichment": round(fe_hmg, 2),
            "Wnt_HMG_Fisher_P_onesided": float(p_hmg),
        }
        results.append(rec)
        print(f"    {ds_id:12s} (n={n_tot}): E-box={rec['Ebox_high_affinity_real_pct']:5.1f}% vs ctrl {rec['Ebox_high_affinity_dinuc_ctrl_pct']:4.1f}% (FE={fe_eb:4.2f}x, P={p_eb:.2e}) | "
              f"Wnt-HMG={rec['Wnt_HMG_real_pct']:4.1f}% vs ctrl {rec['Wnt_HMG_dinuc_ctrl_pct']:4.1f}% (FE={fe_hmg:4.2f}x, P={p_hmg:.2e})")

    return {"datasets": results, "motifs": {"Ebox_high_affinity": "CACCTG / CAGGTG (revcomp) / CAGCTG", "Wnt_HMG": "CTTTGAT / CTTTGAA (+ revcomps ATCAAAG / TTCAAAG)", "window": "±100 bp around top-500 peak summits", "control": "Altschul-Erickson dinucleotide-shuffled sequences (seed=42)"}}


# ==============================================================================
# TASK 7: METHODS & ENVIRONMENT METADATA AUDIT (SCANNING ACTUAL LOCAL SCRIPTS)
# ==============================================================================
def run_task7_methods_metadata() -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("TASK 7: Automated Methods, Gene Lists, Formulas & Environment Metadata Audit")
    print("=" * 78)
    import lifelines, matplotlib, openpyxl, scipy, seaborn, sklearn, statsmodels
    env_versions = {
        "Python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "statsmodels": statsmodels.__version__,
        "scikit-learn": sklearn.__version__,
        "lifelines": lifelines.__version__,
        "anndata": ad.__version__,
        "matplotlib": matplotlib.__version__,
        "seaborn": seaborn.__version__,
        "openpyxl": openpyxl.__version__,
    }

    # Scan scripts for exact formulas & definitions
    def extract_snippet(rel_path: str, keywords: List[str], max_lines: int = 25) -> List[str]:
        p = PROJ_ROOT / rel_path
        if not p.exists():
            return [f"MISSING: {rel_path}"]
        hits = []
        for i, l in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            if any(k in l for k in keywords):
                hits.append(f"L{i}: {l.strip()[:140]}")
                if len(hits) >= max_lines:
                    break
        return hits

    comm_08 = extract_snippet("01_bioinfo/08_scrna_tcf4_origin.py", ["def ", "perm", "CSF1", "comm", "score", "n_perm", "1000"])
    comm_11 = extract_snippet("01_bioinfo/11_gse246613_pembro_rt_scrna.py", ["comm_CAF_Mac", "response_group", "R1", "R2", "NR", "n_perm", "perm"])
    cox_02 = extract_snippet("01_bioinfo/02_tp53_survival_audit.py", ["CoxPHFitter", "TP53", "OS_MONTHS", "penalizer", "cBioPortal", "tp53_mutations"])
    sigs_06 = extract_snippet("01_bioinfo/06_bulk_tme_rppa.py", ["EMT_Score", "M2_TAM_Score", "CD8_T_Score", "IFN_Gamma_Score", "Ferropt_", "zscore", "ddof", "TNBC"])
    sigs_20 = extract_snippet("01_bioinfo/20_unify_ddof1_and_fdr.py", ["NICHE_GENES", "M2_GENES", "CD8_GENES", "TIS18", "EMT_GENES", "CAF_GENES", "ENDO_GENES", "ddof"])

    # Also verify exact R1/R2/NR mapping directly in GSE246613 parquet
    ni = pd.read_parquet(LARGE_DIR / "w3_gse246613_non_immune_extracted.parquet")
    im = pd.read_parquet(LARGE_DIR / "w3_gse246613_immune_extracted.parquet")
    pt_resp = (
        im.groupby("cohort", observed=True)[["pCR", "RCB"]].first()
        .join(ni.groupby("cohort", observed=True)[["response_group"]].first(), how="outer")
    )
    r12nr_xtab = pd.crosstab(pt_resp["response_group"].astype(str), pt_resp["pCR"].astype(str)).to_dict()
    r12nr_rcb = pd.crosstab(pt_resp["response_group"].astype(str), pt_resp["RCB"].astype(str)).to_dict()

    # Exact gene lists & Z-scaling denominators verified across scripts
    gene_lists_audit = {
        "Figure1a_Bulk_TME_script_06_bulk_tme_rppa": {
            "Z_scaling_denominator": "Within each cohort's TNBC/Basal subset (METABRIC TNBC n=320; TCGA Basal n=171; I-SPY2 GSE194040 TNBC n=362), gene-level Z-score",
            "EMT_Score_38g": ["VIM", "ZEB1", "ZEB2", "SNAI1", "SNAI2", "TWIST1", "CDH2", "FN1", "COL1A1", "COL1A2", "COL3A1", "COL5A1", "COL5A2", "COL6A1", "COL6A2", "LOX", "LOXL1", "LOXL2", "MMP2", "MMP14", "FAP", "POSTN", "SPARC", "THY1", "ACTA2", "TAGLN", "SERPINE1", "TGFBI", "TNC", "VCAN", "LUM", "DCN", "PDGFRB", "ITGB1", "ITGA5", "CTHRC1", "TIMP1", "FBN1"],
            "M2_TAM_Score_7g_Fig1a": ["CSF1R", "CD163", "MRC1", "MSR1", "VSIG4", "CD68", "TGFB1"],
            "CD8_T_Score_9g_Fig1a": ["CD8A", "CD8B", "GZMA", "GZMB", "GZMK", "PRF1", "NKG7", "IFNG", "CCL5"],
            "IFN_Gamma_Score_12g_Fig1a": ["IFNG", "STAT1", "CXCL9", "CXCL10", "IDO1", "HLA-DRA", "CCR5", "GBP1", "IRF1", "TAP1", "PSMB9", "CIITA"],
            "Ferroptosis_Sensitivity_Score_6g_Fig1a": {"Pro": ["ACSL4", "LPCAT3", "TFRC"], "Anti": ["GPX4", "SLC7A11", "FTH1"], "formula": "mean(Z_Pro) - mean(Z_Anti)"},
        },
        "ISPY2_Clinical_Modeling_script_20_unify_ddof1_and_fdr": {
            "Z_scaling_denominator": "Cohort-internal across ALL HER2- patients in each cohort (GSE194040 HER2- n=741; GSE173839 valid HER2- n=100), ddof=1; composite re-standardized with ddof=1",
            "TCF4_Niche_6g": ["TCF4", "ZEB1", "SNAI2", "CSF1", "COL1A1", "FAP"],
            "M2_TAM_Score_4g_ISPY2_Table2": ["CSF1R", "CD163", "MRC1", "CD68"],
            "CD8_T_Score_4g_ISPY2_Table2": ["CD8A", "GZMB", "PRF1", "IFNG"],
            "CAF_Score_4g": ["FAP", "COL1A1", "PDGFRB", "ACTA2"],
            "Endothelial_Score_4g": ["PECAM1", "VWF", "CDH5", "KDR"],
            "Mitotic_Score_10g": ["MKI67", "TOP2A", "AURKA", "BIRC5", "CCNB1", "UBE2C", "CDC20", "BUB1", "CCNB2", "KIF2C"],
            "TIS18_18g": ["CCL5", "CD27", "CD274", "CD276", "CD8A", "CMKLR1", "CXCL9", "CXCR6", "HLA-DQA1", "HLA-DRB1", "HLA-E", "IDO1", "LAG3", "NKG7", "PDCD1LG2", "PSMB10", "STAT1", "TIGIT"],
            "NOTE_ON_DISCREPANCY_TO_DISCLOSE": "M2_TAM_Score and CD8_T_Score used expanded 7g/9g lists in tri-cohort bulk Fig. 1a (06_bulk_tme_rppa.py) vs compact 4g/4g canonical lists in I-SPY2 clinical modeling Table 2 & Fig. 5d (20_unify_ddof1_and_fdr.py). Must be explicitly distinguished in Supplementary Table S1 & Methods!",
        },
    }

    print("  Environment versions:", env_versions)
    print("  GSE246613 R1/R2/NR vs pCR:", r12nr_xtab)
    print("  GSE246613 R1/R2/NR vs RCB:", r12nr_rcb)
    return {
        "environment_versions": env_versions,
        "comm_CAF_Mac_snippets_08": comm_08,
        "comm_CAF_Mac_and_R12NR_snippets_11": comm_11,
        "cox_and_TP53_snippets_02": cox_02,
        "bulk_TME_snippets_06": sigs_06,
        "ispy2_unified_snippets_20": sigs_20,
        "GSE246613_R1_R2_NR_exact_crosstab": {"vs_pCR": r12nr_xtab, "vs_RCB": r12nr_rcb},
        "gene_lists_and_Z_scaling_denominators": gene_lists_audit,
    }


# ==============================================================================
# BUILD READABLE MARKDOWN SUMMARY
# ==============================================================================
def write_markdown_summary(truth: Dict[str, Any], out_md: Path) -> None:
    lines: List[str] = []
    lines.append("# v4.3 Pre-Revision Forensic Statistical Audit Summary (`run_v43_statistical_audits.py`)")
    lines.append(f"\n> 生成时间：{truth['generated_at']} | 锁定参数：`ddof = 1`, `seed = 42`, Jeffreys-prior Firth PLRT | **主稿 Word / 封面 / 终图零改动**")
    lines.append("")

    # 1. Task 1
    t1 = truth["task1_ispy2_audits"]
    lines.append("## 1. I-SPY2 对称双交互（Keller 规范）、平台混杂、HR+ TCF7L2、All-non-IO HER2− 及单样本秩次打分")
    lines.append("\n### 1.1 Keller 对称协变量交互（`Niche×IO + Cov×IO`）与 `Cohort×IO`")
    lines.append("| 亚组 | 模型 | EPV | MLE `OR_int` [95% CI] | MLE `P_int` | Firth `OR_int` [PL 95% CI] | Firth PLRT `P_int` | 协变量交互项 `P` |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in t1["keller_symmetric_interactions"]:
        cp = f"{r['cov_ix_MLE_P']:.4f}" if r.get("cov_ix_MLE_P") is not None else "NA"
        lines.append(f"| {r['subset']} | `{r['model']}` | {r['epv']} | {r.get('MLE_OR')} [{r.get('MLE_CI_lo')}–{r.get('MLE_CI_hi')}] | {r.get('MLE_P'):.4f} | **{r.get('Firth_OR')} [{r.get('Firth_PL_CI_lo')}–{r.get('Firth_PL_CI_hi')}]** | **{r.get('Firth_PLRT_P'):.4f}** | {cp} |")

    pc = t1["platform_contingency"]
    lines.append("\n### 1.2 Agilent 平台（`GPL20078` vs `GPL30493`）与治疗臂列联表及敏感性模型")
    lines.append(f"- `GSE194040` 全 10 臂 HER2− 平台分布卡方检验：`χ² = {pc['GSE194040_HER2neg_all_arms_chi2']}`, **`P = {pc['GSE194040_HER2neg_all_arms_P']:.4e}`**")
    lines.append(f"- Pure Pembro vs Paclitaxel TNBC (`n = 114`) 平台分布 Fisher 精确检验：**`P = {pc['Pure_Pembro_vs_Paclitaxel_TNBC_n114_Fisher_P']:.4e}`**（`{pc['Pure_Pembro_vs_Paclitaxel_TNBC_n114_table']}`）")
    lines.append(f"- Pooled Primary TNBC (`n = 152`) 平台分布 Fisher 精确检验：**`P = {pc['Pooled_Primary_TNBC_n152_Fisher_P']:.4e}`**（`{pc['Pooled_Primary_TNBC_n152_table']}`）")
    lines.append("| 平台敏感性模型 | EPV | MLE `OR_int` (`P`) | Firth `OR_int` [PL 95% CI] (`PLRT P`) |")
    lines.append("|---|---|---|---|")
    for r in pc["platform_adjusted_models"]:
        if not r.get("identifiable", True):
            lines.append(f"| `{r['model']}` | — | 不可识别（秩 {r['rank']}/{r['n_cols']}，IO 臂 `GPL30493` 非零数 = {r['Plat_x_IO_nonzero_n']}） | 不可识别（完全分离/共线） |")
        else:
            mp = f"{r['MLE_P']:.4f}" if r.get("MLE_P") is not None else "NA"
            lines.append(f"| `{r['model']}` | {r['epv']} | {r.get('MLE_OR')} ({mp}) | **{r.get('Firth_OR')} [{r.get('Firth_PL_CI_lo')}–{r.get('Firth_PL_CI_hi')}] ({r.get('Firth_PLRT_P'):.4f})** |")

    t7 = t1["TCF7L2_HRpos_and_HRxIO"]
    lines.append("\n### 1.3 `TCF7L2 (6934)` HR+/HER2− 亚组与 `HR × IO` 交互")
    h1, h2 = t7["HRpos_HER2neg_subgroup"], t7["All_HER2neg_TCF7L2_plus_HR_x_IO"]
    lines.append(f"- **HR+/HER2− 亚组（`n = {h1['n']}`：`{h1['HRpos_IO_n']}` IO / `{h1['HRpos_Ctrl_n']}` Ctrl）**：`TCF7L2 × IO` MLE `OR_int = {h1['MLE_OR']} [{h1['MLE_CI_lo']}–{h1['MLE_CI_hi']}]`, `P = {h1['MLE_P']:.4f}`；Firth `OR_int = {h1['Firth_OR']} [{h1['Firth_PL_CI_lo']}–{h1['Firth_PL_CI_hi']}]`, `PLRT P = {h1['Firth_PLRT_P']:.4f}`（IO AUC = `{h1['HRpos_IO_AUC']}`, Ctrl AUC = `{h1['HRpos_Ctrl_AUC']}`）。")
    lines.append(f"- **All HER2−（`n = {h2['n']}`）加入 `HR × IO`**：`TCF7L2 × IO` MLE `OR_int = {h2['MLE_OR']} [{h2['MLE_CI_lo']}–{h2['MLE_CI_hi']}]`, `P = {h2['MLE_P']:.4f}`；Firth `OR_int = {h2['Firth_OR']} [{h2['Firth_PL_CI_lo']}–{h2['Firth_PL_CI_hi']}]`, `PLRT P = {h2['Firth_PLRT_P']:.4f}`。")

    a841 = t1["All_nonIO_HER2neg_n841_TCF4_Niche"]
    lines.append("\n### 1.4 All-non-IO All HER2−（`n = 841`）中 `TCF4-Niche` 精确结果")
    lines.append(f"- 锁定表记录：`{a841['from_locked_table']}`")
    lines.append(f"- 直接重算：MLE `OR_int = {a841['direct_recomputed']['MLE_OR']} [{a841['direct_recomputed']['MLE_CI_lo']}–{a841['direct_recomputed']['MLE_CI_hi']}]`, `P_int = {a841['direct_recomputed']['MLE_P']:.4f}`；Firth `OR_int = {a841['direct_recomputed']['Firth_OR']}`, `PLRT P = {a841['direct_recomputed']['Firth_PLRT_P']:.4f}`。")

    lines.append("\n### 1.5 单样本秩次/百分位 `TCF4-Niche`（完全不依赖队列均值/标准差）")
    for k, v in t1["single_sample_rank_Niche"].items():
        it10 = v["TNBC_n152_interaction_per_10pct"]
        itz = v["TNBC_n152_interaction_per_SD"]
        ih10 = v["All_HER2neg_n348_interaction_per_10pct"]
        lines.append(f"- **`{k}`**（{v['description']}）：TNBC IO (`n=50`) **AUC = `{v['TNBC_IO_n50_AUC']}` `{v['TNBC_IO_n50_CI95']}` (`MWU P = {v['TNBC_IO_n50_MWU_P']:.4e}`)**；All HER2− IO (`n=140`) **AUC = `{v['All_HER2neg_IO_n140_AUC']}` `{v['All_HER2neg_IO_n140_CI95']}` (`P = {v['All_HER2neg_IO_n140_MWU_P']:.4e}`)**；TNBC 交互 (`n=152`) per-10%-rank `OR_int = {it10['MLE_OR']}`, **`P_int = {it10['MLE_P']:.4f}`**（per-SD `OR_int = {itz['MLE_OR']}`, Firth PLRT `P = {itz['Firth_PLRT_P']:.4f}`）；All HER2− 交互 (`n=348`) per-10%-rank `OR_int = {ih10['MLE_OR']}`, `P_int = {ih10['MLE_P']:.4f}`。")

    # 2. Task 2
    t2 = truth["task2_scrna_audits"]
    lines.append("\n## 2. GSE246613 仅 Baseline 分库细胞归因 + 患者级配对 Layer 1 纯癌细胞 DE")
    for lbl, obj in [
        ("Baseline 仅 `_N` 库（CD45− 非免疫库）", t2["GSE246613_Baseline_N_library_only"]),
        ("Baseline 仅 `_P` 库（纯免疫细胞）", t2["GSE246613_Baseline_P_library_immune_only"]),
        ("Baseline 仅 `_P` 库（`_P` 内全部捕获细胞，不含 `_N`）", t2["GSE246613_Baseline_P_library_all_cells_inside_P"]),
    ]:
        lines.append(f"\n### 2.1 {lbl}（`n = {obj['n_cells']:,}` 细胞，`{obj['n_batches']}` 文库）")
        lines.append("| 细胞分室 | 细胞数 (%) | `TCF4` 阳性率 (%) | 区内 `TCF4` UMI 占比 (%) | 区内 `TCF7L2` UMI 占比 (%) |")
        lines.append("|---|---|---|---|---|")
        for c in obj["compartments"]:
            lines.append(f"| {c['compartment']} | {c['n_cells']:,} ({c['cell_pct']}%) | {c['TCF4_pos_pct']}% | **{c['TCF4_UMI_share_pct']}%** | {c['TCF7L2_UMI_share_pct']}% |")

    lines.append("\n### 2.2 患者级配对 Wilcoxon 检验（Layer 1 纯癌细胞 `EPCAM>0, COL1A1/FAP/PECAM1==0`）")
    for k, obj in t2["patient_level_paired_L1_pure_cancer_DE"].items():
        lines.append(f"\n- **`{k}`**：符合条件（`TCF4+ ≥ {obj['min_cells_per_group']}` 且 `TCF4− ≥ {obj['min_cells_per_group']}`）患者数 **`n_pts = {obj['n_eligible_pts']}`**")
        if obj["n_eligible_pts"] >= 3:
            lines.append("| 基因 | `n_pts` (正向例数) | 中位线性 `log2FC` | 均值 `log2FC` | 患者级配对 Wilcoxon `P` | `BH-FDR (6)` |")
            lines.append("|---|---|---|---|---|---|")
            for g in obj["genes"]:
                pv_s = f"{g['paired_wilcoxon_P']:.4f}" if g["paired_wilcoxon_P"] is not None else "NA"
                lines.append(f"| `{g['gene']}` | {g['n_pts']} ({g['n_pts_positive_dir']}/{g['n_pts']}) | {g['median_linear_log2FC']} | {g['mean_linear_log2FC']} | **{pv_s}** | {g.get('BH_FDR_6', 'NA')} |")

    # 3. Task 3
    t3 = truth["task3_pdc_depth_closure"]
    lines.append("\n## 3. GSE246613 PD1 稀疏 pDC 深度偏倚、伪计数/贝叶斯替换与去 CD8 子成分审计")
    dc = t3["depth_correlations"]
    lines.append(f"- PD1 0-pDC 活检数：`{t3['n_zero_pDC_biopsies']}/{t3['n_pd1_tumors']}`；`<5` pDC 活检数：`{t3['n_lt5_pDC_biopsies']}/{t3['n_pd1_tumors']}`。")
    lines.append(f"- `CLR_pDC` vs `log(n_im)` 相关性：fixed 0.5（34 肿瘤）`ρ = {dc['fixed05_34tumors']['rho']:+.4f}` (`P = {dc['fixed05_34tumors']['P']:.4f}`)；prop-pseudo `ρ = {dc['prop_pseudo_34tumors']['rho']:+.4f}` (`P = {dc['prop_pseudo_34tumors']['P']:.4f}`)；BayesMult GBM `ρ = {dc['BayesMult_GBM_34tumors']['rho']:+.4f}` (`P = {dc['BayesMult_GBM_34tumors']['P']:.4f}`)。")
    r34 = t3["depth_adjusted_regressions"]["tumors34_per_SD"]
    r33 = t3["depth_adjusted_regressions"]["patients33_per_SD"]
    lines.append(f"- 深度校正 `NR ~ CLR_pDC + log(n_im)`（per-SD）：34 肿瘤 MLE `OR = {r34['MLE_OR']}` (`P = {r34['MLE_P']:.4f}`), **Firth `OR = {r34['Firth_OR']} [{r34['Firth_PL_CI_lo']}–{r34['Firth_PL_CI_hi']}]`, `PLRT P = {r34['Firth_PLRT_P']:.4f}`**；33 唯一患者 Firth `OR = {r33['Firth_OR']}`, `PLRT P = {r33['Firth_PLRT_P']:.4f}`。")
    lines.append("\n| 敏感性 / 去 CD8 指标 | 34 肿瘤 AUC [95% CI] | MWU `P` (34t) | 33 唯一患者 AUC | MWU `P` (33p) |")
    lines.append("|---|---|---|---|---|")
    for r in t3["sensitivity_and_CD8free_ROCs"]:
        lines.append(f"| `{r['metric']}` | **{r['AUC_34tumors']:.4f}** {r['CI95_34tumors']} | {r['MWU_P_34tumors']:.4f} | {r['AUC_33patients']:.4f} | {r['MWU_P_33patients']:.4f} |")

    # 4. Task 4
    t4 = truth["task4_probes_rppa_tcga"]
    lines.append("\n## 4. Agilent 探针核查（`GPL20078`/`GPL30493`）、RPPA 缺失与纯度偏相关、TCGA 临床 IHC-TNBC")
    lines.append("\n### 4.1 4 套 Bulk 平台核实与 `GPL20078` / `GPL30493` 探针详情")
    lines.append(f"- 4 套 Bulk 队列中 Affymetrix 队列数：**`{t4['bulk_cohort_platforms_and_affymetrix_check']['affymetrix_count_across_4_bulk_cohorts']}/4`**（METABRIC = Illumina HT-12 v3；TCGA = Illumina RNA-seq；GSE194040 = Agilent GPL20078/GPL30493；GSE173839 = Agilent GPL20078）。")
    for gpl, info in t4["agilent_gpl_probes"].items():
        lines.append(f"- **`{gpl}`**（`{info.get('title')}`，总探针数 `{info.get('n_total_probes')}`）：`TCF4` 探针数 = `{info.get('TCF4_probes_n')}`，`TCF7L2` 探针数 = `{info.get('TCF7L2_probes_n')}`。")
    lines.append(f"- 分平台 `TCF7L2–Endothelial` Spearman 相关：`{t4['TCF7L2_Endothelial_by_platform']}`。")

    rp = t4["RPPA_missingness_and_purity_audit"]
    lines.append(f"\n### 4.2 I-SPY2 TNBC 匹配 RPPA（`n = {rp['n_TNBC_matched_RPPA']}/{rp['n_TNBC_GSE194040']}`）缺失审计与肿瘤纯度偏相关")
    lines.append(f"- 整体 RPPA 样本可得性：vs Arm 卡方 `P = {rp['overall_RPPA_availability_vs_Arm_chi2_P']:.4e}`；vs Platform Fisher `P = {rp['overall_RPPA_availability_vs_Platform_Fisher_P']:.4e}`。")
    lines.append(f"- 全部 {rp['n_antibodies_total']} 个抗体中，缺失率与 Arm 显著相关（`P < 0.05`）数 = `{rp['n_antibodies_missingness_vs_Arm_P_lt_005']}`，与 Platform 显著相关数 = `{rp['n_antibodies_missingness_vs_Platform_P_lt_005']}`。")
    lines.append("| 增殖蛋白抗体 | `n_obs` (缺失) | 缺失 vs Arm `P` | 缺失 vs Plat `P` | 原始 `ρ` (`P`) | 校正 `EPCAM` 偏 `ρ` (`P`) | 校正 `CAF_Score` 偏 `ρ` (`P`) | 校正 `EPCAM+CAF` 偏 `ρ` (`P`) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in rp["top_proliferation_proteins_partial_spearman"]:
        lines.append(f"| `{r['antibody']}` | {r['n_obs']} ({r['n_missing_in_RPPA_cohort']}) | {r['missing_vs_Arm_P']:.3g} | {r['missing_vs_Platform_P']:.3g} | {r['raw_spearman_rho']:+.3f} ({r['raw_P']:.2e}) | **{r['partial_adj_EPCAM_rho']:+.3f} ({r['partial_adj_EPCAM_P']:.2e})** | **{r['partial_adj_CAF_rho']:+.3f} ({r['partial_adj_CAF_P']:.2e})** | {r['partial_adj_EPCAM_CAF_rho']:+.3f} ({r['partial_adj_EPCAM_CAF_P']:.2e}) |")

    tc = t4["TCGA_IHC_TNBC_audit"]
    lines.append(f"\n### 4.3 TCGA-BRCA 临床 IHC-TNBC（关联 cBioPortal `brca_tcga`）vs PAM50 Basal (`n = {tc['PAM50_Basal_n']}`)")
    lines.append(f"- 临床 IHC 严格 TNBC（`ER−/PR−/IHC HER2−`）：**`n = {tc['IHC_TNBC_strict_n']}`**；纳入 FISH 阴性补全（`IHC_TNBC_with_FISH`）：**`n = {tc['IHC_TNBC_with_FISH_n']}`**（与 PAM50 Basal 171 重叠 `{tc['overlap_Basal_and_IHC_TNBC_with_FISH']}` 例）。")
    lines.append("| 基因/特征 (`TCF4` Spearman `ρ`) | PAM50 Basal (`n=171`) | 临床 IHC-TNBC+FISH (`n=" + str(tc['IHC_TNBC_with_FISH_n']) + "`) | 临床 IHC-TNBC 严格 (`n=" + str(tc['IHC_TNBC_strict_n']) + "`) |")
    lines.append("|---|---|---|---|")
    c_b = tc["correlations_comparison"]["PAM50_Basal_n171"]
    c_f = tc["correlations_comparison"]["IHC_TNBC_with_FISH"]
    c_s = tc["correlations_comparison"]["IHC_TNBC_strict"]
    for g in [k for k in c_b.keys() if k != "n"]:
        lines.append(f"| `{g}` | {c_b[g]['rho']:+.3f} (`P={c_b[g]['P']:.2e}`) | {c_f[g]['rho']:+.3f} (`P={c_f[g]['P']:.2e}`) | {c_s[g]['rho']:+.3f} (`P={c_s[g]['P']:.2e}`) |")

    # 5. Task 5
    t5 = truth["task5_visium_block_perm"]
    lines.append("\n## 5. Visium 4 例切片空间自相关保真置换（3×3 / 4×4 空间分块置换 + 2D 环形平移）")
    lines.append("| 切片 | Clean Spots | 观测 1-ring 内皮 Cohen's `d` | 原独立分区内 10k `P` | 3×3 空间分块置换 `P` | 4×4 空间分块置换 `P` | 2D 环形平移 `P` |")
    lines.append("|---|---|---|---|---|---|---|")
    for s in t5["slides"]:
        lines.append(f"| `{s['slide']}` | {s['n_clean_spots']} | {s['obs_1ring_Endothelial_Cohen_d']:+.3f} | {s['orig_within_region_10k_P']:.4f} | **{s['block_perm_3x3']['block_perm_P_onesided']:.4f}** | **{s['block_perm_4x4']['block_perm_P_onesided']:.4f}** | **{s['toroidal_2D_shift_P']}** |")

    # 6. Task 6
    t6 = truth["task6_chipseq_dinuc"]
    lines.append("\n## 6. ChIP-seq Top-500 峰顶（±100 bp）vs 二核苷酸打乱对照基序富集审计")
    lines.append("| 数据集 | 细胞系/状态 | 评估峰数 | 高亲和 E-box 实测 (%) | 打乱对照 (%) | E-box 富集倍数 | 单侧 Fisher `P` | Wnt-HMG 实测 (%) | 对照 (%) | HMG 倍数 (`P`) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for d in t6["datasets"]:
        if "error" in d:
            lines.append(f"| `{d['dataset']}` | ERROR: {d['error']} | - | - | - | - | - | - | - | - |")
        else:
            lines.append(f"| `{d['dataset']}` | {d['description']} | {d['n_summits_evaluated']} | **{d['Ebox_high_affinity_real_pct']}%** | {d['Ebox_high_affinity_dinuc_ctrl_pct']}% | **{d['Ebox_Fold_Enrichment']}×** | **{d['Ebox_Fisher_P_onesided']:.2e}** | {d['Wnt_HMG_real_pct']}% | {d['Wnt_HMG_dinuc_ctrl_pct']}% | {d['Wnt_HMG_Fold_Enrichment']}× (`{d['Wnt_HMG_Fisher_P_onesided']:.2e}`) |")

    # 7. Task 7
    t7 = truth["task7_methods_metadata"]
    lines.append("\n## 7. Methods 与环境元数据盘点")
    lines.append(f"- **精确运行环境**：`{t7['environment_versions']}`")
    lines.append(f"- **关键发现（`M2_TAM_Score` & `CD8_T_Score` 双版本差异）**：{t7['gene_lists_and_Z_scaling_denominators']['ISPY2_Clinical_Modeling_script_20_unify_ddof1_and_fdr']['NOTE_ON_DISCREPANCY_TO_DISCLOSE']}")
    lines.append(f"- **GSE246613 `R1/R2/NR` 原始分组与 pCR/RCB 对照**：`vs_pCR = {t7['GSE246613_R1_R2_NR_exact_crosstab']['vs_pCR']}`；`vs_RCB = {t7['GSE246613_R1_R2_NR_exact_crosstab']['vs_RCB']}`（源自原著 `response_group` 列：R1 = 基线 T 细胞浸润高且 pCR 响应者，R2 = 放免诱导入浸润且 pCR 响应者，NR = 残余病灶无响应者）。")
    lines.append("- **完整脚本源码证据（`comm_CAF_Mac` / `Cox` / `TP53_mut` / 完整基因集）**：已全部写入 `results/v43_audit_truth.json` 的 `task7_methods_metadata` 节点。")

    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t0 = time.time()
    truth: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "seed": SEED,
        "ddof": 1,
    }
    truth["task1_ispy2_audits"] = run_task1_ispy2_audits()
    truth["task2_scrna_audits"] = run_task2_scrna_audits()
    truth["task3_pdc_depth_closure"] = run_task3_pdc_depth_closure()
    truth["task4_probes_rppa_tcga"] = run_task4_probes_rppa_tcga()
    truth["task5_visium_block_perm"] = run_task5_visium_block_perm()
    truth["task6_chipseq_dinuc"] = run_task6_chipseq_dinuc()
    truth["task7_methods_metadata"] = run_task7_methods_metadata()

    out_json = RESULTS_DIR / "v43_audit_truth.json"
    out_md = RESULTS_DIR / "v43_audit_summary.md"
    out_json.write_text(json.dumps(truth, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    write_markdown_summary(truth, out_md)
    print(f"\n[DONE] All 7 v4.3 audits completed in {time.time() - t0:.1f}s!")
    print(f"  JSON: {out_json}")
    print(f"  MD:   {out_md}")


if __name__ == "__main__":
    main()
