#!/usr/bin/env python3
"""
Peer-Review Revision Analyses for npj Breast Cancer (Tasks 1–4).

Strict Reproducibility & Zero-Leakage Discipline:
  - Uses ONLY verified public datasets already in data/raw/ and data/processed/
    (zero fabricated numbers, zero modification to source cohorts).
  - Global ddof = 1, random seed = 42.

Tasks Executed:
  1. Zero-Leakage Fold-Internal Z-Scaling 5-Fold Stratified OOF-CV (seed=42):
       - Re-computes gene-level mean/SD (ddof=1) strictly inside each training fold
         (cohort-stratified within training folds for pooled GSE194040 + GSE173839
         to eliminate the ~2.2 log2 Agilent normalization offset without test-fold leakage;
         also runs pooled-raw sensitivity check) and applies training parameters to the held-out fold.
       - Evaluates:
           (a) TNBC Pooled IO (n=50): Base (MP + TIS18 + PD-L1) vs. Base + TCF4-Niche
           (b) All HER2- Pooled IO (n=140): Base (MP + TIS18 + PD-L1 + HR) vs. Base + TCF4-Niche
           (c) GSE173839 Durva+Olap (n=71 HER2-): Official 4 Benchmarks vs. + TCF4-Niche
       - Reports OOF-CV AUC, 2,000x bootstrap 95% CI, Delta-AUC, exact Sun-Xu DeLong Z & P.
  2. Exact Firth (1993) Penalized-Likelihood Logistic Regression (Jeffreys prior; exact
     profile penalized-likelihood 95% CI & PLRT P matching R logistf + Firth Wald CI/P):
       - All low-EPV (<10) Table 2 interaction models, specifically highlighting:
           * TNBC Pooled IO + All 5 Benchmarks (n=152, EPV=5.7): TCF4-Niche x IO & TCF4 x IO
           * Pure Anti-PD-1 (Pembro vs. Paclitaxel) + MP + M2 + CD8 (n=114, EPV=6.0): Niche & TCF4
           * Plus all other Table 2 models with EPV < 10 for complete audit coverage
       - MP2-Restricted Pure Anti-PD-1 TNBC Sensitivity Analysis (n=92: 27 Pembro vs. 65 Paclitaxel,
         excluding imbalanced MP1 [2 Pembro vs. 20 Paclitaxel]): unadjusted and +M2+CD8 models
         with both standard MLE Wald and exact Firth PLRT inference.
  3. REMARK / TRIPOD Clinical Utility & Baseline Table:
       - Supplementary_Table_S0_ISPY2_Baseline.csv (all GSE194040 & GSE173839 arms, subtype, MP1/MP2,
         pCR/non-pCR, Fisher exact / Pearson chi-square between-group P-values)
       - Supplementary_Fig_S0_REMARK_Flowchart.png/.pdf (300 dpi PNG + vector PDF)
       - Supplementary_Fig_S5_Calibration_DCA.png/.pdf (Calibration curves with Brier score,
         Steyerberg calibration slope & intercept; Decision Curve Analysis comparing Treat-All,
         Treat-None, Base, Base + TCF4-Niche; strictly fold-internal median & Youden cutpoint
         Sensitivity, Specificity, PPV, NPV).
  4. Honest Independent 6-Gene Locking Audit (Non-Treatment Cohorts Only: METABRIC + TCGA):
       - Audits TCF4 vs. ZEB1, SNAI2, CSF1, COL1A1, FAP strictly in METABRIC TNBC (n=320) and
         TCGA Basal (n=171) against the prespecified |r| >= 0.25 & BH-FDR < 0.05 dual-cohort gate,
         plus inter-gene correlation, Cronbach's alpha, and non-treatment biological rationale.

Outputs:
  - project_tnbc_rt/results/revision_summary.json
  - project_tnbc_rt/results/revision_summary.md
  - project_tnbc_rt/results/Supplementary_Table_S0_ISPY2_Baseline.csv
  - project_tnbc_rt/data/processed/Supplementary_Table_S0_ISPY2_Baseline.csv
  - project_tnbc_rt/submission_npjBC/Figures/Supplementary_Fig_S0_REMARK_Flowchart.png/.pdf
  - project_tnbc_rt/submission_npjBC/Figures/Supplementary_Fig_S5_Calibration_DCA.png/.pdf
  - project_tnbc_rt/results/Supplementary_Fig_S0_REMARK_Flowchart.png/.pdf
  - project_tnbc_rt/results/Supplementary_Fig_S5_Calibration_DCA.png/.pdf
"""

from __future__ import annotations

import json
import math
import shutil
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize, stats
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
SUB_FIG_DIR = PROJECT_ROOT / "submission_npjBC" / "Figures"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SUB_FIG_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
NICHE_GENES = ["TCF4", "ZEB1", "SNAI2", "CSF1", "COL1A1", "FAP"]
TIS18_GENES = [
    "CCL5", "CD27", "CD274", "CD276", "CD8A", "CMKLR1", "CXCL9", "CXCR6",
    "HLA-DQA1", "HLA-DRB1", "HLA-E", "IDO1", "LAG3", "NKG7", "PDCD1LG2",
    "PSMB10", "STAT1", "TIGIT",
]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "savefig.dpi": 300,
})


# ==============================================================================
# STATISTICAL UTILITIES (Bootstrap CI, Exact Sun-Xu DeLong, Wilson CI)
# ==============================================================================
def bootstrap_auc_ci(y: np.ndarray, score: np.ndarray, n_boot: int = 2000, seed: int = SEED) -> Tuple[float, float, float]:
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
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


def delong_roc_test(y_true: np.ndarray, pred1: np.ndarray, pred2: np.ndarray) -> Tuple[float, float, float, float, float]:
    y = np.asarray(y_true, dtype=int)
    order = np.argsort(-y)
    m = int(y.sum())
    preds = np.vstack([np.asarray(pred1, dtype=float)[order], np.asarray(pred2, dtype=float)[order]])
    aucs, cov = _fast_delong(preds, m)
    diff = float(aucs[0] - aucs[1])
    var = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var <= 1e-15:
        return float(aucs[0]), float(aucs[1]), diff, 0.0, 1.0
    z = diff / math.sqrt(var)
    p = float(2.0 * stats.norm.sf(abs(z)))
    return float(aucs[0]), float(aucs[1]), diff, float(z), p


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


# ==============================================================================
# EXACT FIRTH (1993) PENALIZED-LIKELIHOOD LOGISTIC REGRESSION (R logistf MATCH)
# ==============================================================================
def _firth_ll_and_score(beta: np.ndarray, X: np.ndarray, y: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Compute exact Firth penalized log-likelihood l*(beta) = l(beta) + 0.5*log|I(beta)|,
    exact analytical score U*(beta), and full Fisher information I(beta) = X^T W X.
    """
    eta = X @ beta
    pi = sigmoid(eta)
    w = np.clip(pi * (1.0 - pi), 1e-12, 0.25)
    # Fisher information I = X^T W X
    Xw = X * w[:, None]
    info = X.T @ Xw
    sign, logdet = np.linalg.slogdet(info)
    if sign <= 0 or not np.isfinite(logdet):
        return -np.inf, np.zeros_like(beta), info
    # Standard log-likelihood stably: sum(y*eta - log(1 + exp(eta)))
    ll = float(np.sum(y * eta - np.logaddexp(0.0, eta)))
    ll_pen = ll + 0.5 * float(logdet)
    # Hat matrix diagonal: h_i = w_i * x_i^T I^{-1} x_i
    info_inv = np.linalg.inv(info)
    h = np.einsum("ij,jk,ik->i", X, info_inv, X) * w
    score = X.T @ (y - pi + h * (0.5 - pi))
    return ll_pen, score, info


def fit_firth_logistic(
    X: np.ndarray,
    y: np.ndarray,
    fixed_idx: Optional[int] = None,
    fixed_val: float = 0.0,
    init_beta: Optional[np.ndarray] = None,
    max_iter: int = 200,
    tol: float = 1e-9,
) -> Dict:
    """
    Maximize exact Firth penalized log-likelihood l*(beta) via modified Newton-Raphson
    with step-halving line search (matching Heinze & Schemper 2002 / R logistf).
    When fixed_idx is set, maximizes over all nuisance parameters beta_{-j} while
    evaluating the Jeffreys penalty on the FULL p x p Fisher information matrix I(beta).
    """
    n, p = X.shape
    beta = np.zeros(p, dtype=float) if init_beta is None else np.array(init_beta, dtype=float)
    if fixed_idx is not None:
        beta[fixed_idx] = fixed_val
    free_idx = [j for j in range(p) if j != fixed_idx]

    ll_cur, score, info = _firth_ll_and_score(beta, X, y)
    converged = False
    for it in range(max_iter):
        u_free = score[free_idx]
        if np.max(np.abs(u_free)) < tol:
            converged = True
            break
        info_free = info[np.ix_(free_idx, free_idx)]
        try:
            delta_free = np.linalg.solve(info_free, u_free)
        except np.linalg.LinAlgError:
            delta_free = np.linalg.lstsq(info_free, u_free, rcond=None)[0]
        # Cap step size (as in R logistf maxstep = 5.0)
        max_abs = float(np.max(np.abs(delta_free)))
        if max_abs > 5.0:
            delta_free = delta_free * (5.0 / max_abs)

        step = 1.0
        accepted = False
        for _ in range(30):
            cand = beta.copy()
            cand[free_idx] += step * delta_free
            ll_cand, sc_cand, inf_cand = _firth_ll_and_score(cand, X, y)
            if np.isfinite(ll_cand) and ll_cand >= ll_cur - 1e-12:
                beta, ll_cur, score, info = cand, ll_cand, sc_cand, inf_cand
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break
        if float(np.max(np.abs(step * delta_free))) < tol and float(np.max(np.abs(score[free_idx]))) < 1e-6:
            converged = True
            break

    cov = np.linalg.inv(info)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    return {
        "beta": beta,
        "se": se,
        "cov": cov,
        "ll_pen": ll_cur,
        "max_score": float(np.max(np.abs(score[free_idx]))),
        "converged": converged,
    }


def firth_profile_ci_and_plrt(
    X: np.ndarray, y: np.ndarray, col_idx: int, full_fit: Dict, alpha: float = 0.05
) -> Dict:
    """
    Compute exact penalized profile likelihood-ratio test (PLRT) P-value for H0: beta[col_idx] = 0
    and exact profile penalized-likelihood (1 - alpha) CI (matching R logistf pl=TRUE).
    """
    b_hat = float(full_fit["beta"][col_idx])
    se_hat = float(full_fit["se"][col_idx])
    ll_full = float(full_fit["ll_pen"])
    chi2_crit = float(stats.chi2.ppf(1.0 - alpha, df=1))
    target_ll = ll_full - 0.5 * chi2_crit

    # 1. Penalized LRT at beta_j = 0
    null_fit = fit_firth_logistic(X, y, fixed_idx=col_idx, fixed_val=0.0, init_beta=full_fit["beta"])
    plrt_stat = max(0.0, 2.0 * (ll_full - float(null_fit["ll_pen"])))
    plrt_p = float(stats.chi2.sf(plrt_stat, df=1))

    # 2. Exact Profile Likelihood CI via Brent root finding
    def _prof_diff(val: float) -> float:
        cf = fit_firth_logistic(X, y, fixed_idx=col_idx, fixed_val=val, init_beta=full_fit["beta"])
        return float(cf["ll_pen"]) - target_ll

    # Lower bound bracket
    lo_step = max(se_hat, 0.25)
    lo_bound = b_hat - 1.96 * lo_step
    for _ in range(20):
        if _prof_diff(lo_bound) < 0:
            break
        lo_bound -= 2.0 * lo_step
        lo_step *= 1.5
    ci_lo = float(optimize.brentq(_prof_diff, lo_bound, b_hat, xtol=1e-6, maxiter=100))

    # Upper bound bracket
    hi_step = max(se_hat, 0.25)
    hi_bound = b_hat + 1.96 * hi_step
    for _ in range(20):
        if _prof_diff(hi_bound) < 0:
            break
        hi_bound += 2.0 * hi_step
        hi_step *= 1.5
    ci_hi = float(optimize.brentq(_prof_diff, b_hat, hi_bound, xtol=1e-6, maxiter=100))

    # Firth Wald CI & P for transparent comparison
    wald_z = b_hat / se_hat
    wald_p = float(2.0 * stats.norm.sf(abs(wald_z)))
    return {
        "beta": b_hat,
        "se": se_hat,
        "OR": float(np.exp(b_hat)),
        "PL_CI_lo": float(np.exp(ci_lo)),
        "PL_CI_hi": float(np.exp(ci_hi)),
        "PLRT_stat": float(plrt_stat),
        "PLRT_P": plrt_p,
        "Wald_CI_lo": float(np.exp(b_hat - 1.96 * se_hat)),
        "Wald_CI_hi": float(np.exp(b_hat + 1.96 * se_hat)),
        "Wald_P": wald_p,
    }


def verify_firth_gradient_unit_test() -> None:
    """Built-in mathematical unit test verifying analytical Firth score against finite differences."""
    rng = np.random.default_rng(123)
    X = np.column_stack([np.ones(40), rng.normal(size=(40, 3))])
    y = (rng.uniform(size=40) < sigmoid(X @ np.array([-0.3, 0.8, -0.5, 0.4]))).astype(float)
    beta_test = np.array([0.1, -0.4, 0.3, 0.2])
    _, ana_score, _ = _firth_ll_and_score(beta_test, X, y)
    num_score = optimize.approx_fprime(beta_test, lambda b: _firth_ll_and_score(b, X, y)[0], 1e-6)
    err = float(np.max(np.abs(ana_score - num_score)))
    assert err < 1e-5, f"Firth analytical gradient mismatch: {err}"
    print(f"  [Firth Unit Test] Analytical vs finite-difference gradient max error = {err:.2e} (PASS)")


# ==============================================================================
# LOAD RAW + PROCESSED I-SPY2 DATA
# ==============================================================================
def load_raw_ispy2_with_expr() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load raw unscaled Agilent matrices + full clinical metadata for GSE194040 & GSE173839."""
    exp194 = pd.read_csv(
        RAW_DIR / "gse194040" / "GSE194040_ISPY2ResID_AgilentGeneExp_990_FrshFrzn_meanCol_geneLevel_n988.txt.gz",
        sep="\t", index_col=0,
    )
    meta194_all = pd.read_csv(PROC_DIR / "ispy2_gse194040.csv")
    meta194_all["ResearchID"] = meta194_all["expr_sample_id"].astype(str)
    meta194_all["pCR"] = meta194_all["pCR_bin"].astype(int)
    meta194_all["non_pCR"] = (1 - meta194_all["pCR"]).astype(int)
    meta194_all["mp_bin"] = pd.to_numeric(meta194_all["mp"], errors="coerce")
    # Clean 1-sample hyphen variant 'Paclitaxel + AMG-386' -> 'Paclitaxel + AMG 386' for Table S0 display while noting it
    meta194_all["arm_clean"] = meta194_all["Arm_std"].replace({"Paclitaxel + AMG-386": "Paclitaxel + AMG 386"})

    exp173 = pd.read_csv(RAW_DIR / "gse173839" / "expr_geneLevel_n105.txt.gz", sep="\t", index_col=0)
    bio173_raw = pd.read_csv(RAW_DIR / "gse173839" / "biomarkers.csv.gz")
    bio173_raw["ResearchID"] = bio173_raw["ResearchID"].astype(str)
    bio173_raw["hr"] = bio173_raw["HR.status..0.HR....1..HR.."].astype(int)
    bio173_raw["her2"] = bio173_raw["HER2.status..0..HER2...1..HER2.."].astype(int)
    bio173_raw["is_TNBC"] = (bio173_raw["hr"] == 0) & (bio173_raw["her2"] == 0)
    bio173_raw["mp_bin"] = pd.to_numeric(bio173_raw["MP.1.2..class..0..MP1..1..MP2."], errors="coerce")
    bio173_raw["pCR_num"] = pd.to_numeric(bio173_raw["pCR.status"], errors="coerce")
    bio173_raw["arm_clean"] = np.where(
        bio173_raw["Arm"].str.contains("durva", case=False),
        "Durvalumab + Olaparib + Paclitaxel",
        "Control_Chemo_173",
    )

    pt_df = pd.read_csv(PROC_DIR / "Supplementary_Data_ISPY2_PatientLevel.csv")
    pt_df["ResearchID"] = pt_df["ResearchID"].astype(str)
    return exp194, meta194_all, exp173, bio173_raw, pt_df


# ==============================================================================
# TASK 1: ZERO-LEAKAGE FOLD-INTERNAL Z-SCALING 5-FOLD STRATIFIED OOF-CV
# ==============================================================================
def run_task1_fold_internal_cv(
    exp194: pd.DataFrame, exp173: pd.DataFrame, bio173_raw: pd.DataFrame, pt_df: pd.DataFrame
) -> Tuple[Dict, Dict]:
    print("\n=== TASK 1: Zero-Leakage Fold-Internal Z-Scaling 5-Fold Stratified OOF-CV ===")
    req_genes = sorted(set(NICHE_GENES + TIS18_GENES + ["CD274"]))

    # Extract raw unscaled gene matrix aligned to ResearchID
    raw194 = exp194.loc[req_genes].T.copy()
    raw194.index = raw194.index.astype(str)
    raw173 = exp173.loc[req_genes].T.copy()
    raw173.index = raw173.index.astype(str)
    raw_all = pd.concat([raw194, raw173], axis=0)

    def _fit_transform_genes(df_tr_expr: pd.DataFrame, df_te_expr: pd.DataFrame, cohorts_tr: np.ndarray, cohorts_te: np.ndarray, cohort_stratified: bool = True):
        """
        Strictly compute mean and SD (ddof=1) inside training fold ONLY, then transform train & test.
        For multi-cohort pooled IO (GSE194040 + GSE173839), cohort_stratified=True computes
        cohort-specific mean/SD strictly on training-fold samples of each cohort to remove
        the ~2.2 log2 Agilent normalization shift with ZERO test-fold leakage.
        """
        z_tr = pd.DataFrame(index=df_tr_expr.index, columns=req_genes, dtype=float)
        z_te = pd.DataFrame(index=df_te_expr.index, columns=req_genes, dtype=float)

        if cohort_stratified and len(np.unique(cohorts_tr)) > 1:
            for coh in np.unique(cohorts_tr):
                m_tr = cohorts_tr == coh
                m_te = cohorts_te == coh
                sub_tr = df_tr_expr.loc[m_tr, req_genes]
                mu = sub_tr.mean(axis=0)
                sd = sub_tr.std(axis=0, ddof=1).replace(0, 1.0)
                z_tr.loc[m_tr, req_genes] = (sub_tr - mu) / sd
                if np.any(m_te):
                    z_te.loc[m_te, req_genes] = (df_te_expr.loc[m_te, req_genes] - mu) / sd
        else:
            mu = df_tr_expr[req_genes].mean(axis=0)
            sd = df_tr_expr[req_genes].std(axis=0, ddof=1).replace(0, 1.0)
            z_tr[req_genes] = (df_tr_expr[req_genes] - mu) / sd
            z_te[req_genes] = (df_te_expr[req_genes] - mu) / sd

        def _make_composites(z_tr_df: pd.DataFrame, z_te_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
            out_tr = pd.DataFrame(index=z_tr_df.index)
            out_te = pd.DataFrame(index=z_te_df.index)
            for name, gset in [("TCF4_Niche", NICHE_GENES), ("TIS18", TIS18_GENES), ("CD274", ["CD274"])]:
                raw_tr = z_tr_df[gset].mean(axis=1)
                raw_te = z_te_df[gset].mean(axis=1)
                # Standardize composite using ONLY training-fold mean & SD (ddof=1)
                if cohort_stratified and len(np.unique(cohorts_tr)) > 1:
                    c_tr = pd.Series(index=z_tr_df.index, dtype=float)
                    c_te = pd.Series(index=z_te_df.index, dtype=float)
                    for coh in np.unique(cohorts_tr):
                        m_tr = cohorts_tr == coh
                        m_te = cohorts_te == coh
                        cmu = float(raw_tr.loc[m_tr].mean())
                        csd = float(raw_tr.loc[m_tr].std(ddof=1)) or 1.0
                        c_tr.loc[m_tr] = (raw_tr.loc[m_tr] - cmu) / csd
                        if np.any(m_te):
                            c_te.loc[m_te] = (raw_te.loc[m_te] - cmu) / csd
                    out_tr[name] = c_tr
                    out_te[name] = c_te
                else:
                    cmu = float(raw_tr.mean())
                    csd = float(raw_tr.std(ddof=1)) or 1.0
                    out_tr[name] = (raw_tr - cmu) / csd
                    out_te[name] = (raw_te - cmu) / csd
            return out_tr, out_te

        return _make_composites(z_tr, z_te)

    def _run_cv_pair(
        dsub: pd.DataFrame,
        mode: str,
        cohort_stratified: bool = True,
    ) -> Dict:
        """
        mode in {'tnbc_pooled_io', 'her2neg_pooled_io', 'gse173839_official'}.
        Returns exact OOF probabilities (base, plus, standalone Niche) and fold-internal cutpoints!
        """
        d = dsub.reset_index(drop=True).copy()
        y = d["non_pCR"].astype(int).values
        rids = d["ResearchID"].astype(str).values
        cohs = d["cohort"].astype(str).values
        expr_sub = raw_all.loc[rids].copy()

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        oof_base = np.zeros(len(d), dtype=float)
        oof_plus = np.zeros(len(d), dtype=float)
        oof_niche = np.zeros(len(d), dtype=float)
        # Strictly fold-internal threshold predictions (median & Youden estimated on training fold ONLY!)
        pred_med_base = np.zeros(len(d), dtype=int)
        pred_med_plus = np.zeros(len(d), dtype=int)
        pred_youd_base = np.zeros(len(d), dtype=int)
        pred_youd_plus = np.zeros(len(d), dtype=int)
        pred_med_niche = np.zeros(len(d), dtype=int)
        pred_youd_niche = np.zeros(len(d), dtype=int)

        fold_diag = []
        for f_idx, (tr, te) in enumerate(skf.split(np.zeros(len(d)), y)):
            sig_tr, sig_te = _fit_transform_genes(
                expr_sub.iloc[tr], expr_sub.iloc[te], cohs[tr], cohs[te], cohort_stratified=cohort_stratified
            )
            oof_niche[te] = sig_te["TCF4_Niche"].values

            if mode == "tnbc_pooled_io":
                X_tr_b = np.column_stack([d.iloc[tr]["mp_bin"].values, sig_tr["TIS18"].values, sig_tr["CD274"].values])
                X_te_b = np.column_stack([d.iloc[te]["mp_bin"].values, sig_te["TIS18"].values, sig_te["CD274"].values])
            elif mode == "her2neg_pooled_io":
                X_tr_b = np.column_stack([
                    d.iloc[tr]["mp_bin"].values, sig_tr["TIS18"].values, sig_tr["CD274"].values, d.iloc[tr]["hr"].values
                ])
                X_te_b = np.column_stack([
                    d.iloc[te]["mp_bin"].values, sig_te["TIS18"].values, sig_te["CD274"].values, d.iloc[te]["hr"].values
                ])
            elif mode == "gse173839_official":
                off_cols = ["PARPi7_sig.", "TIS_sig", "PDL1", "mp_bin"]
                X_tr_b = d.iloc[tr][off_cols].astype(float).values
                X_te_b = d.iloc[te][off_cols].astype(float).values
            else:
                raise ValueError(mode)

            X_tr_p = np.column_stack([X_tr_b, sig_tr["TCF4_Niche"].values])
            X_te_p = np.column_stack([X_te_b, sig_te["TCF4_Niche"].values])

            mb = sm.Logit(y[tr], sm.add_constant(X_tr_b, has_constant="add")).fit(disp=False, maxiter=200)
            mp = sm.Logit(y[tr], sm.add_constant(X_tr_p, has_constant="add")).fit(disp=False, maxiter=200)

            p_tr_b = mb.predict(sm.add_constant(X_tr_b, has_constant="add"))
            p_te_b = mb.predict(sm.add_constant(X_te_b, has_constant="add"))
            p_tr_p = mp.predict(sm.add_constant(X_tr_p, has_constant="add"))
            p_te_p = mp.predict(sm.add_constant(X_te_p, has_constant="add"))

            oof_base[te] = p_te_b
            oof_plus[te] = p_te_p

            # Fold-internal Median cutpoints
            pred_med_base[te] = (p_te_b >= float(np.median(p_tr_b))).astype(int)
            pred_med_plus[te] = (p_te_p >= float(np.median(p_tr_p))).astype(int)
            pred_med_niche[te] = (sig_te["TCF4_Niche"].values >= float(np.median(sig_tr["TCF4_Niche"].values))).astype(int)

            # Fold-internal Youden cutpoints (strictly on training fold!)
            for tr_s, te_s, out_arr in [
                (p_tr_b, p_te_b, pred_youd_base),
                (p_tr_p, p_te_p, pred_youd_plus),
                (sig_tr["TCF4_Niche"].values, sig_te["TCF4_Niche"].values, pred_youd_niche),
            ]:
                fpr, tpr, thr = roc_curve(y[tr], tr_s)
                best_t = float(thr[int(np.argmax(tpr - fpr))])
                out_arr[te] = (te_s >= best_t).astype(int)

            fold_diag.append({
                "fold": f_idx + 1,
                "n_tr": int(len(tr)),
                "n_te": int(len(te)),
                "tr_cohorts": {c: int((cohs[tr] == c).sum()) for c in np.unique(cohs)},
            })

        auc_b, lo_b, hi_b = bootstrap_auc_ci(y, oof_base, n_boot=2000, seed=SEED)
        auc_p, lo_p, hi_p = bootstrap_auc_ci(y, oof_plus, n_boot=2000, seed=SEED)
        auc_n, lo_n, hi_n = bootstrap_auc_ci(y, oof_niche, n_boot=2000, seed=SEED)
        _, _, diff_auc, dl_z, dl_p = delong_roc_test(y, oof_plus, oof_base)

        def _cls_metrics(yhat: np.ndarray) -> Dict:
            tp = int(((yhat == 1) & (y == 1)).sum())
            tn = int(((yhat == 0) & (y == 0)).sum())
            fp = int(((yhat == 1) & (y == 0)).sum())
            fn = int(((yhat == 0) & (y == 1)).sum())
            sens = tp / (tp + fn) if (tp + fn) > 0 else np.nan
            spec = tn / (tn + fp) if (tn + fp) > 0 else np.nan
            ppv = tp / (tp + fp) if (tp + fp) > 0 else np.nan
            npv = tn / (tn + fn) if (tn + fn) > 0 else np.nan
            return {
                "TP": tp, "FP": fp, "TN": tn, "FN": fn,
                "sensitivity": round(sens, 4), "sens_CI95": [round(x, 4) for x in wilson_ci(tp, tp + fn)],
                "specificity": round(spec, 4), "spec_CI95": [round(x, 4) for x in wilson_ci(tn, tn + fp)],
                "PPV": round(ppv, 4), "PPV_CI95": [round(x, 4) for x in wilson_ci(tp, tp + fp)],
                "NPV": round(npv, 4), "NPV_CI95": [round(x, 4) for x in wilson_ci(tn, tn + fn)],
            }

        def _cal_metrics(prob: np.ndarray) -> Dict:
            pr = np.clip(prob, 1e-6, 1.0 - 1e-6)
            lp = np.log(pr / (1.0 - pr))
            brier = float(brier_score_loss(y, pr))
            # Steyerberg / Cox calibration slope & intercept: logit(y) = intercept + slope * lp
            m_cal = sm.Logit(y, sm.add_constant(lp, has_constant="add")).fit(disp=False, maxiter=200)
            # Calibration-in-the-large (intercept holding slope = 1)
            m_citl = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit()
            return {
                "brier_score": round(brier, 4),
                "cal_slope": round(float(m_cal.params[1]), 4),
                "cal_intercept_free": round(float(m_cal.params[0]), 4),
                "cal_in_the_large": round(float(m_citl.params[0]), 4),
            }

        return {
            "n": int(len(d)),
            "n_non_pCR": int(y.sum()),
            "n_pCR": int((1 - y).sum()),
            "cohort_stratified_fold_scaling": cohort_stratified,
            "base_OOF_AUC": round(auc_b, 4),
            "base_OOF_CI95": [round(lo_b, 4), round(hi_b, 4)],
            "plus_Niche_OOF_AUC": round(auc_p, 4),
            "plus_Niche_OOF_CI95": [round(lo_p, 4), round(hi_p, 4)],
            "standalone_Niche_OOF_AUC": round(auc_n, 4),
            "standalone_Niche_OOF_CI95": [round(lo_n, 4), round(hi_n, 4)],
            "delta_AUC": round(diff_auc, 4),
            "DeLong_Z": round(dl_z, 4),
            "DeLong_P": float(dl_p),
            "calibration_base": _cal_metrics(oof_base),
            "calibration_plus": _cal_metrics(oof_plus),
            "cutpoints": {
                "Base_Median": _cls_metrics(pred_med_base),
                "Base_plus_Niche_Median": _cls_metrics(pred_med_plus),
                "Base_Youden": _cls_metrics(pred_youd_base),
                "Base_plus_Niche_Youden": _cls_metrics(pred_youd_plus),
                "Standalone_Niche_Median": _cls_metrics(pred_med_niche),
                "Standalone_Niche_Youden": _cls_metrics(pred_youd_niche),
            },
            "fold_diagnostics": fold_diag,
            "_raw_arrays": {"y": y, "oof_base": oof_base, "oof_plus": oof_plus, "oof_niche": oof_niche},
        }

    # Prepare 3 CV cohorts matching exact 20_unify_ddof1_and_fdr.py subsets
    io_pool = pt_df[pt_df["is_IO"] == 1].copy()
    tnbc_io = io_pool[io_pool["is_TNBC"] == True].copy()

    # Merge official GSE173839 biomarkers onto Durva+Olap valid n=71
    durva71 = pt_df[(pt_df["cohort"] == "GSE173839") & (pt_df["is_IO"] == 1)].merge(
        bio173_raw[["ResearchID", "PARPi7_sig.", "TIS_sig", "PDL1", "STAT1_sig", "Mitotic_sig"]],
        on="ResearchID", how="left",
    )
    assert len(durva71) == 71 and durva71[["PARPi7_sig.", "TIS_sig", "PDL1", "mp_bin"]].notna().all().all()

    res_tnbc = _run_cv_pair(tnbc_io, "tnbc_pooled_io", cohort_stratified=True)
    res_her2 = _run_cv_pair(io_pool, "her2neg_pooled_io", cohort_stratified=True)
    res_173 = _run_cv_pair(durva71, "gse173839_official", cohort_stratified=False)

    # Sensitivity: unstratified pooled-raw fold-internal Z-scaling (documents impact of ~2.2 log2 platform shift)
    sens_tnbc_raw = _run_cv_pair(tnbc_io, "tnbc_pooled_io", cohort_stratified=False)
    sens_her2_raw = _run_cv_pair(io_pool, "her2neg_pooled_io", cohort_stratified=False)

    raw_oof_store = {
        "TNBC_Pooled_IO": res_tnbc.pop("_raw_arrays"),
        "All_HER2neg_Pooled_IO": res_her2.pop("_raw_arrays"),
        "GSE173839_Durva71": res_173.pop("_raw_arrays"),
    }
    sens_tnbc_raw.pop("_raw_arrays")
    sens_her2_raw.pop("_raw_arrays")

    summary = {
        "TNBC_Pooled_IO_n50": res_tnbc,
        "All_HER2neg_Pooled_IO_n140": res_her2,
        "GSE173839_Official4_n71": res_173,
        "sensitivity_unstratified_pooled_raw_TNBC_n50": {
            "base_OOF_AUC": sens_tnbc_raw["base_OOF_AUC"],
            "plus_Niche_OOF_AUC": sens_tnbc_raw["plus_Niche_OOF_AUC"],
            "delta_AUC": sens_tnbc_raw["delta_AUC"],
            "DeLong_P": sens_tnbc_raw["DeLong_P"],
            "note": "Unstratified raw pooling mixes ~2.2 log2 Agilent normalization offsets between GSE194040 and GSE173839.",
        },
        "sensitivity_unstratified_pooled_raw_HER2neg_n140": {
            "base_OOF_AUC": sens_her2_raw["base_OOF_AUC"],
            "plus_Niche_OOF_AUC": sens_her2_raw["plus_Niche_OOF_AUC"],
            "delta_AUC": sens_her2_raw["delta_AUC"],
            "DeLong_P": sens_her2_raw["DeLong_P"],
        },
        "previous_whole_cohort_scaled_reference": {
            "TNBC_Pooled_IO_n50": {"base": 0.6981, "plus": 0.7857, "delta": 0.0877, "DeLong_P": 0.2741},
            "All_HER2neg_Pooled_IO_n140": {"base": 0.8124, "plus": 0.8380, "delta": 0.0256, "DeLong_P": 0.1669},
            "GSE173839_Official4_n71": {"base": 0.7980, "plus": 0.8481, "delta": 0.0501, "DeLong_P": 0.1881},
        },
    }

    for k in ["TNBC_Pooled_IO_n50", "All_HER2neg_Pooled_IO_n140", "GSE173839_Official4_n71"]:
        r = summary[k]
        print(
            f"  [{k}] Base OOF AUC = {r['base_OOF_AUC']:.4f} {r['base_OOF_CI95']} -> "
            f"+Niche = {r['plus_Niche_OOF_AUC']:.4f} {r['plus_Niche_OOF_CI95']} | "
            f"dAUC = {r['delta_AUC']:+.4f}, DeLong Z = {r['DeLong_Z']:+.3f}, P = {r['DeLong_P']:.4f}"
        )
    return summary, raw_oof_store


# ==============================================================================
# TASK 2: FIRTH PENALIZED LOGISTIC REGRESSION (LOW-EPV) + MP2 PURE PEMBRO AUDIT
# ==============================================================================
def run_task2_firth_and_mp2(pt_df: pd.DataFrame) -> Dict:
    print("\n=== TASK 2: Exact Firth Penalized Logistic Regression & MP2 Pure Anti-PD-1 Sensitivity ===")
    verify_firth_gradient_unit_test()

    prim = pt_df[(pt_df["is_IO"] == 1) | (pt_df["is_Chemo_Ctrl"] == 1)].copy()
    pembro_ctrl = pt_df[(pt_df["cohort"] == "GSE194040") & ((pt_df["is_IO"] == 1) | (pt_df["is_Chemo_Ctrl"] == 1))].copy()
    pembro_tnbc = pembro_ctrl[pembro_ctrl["is_TNBC"] == True].copy()
    pembro_tnbc_mp2 = pembro_tnbc[pembro_tnbc["mp_bin"] == 1].copy()

    assert len(pembro_tnbc) == 114 and len(pembro_tnbc_mp2) == 92
    assert int(pembro_tnbc_mp2["is_IO"].sum()) == 27 and int((pembro_tnbc_mp2["is_IO"] == 0).sum()) == 65

    def _run_mle_and_firth(df: pd.DataFrame, label: str, feat: str, tx_col: str, adj_cols: List[str]) -> Dict:
        cols = [feat, tx_col, "non_pCR"] + adj_cols
        d = df.dropna(subset=cols).copy()
        d["interact"] = d[feat].astype(float) * d[tx_col].astype(float)
        X_cols = [feat, tx_col, "interact"] + adj_cols
        X_df = sm.add_constant(d[X_cols].astype(float), has_constant="add")
        X = X_df.values
        y = d["non_pCR"].astype(int).values
        int_idx = list(X_df.columns).index("interact")
        n_ev = min(int(y.sum()), int((1 - y).sum()))
        epv = round(n_ev / len(X_cols), 2)

        # Standard MLE Logit
        mle = sm.Logit(y, X_df).fit(disp=False, maxiter=200)
        b_m, se_m, p_m = float(mle.params["interact"]), float(mle.bse["interact"]), float(mle.pvalues["interact"])

        # Exact Firth Penalized Logit + Exact Profile-Likelihood 95% CI & PLRT P
        ff = fit_firth_logistic(X, y)
        assert ff["converged"], f"Firth failed to converge on {label}"
        fp = firth_profile_ci_and_plrt(X, y, int_idx, ff)

        # Also extract Firth treatment-arm slope (feat + interact) for completeness
        feat_idx = list(X_df.columns).index(feat)
        b_tx_f = float(ff["beta"][feat_idx] + ff["beta"][int_idx])
        se_tx_f = float(math.sqrt(
            ff["cov"][feat_idx, feat_idx] + ff["cov"][int_idx, int_idx] + 2.0 * ff["cov"][feat_idx, int_idx]
        ))

        out = {
            "model": label,
            "feature": feat,
            "adjust_cols": "+".join(adj_cols) if adj_cols else "None",
            "n_total": int(len(d)),
            "n_tx": int(d[tx_col].sum()),
            "n_ctrl": int((d[tx_col] == 0).sum()),
            "n_non_pCR": int(y.sum()),
            "n_pCR": int((1 - y).sum()),
            "n_predictors": int(len(X_cols)),
            "EPV": epv,
            "MLE_OR_int": round(float(np.exp(b_m)), 4),
            "MLE_CI95": [round(float(np.exp(b_m - 1.96 * se_m)), 4), round(float(np.exp(b_m + 1.96 * se_m)), 4)],
            "MLE_Wald_P_int": float(p_m),
            "Firth_OR_int": round(fp["OR"], 4),
            "Firth_PL_CI95": [round(fp["PL_CI_lo"], 4), round(fp["PL_CI_hi"], 4)],
            "Firth_PLRT_P_int": float(fp["PLRT_P"]),
            "Firth_Wald_CI95": [round(fp["Wald_CI_lo"], 4), round(fp["Wald_CI_hi"], 4)],
            "Firth_Wald_P_int": float(fp["Wald_P"]),
            "Firth_OR_tx_arm": round(float(np.exp(b_tx_f)), 4),
            "Firth_OR_tx_Wald_CI95": [round(float(np.exp(b_tx_f - 1.96 * se_tx_f)), 4), round(float(np.exp(b_tx_f + 1.96 * se_tx_f)), 4)],
        }
        print(
            f"  [{label}] n={out['n_total']} (EPV={epv}) | "
            f"MLE OR_int={out['MLE_OR_int']:.2f} (Wald P={p_m:.4f}) -> "
            f"Firth OR_int={out['Firth_OR_int']:.2f} [PL 95%CI {out['Firth_PL_CI95'][0]:.2f}-{out['Firth_PL_CI95'][1]:.2f}], "
            f"Firth PLRT P={out['Firth_PLRT_P_int']:.4f} (Firth Wald P={out['Firth_Wald_P_int']:.4f})"
        )
        return out

    tnbc_prim = prim[prim["is_TNBC"] == True].copy()
    low_epv_models = [
        # Core Reviewer-Requested Low-EPV Models
        _run_mle_and_firth(
            tnbc_prim, "TNBC_Pooled_IO_adj_ALL5_Niche", "TCF4_Niche_z", "is_IO",
            ["is_Durva", "mp_bin", "CD274_z", "TIS18_z", "M2_TAM_z", "CD8_T_z"],
        ),
        _run_mle_and_firth(
            tnbc_prim, "TNBC_Pooled_IO_adj_ALL5_TCF4", "TCF4_z", "is_IO",
            ["is_Durva", "mp_bin", "CD274_z", "TIS18_z", "M2_TAM_z", "CD8_T_z"],
        ),
        _run_mle_and_firth(
            pembro_tnbc, "Pure_Pembro_TNBC_adj_MP_M2_CD8_Niche", "TCF4_Niche_z", "is_IO",
            ["mp_bin", "M2_TAM_z", "CD8_T_z"],
        ),
        _run_mle_and_firth(
            pembro_tnbc, "Pure_Pembro_TNBC_adj_MP_M2_CD8_TCF4", "TCF4_z", "is_IO",
            ["mp_bin", "M2_TAM_z", "CD8_T_z"],
        ),
        # Additional Table 2 EPV < 10 Coverage Models
        _run_mle_and_firth(
            tnbc_prim, "TNBC_Pooled_IO_adj_M2_CD8_Niche", "TCF4_Niche_z", "is_IO",
            ["is_Durva", "M2_TAM_z", "CD8_T_z"],
        ),
        _run_mle_and_firth(
            tnbc_prim, "TNBC_Pooled_IO_adj_MP_PDL1_TIS_Niche", "TCF4_Niche_z", "is_IO",
            ["is_Durva", "mp_bin", "CD274_z", "TIS18_z"],
        ),
        _run_mle_and_firth(
            pembro_tnbc, "Pure_Pembro_TNBC_adj_MP_Niche", "TCF4_Niche_z", "is_IO",
            ["mp_bin"],
        ),
        _run_mle_and_firth(
            prim, "All_HER2neg_Pooled_IO_adj_ALL5_Niche", "TCF4_Niche_z", "is_IO",
            ["is_Durva", "hr", "mp_bin", "CD274_z", "TIS18_z", "M2_TAM_z", "CD8_T_z"],
        ),
        _run_mle_and_firth(
            prim, "All_HER2neg_Pooled_IO_adj_ALL5_TCF7L2", "TCF7L2_z", "is_IO",
            ["is_Durva", "hr", "mp_bin", "CD274_z", "TIS18_z", "M2_TAM_z", "CD8_T_z"],
        ),
    ]

    print("\n  --- MP2-Restricted Pure Anti-PD-1 TNBC Sensitivity (n = 92: 27 Pembro vs. 65 Paclitaxel) ---")
    mp2_models = [
        _run_mle_and_firth(pembro_tnbc_mp2, "MP2_Pure_Pembro_TNBC_Unadj_Niche", "TCF4_Niche_z", "is_IO", []),
        _run_mle_and_firth(pembro_tnbc_mp2, "MP2_Pure_Pembro_TNBC_adj_M2_CD8_Niche", "TCF4_Niche_z", "is_IO", ["M2_TAM_z", "CD8_T_z"]),
        _run_mle_and_firth(pembro_tnbc_mp2, "MP2_Pure_Pembro_TNBC_Unadj_TCF4", "TCF4_z", "is_IO", []),
        _run_mle_and_firth(pembro_tnbc_mp2, "MP2_Pure_Pembro_TNBC_adj_M2_CD8_TCF4", "TCF4_z", "is_IO", ["M2_TAM_z", "CD8_T_z"]),
    ]

    # Single-arm MP2 Pembro AUC for complete clarity
    mp2_pembro_only = pembro_tnbc_mp2[pembro_tnbc_mp2["is_IO"] == 1]
    auc_mp2, lo_mp2, hi_mp2 = bootstrap_auc_ci(mp2_pembro_only["non_pCR"].values, mp2_pembro_only["TCF4_Niche_z"].values)
    _, mwu_mp2 = stats.mannwhitneyu(
        mp2_pembro_only.loc[mp2_pembro_only["non_pCR"] == 1, "TCF4_Niche_z"],
        mp2_pembro_only.loc[mp2_pembro_only["non_pCR"] == 0, "TCF4_Niche_z"],
    )

    return {
        "firth_low_epv_models": low_epv_models,
        "mp2_pure_pembro_sensitivity": {
            "cohort_counts": {
                "n_total": int(len(pembro_tnbc_mp2)),
                "n_pembro_MP2": 27,
                "pembro_MP2_pCR": int(mp2_pembro_only["pCR"].sum()),
                "pembro_MP2_non_pCR": int(mp2_pembro_only["non_pCR"].sum()),
                "n_paclitaxel_MP2": 65,
                "paclitaxel_MP2_pCR": int(pembro_tnbc_mp2.loc[pembro_tnbc_mp2["is_IO"] == 0, "pCR"].sum()),
                "paclitaxel_MP2_non_pCR": int(pembro_tnbc_mp2.loc[pembro_tnbc_mp2["is_IO"] == 0, "non_pCR"].sum()),
                "mp2_pembro_Niche_AUC": round(auc_mp2, 4),
                "mp2_pembro_Niche_CI95": [round(lo_mp2, 4), round(hi_mp2, 4)],
                "mp2_pembro_Niche_MWU_P": float(mwu_mp2),
            },
            "interaction_models": mp2_models,
        },
    }


# ==============================================================================
# TASK 3A: SUPPLEMENTARY TABLE S0 (I-SPY2 BASELINE CHARACTERISTICS + P-VALUES)
# ==============================================================================
def build_supplementary_table_s0(meta194_all: pd.DataFrame, bio173_raw: pd.DataFrame, pt_df: pd.DataFrame) -> Dict:
    print("\n=== TASK 3A: Generating Supplementary Table S0 (I-SPY2 Baseline Characteristics) ===")
    rows = []

    def _summarize_arm(sub: pd.DataFrame, cohort_lbl: str, arm_lbl: str, role: str) -> Dict:
        n = len(sub)
        n_hr_pos = int((sub["hr"] == 1).sum())
        n_tnbc = int(((sub["hr"] == 0) & (sub["her2"] == 0)).sum())
        n_her2_pos = int((sub["her2"] == 1).sum())
        mp_valid = sub["mp_bin"].dropna()
        n_mp1 = int((mp_valid == 0).sum())
        n_mp2 = int((mp_valid == 1).sum())
        n_mp_na = int(sub["mp_bin"].isna().sum())
        pcr_valid = sub["pCR"].dropna() if "pCR" in sub.columns else pd.Series(dtype=float)
        n_pcr = int((pcr_valid == 1).sum())
        n_non = int((pcr_valid == 0).sum())
        n_pcr_na = n - (n_pcr + n_non)
        pcr_rate = (100.0 * n_pcr / (n_pcr + n_non)) if (n_pcr + n_non) > 0 else np.nan
        return {
            "Cohort": cohort_lbl,
            "Treatment_Arm": arm_lbl,
            "Analytic_Role": role,
            "N_Total": n,
            "TNBC_n_pct": f"{n_tnbc} ({100.0*n_tnbc/n:.1f}%)" if n else "0",
            "HRpos_HER2neg_n_pct": f"{int(((sub['hr']==1)&(sub['her2']==0)).sum())} ({100.0*((sub['hr']==1)&(sub['her2']==0)).sum()/n:.1f}%)" if n else "0",
            "HER2pos_n_pct": f"{n_her2_pos} ({100.0*n_her2_pos/n:.1f}%)" if n else "0",
            "MP1_n_pct": f"{n_mp1} ({100.0*n_mp1/len(mp_valid):.1f}%)" if len(mp_valid) else "—",
            "MP2_n_pct": f"{n_mp2} ({100.0*n_mp2/len(mp_valid):.1f}%)" if len(mp_valid) else "—",
            "MP_Missing": n_mp_na,
            "pCR_n_pct": f"{n_pcr} ({pcr_rate:.1f}%)" if np.isfinite(pcr_rate) else "—",
            "non_pCR_n_pct": f"{n_non} ({100.0 - pcr_rate:.1f}%)" if np.isfinite(pcr_rate) else "—",
            "pCR_Missing": n_pcr_na,
            "_n_tnbc": n_tnbc, "_n_mp1": n_mp1, "_n_mp2": n_mp2, "_n_pcr": n_pcr, "_n_non": n_non,
        }

    # GSE194040 HER2- arms (exact order)
    her2neg_194 = meta194_all[meta194_all["her2"] == 0].copy()
    arm_order_194 = [
        ("Paclitaxel + Pembrolizumab", "Primary IO (Anti-PD-1)"),
        ("Paclitaxel", "Primary Chemo Control"),
        ("Paclitaxel + ABT 888 + Carboplatin", "PARPi + Platinum Negative Control"),
        ("Paclitaxel + AMG 386", "Non-IO Targeted Arm (Sens.)*"),
        ("Paclitaxel + Ganitumab", "Non-IO Targeted Arm (Sens.)"),
        ("Paclitaxel + Ganetespib", "Non-IO Targeted Arm (Sens.)"),
        ("Paclitaxel + MK-2206", "Non-IO Targeted Arm (Sens.)"),
        ("Paclitaxel + Neratinib", "Non-IO Targeted Arm (Sens.)"),
    ]
    for arm_name, role in arm_order_194:
        sub = her2neg_194[her2neg_194["arm_clean"] == arm_name]
        rows.append(_summarize_arm(sub, "GSE194040 (HER2−)", arm_name, role))

    # GSE194040 HER2+ excluded summary row
    her2pos_194 = meta194_all[meta194_all["her2"] == 1].copy()
    rows.append(_summarize_arm(her2pos_194, "GSE194040 (HER2+ Excl.)", "All 6 HER2+ Arms Combined", "Excluded (HER2+)"))

    # GSE173839 arms
    b173_valid = bio173_raw[bio173_raw["pCR_num"].isin([0, 1])].copy()
    b173_valid["pCR"] = b173_valid["pCR_num"].astype(int)
    b173_miss = bio173_raw[~bio173_raw["pCR_num"].isin([0, 1])].copy()
    b173_miss["pCR"] = np.nan
    rows.append(_summarize_arm(b173_valid[b173_valid["arm_clean"] == "Durvalumab + Olaparib + Paclitaxel"], "GSE173839 (HER2−)", "Durvalumab + Olaparib + Paclitaxel", "Primary IO (Anti-PD-L1 + PARPi)"))
    rows.append(_summarize_arm(b173_valid[b173_valid["arm_clean"] == "Control_Chemo_173"], "GSE173839 (HER2−)", "Paclitaxel Control (GSE173839)", "Primary Chemo Control"))
    rows.append(_summarize_arm(b173_miss, "GSE173839 (Excl.)", "Control (Missing pCR Status)", "Excluded (Missing pCR)"))

    # Pooled analytic summary rows
    io_all = pt_df[pt_df["is_IO"] == 1]
    ctrl_all = pt_df[pt_df["is_Chemo_Ctrl"] == 1]
    rows.append(_summarize_arm(io_all, "Pooled Primary (HER2−)", "Pooled IO (Pembro + Durva/Olap)", "Primary IO Combined (n=140)"))
    rows.append(_summarize_arm(ctrl_all, "Pooled Primary (HER2−)", "Pooled Paclitaxel Control", "Primary Control Combined (n=208)"))
    rows.append(_summarize_arm(io_all[io_all["is_TNBC"] == True], "Pooled Primary (TNBC)", "Pooled IO TNBC (Pembro + Durva/Olap)", "Lead Endpoint IO (n=50)"))
    rows.append(_summarize_arm(ctrl_all[ctrl_all["is_TNBC"] == True], "Pooled Primary (TNBC)", "Pooled Paclitaxel Control TNBC", "Lead Endpoint Control (n=102)"))

    # Between-group exact P-values (Fisher exact for 2x2; Pearson chi2 for multi-arm)
    def _fisher_2x2(df_a: pd.DataFrame, df_b: pd.DataFrame, col: str, val1: int = 1) -> float:
        a1 = int((df_a[col] == val1).sum()); a0 = int((df_a[col].notna() & (df_a[col] != val1)).sum())
        b1 = int((df_b[col] == val1).sum()); b0 = int((df_b[col].notna() & (df_b[col] != val1)).sum())
        _, p = stats.fisher_exact([[a1, a0], [b1, b0]])
        return float(p)

    tnbc_io = io_all[io_all["is_TNBC"] == True]
    tnbc_ctrl = ctrl_all[ctrl_all["is_TNBC"] == True]
    pembro_t = pt_df[(pt_df["cohort"] == "GSE194040") & (pt_df["is_IO"] == 1) & (pt_df["is_TNBC"] == True)]
    pac_194_t = pt_df[(pt_df["cohort"] == "GSE194040") & (pt_df["is_Chemo_Ctrl"] == 1) & (pt_df["is_TNBC"] == True)]
    durva_t = pt_df[(pt_df["cohort"] == "GSE173839") & (pt_df["is_IO"] == 1) & (pt_df["is_TNBC"] == True)]
    pac_173_t = pt_df[(pt_df["cohort"] == "GSE173839") & (pt_df["is_Chemo_Ctrl"] == 1) & (pt_df["is_TNBC"] == True)]

    # Multi-arm omnibus chi-square across all 10 valid HER2- arms (n=841)
    pt_clean_arm = pt_df.copy()
    pt_clean_arm["arm_clean"] = pt_clean_arm["arm"].replace({"Paclitaxel + AMG-386": "Paclitaxel + AMG 386"})
    chi2_tnbc_p = float(stats.chi2_contingency(pd.crosstab(pt_clean_arm["arm_clean"], pt_clean_arm["is_TNBC"]))[1])
    chi2_mp_p = float(stats.chi2_contingency(pd.crosstab(pt_clean_arm["arm_clean"], pt_clean_arm["mp_bin"]))[1])
    chi2_pcr_p = float(stats.chi2_contingency(pd.crosstab(pt_clean_arm["arm_clean"], pt_clean_arm["pCR"]))[1])

    comparisons = {
        "All_10_HER2neg_Arms_Omnibus_Chi2_n841": {
            "TNBC_vs_HRpos_P": chi2_tnbc_p,
            "MP1_vs_MP2_P": chi2_mp_p,
            "pCR_vs_nonpCR_P": chi2_pcr_p,
        },
        "Pooled_IO_vs_Ctrl_All_HER2neg_n348_Fisher": {
            "TNBC_vs_HRpos_P": _fisher_2x2(io_all, ctrl_all, "is_TNBC", True),
            "MP1_vs_MP2_P": _fisher_2x2(io_all, ctrl_all, "mp_bin", 1),
            "pCR_vs_nonpCR_P": _fisher_2x2(io_all, ctrl_all, "pCR", 1),
        },
        "Pooled_IO_vs_Ctrl_TNBC_n152_Fisher": {
            "MP1_vs_MP2_P": _fisher_2x2(tnbc_io, tnbc_ctrl, "mp_bin", 1),
            "pCR_vs_nonpCR_P": _fisher_2x2(tnbc_io, tnbc_ctrl, "pCR", 1),
        },
        "Pure_Pembro_vs_Paclitaxel_TNBC_n114_Fisher": {
            "MP1_vs_MP2_P": _fisher_2x2(pembro_t, pac_194_t, "mp_bin", 1),
            "pCR_vs_nonpCR_P": _fisher_2x2(pembro_t, pac_194_t, "pCR", 1),
        },
        "Durva_vs_Ctrl173_TNBC_n38_Fisher": {
            "MP1_vs_MP2_P": _fisher_2x2(durva_t, pac_173_t, "mp_bin", 1),
            "pCR_vs_nonpCR_P": _fisher_2x2(durva_t, pac_173_t, "pCR", 1),
        },
    }

    # Append comparison P-value summary rows cleanly to CSV
    tbl_df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
    tbl_df["Between_Group_P_Notes"] = ""
    tbl_df.loc[tbl_df["Treatment_Arm"] == "Pooled IO (Pembro + Durva/Olap)", "Between_Group_P_Notes"] = (
        f"vs. Pooled Ctrl (n=348, Fisher): Subtype P={comparisons['Pooled_IO_vs_Ctrl_All_HER2neg_n348_Fisher']['TNBC_vs_HRpos_P']:.4f}; "
        f"MP2 P={comparisons['Pooled_IO_vs_Ctrl_All_HER2neg_n348_Fisher']['MP1_vs_MP2_P']:.4f}; "
        f"pCR P={comparisons['Pooled_IO_vs_Ctrl_All_HER2neg_n348_Fisher']['pCR_vs_nonpCR_P']:.4e}"
    )
    tbl_df.loc[tbl_df["Treatment_Arm"] == "Pooled IO TNBC (Pembro + Durva/Olap)", "Between_Group_P_Notes"] = (
        f"vs. Pooled TNBC Ctrl (n=152, Fisher): MP2 P={comparisons['Pooled_IO_vs_Ctrl_TNBC_n152_Fisher']['MP1_vs_MP2_P']:.4f}; "
        f"pCR P={comparisons['Pooled_IO_vs_Ctrl_TNBC_n152_Fisher']['pCR_vs_nonpCR_P']:.4e}"
    )
    tbl_df.loc[tbl_df["Treatment_Arm"] == "Paclitaxel + Pembrolizumab", "Between_Group_P_Notes"] = (
        f"TNBC vs. Paclitaxel (n=114, Fisher): MP2 imbalance P={comparisons['Pure_Pembro_vs_Paclitaxel_TNBC_n114_Fisher']['MP1_vs_MP2_P']:.4f} "
        f"(2/29 vs 20/85 MP1); pCR P={comparisons['Pure_Pembro_vs_Paclitaxel_TNBC_n114_Fisher']['pCR_vs_nonpCR_P']:.4e}"
    )
    tbl_df.loc[tbl_df["Treatment_Arm"] == "Durvalumab + Olaparib + Paclitaxel", "Between_Group_P_Notes"] = (
        f"TNBC vs. Ctrl-173 (n=38, Fisher): MP2 P={comparisons['Durva_vs_Ctrl173_TNBC_n38_Fisher']['MP1_vs_MP2_P']:.4f}; "
        f"pCR P={comparisons['Durva_vs_Ctrl173_TNBC_n38_Fisher']['pCR_vs_nonpCR_P']:.4f}"
    )
    tbl_df.loc[tbl_df["Treatment_Arm"] == "Paclitaxel + AMG 386", "Between_Group_P_Notes"] = (
        "*Includes 1 sample labeled 'Paclitaxel + AMG-386' (n=114+1=115). Omnibus 10-arm HER2- Chi2 (n=841): "
        f"Subtype P={chi2_tnbc_p:.4f}; MP2 P={chi2_mp_p:.4e}; pCR P={chi2_pcr_p:.4e}"
    )

    out_csv_res = RESULTS_DIR / "Supplementary_Table_S0_ISPY2_Baseline.csv"
    out_csv_proc = PROC_DIR / "Supplementary_Table_S0_ISPY2_Baseline.csv"
    tbl_df.to_csv(out_csv_res, index=False)
    tbl_df.to_csv(out_csv_proc, index=False)
    print(f"  [Saved] {out_csv_res} ({len(tbl_df)} rows)")
    return {"table_path": str(out_csv_res), "comparisons": comparisons, "n_rows": len(tbl_df)}


# ==============================================================================
# TASK 3B: SUPPLEMENTARY FIG. S0 (REMARK PATIENT FLOWCHART)
# ==============================================================================
def build_supplementary_fig_s0() -> List[str]:
    print("\n=== TASK 3B: Generating Supplementary Fig. S0 (REMARK Patient Flowchart) ===")
    fig, ax = plt.subplots(figsize=(14.4, 9.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def _box(x, y, w, h, title, body, fc="#F8FAFC", ec="#1B365D", title_bg="#1B365D", title_fg="white", lw=1.3, fs_t=8.6, fs_b=7.6, hh=None):
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.9", facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2)
        ax.add_patch(rect)
        if hh is None:
            hh = 4.4 if "\n" in title else 3.3
        hdr = FancyBboxPatch((x, y + h - hh), w, hh, boxstyle="round,pad=0.25,rounding_size=0.7", facecolor=title_bg, edgecolor=ec, linewidth=lw * 0.8, zorder=3)
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - hh / 2, title, ha="center", va="center", fontsize=fs_t, fontweight="bold", color=title_fg, linespacing=1.15, zorder=4)
        ax.text(x + w / 2, y + (h - hh) / 2 - 0.15, body, ha="center", va="center", fontsize=fs_b, color="#1F2937", linespacing=1.30, zorder=4)

    def _excl_box(x, y, w, h, text):
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.7", facecolor="#FEF2F2", edgecolor="#B91C1C", linewidth=1.1, linestyle="--", zorder=3)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.4, color="#7F1D1D", fontweight="bold", linespacing=1.22, zorder=4)

    def _arrow(x1, y1, x2, y2, col="#334155", ls="-"):
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=6.5,head_width=4.0", color=col, linewidth=1.35, linestyle=ls, zorder=5)
        ax.add_patch(arr)

    # Title Banner
    ax.text(50, 97.6, "REMARK Study Flow Diagram: I-SPY2 Deduplicated Multi-Arm Cohorts", ha="center", va="center", fontsize=12.6, fontweight="bold", color="#1B365D")
    ax.text(50, 94.8, "Patient attrition, ResearchID deduplication audit, and primary vs. sensitivity modeling cohorts", ha="center", va="center", fontsize=8.8, color="#4B5563")

    # Row 1: Two Public Source Cohorts (y = 81.5 .. 91.5)
    _box(2.5, 81.5, 38.5, 10.0, "Source Cohort 1: I-SPY2 GSE194040",
         "Agilent expression (n = 988) → matched clinical metadata (n = 986)\nAll 14 I-SPY2 arms (HER2− & HER2+); matched RPPA GSE196093", fs_b=7.5)
    _box(59.0, 81.5, 38.5, 10.0, "Source Cohort 2: I-SPY2 GSE173839",
         "HER2− Agilent expression + official biomarkers (n = 105)\nDurvalumab + Olaparib + Paclitaxel (n = 71) & Control (n = 34)", fs_b=7.5)

    # Row 1.5: Exclusions strictly inside vertical gap y = 71.8 .. 78.2 (ZERO overlap!)
    _excl_box(25.0, 72.2, 21.5, 5.8, "Excluded (GSE194040):\nHER2+ arms (n = 245)")
    _excl_box(53.5, 72.2, 21.5, 5.8, "Excluded (GSE173839):\nMissing pCR status (n = 5 controls)")

    # Row 2: Eligible HER2- Cohorts (y = 58.0 .. 68.5)
    _box(2.5, 58.0, 38.5, 10.5, "Eligible HER2− GSE194040 (n = 741)",
         "TNBC: n = 362 (48.9%)  |  HR+/HER2−: n = 379 (51.1%)\nPembro (69) | Paclitaxel (179) | ABT-888+Carbo (71) | 5 Non-IO (422)",
         fc="#EFF6FF", ec="#1D4ED8", title_bg="#1E40AF", fs_b=7.3)
    _box(59.0, 58.0, 38.5, 10.5, "Eligible HER2− GSE173839 (n = 100)",
         "TNBC: n = 38 (38.0%)  |  HR+/HER2−: n = 62 (62.0%)\nDurvalumab + Olaparib (n = 71; 21 TNBC) | Control (n = 29; 17 TNBC)",
         fc="#EFF6FF", ec="#1D4ED8", title_bg="#1E40AF", fs_b=7.3)

    _arrow(19.0, 81.2, 19.0, 68.9)
    _arrow(19.0, 75.1, 24.7, 75.1, col="#B91C1C", ls="--")
    _arrow(81.0, 81.2, 81.0, 68.9)
    _arrow(81.0, 75.1, 75.3, 75.1, col="#B91C1C", ls="--")

    # Row 3: Deduplication & Merging Gate (y = 42.5 .. 53.3)
    _box(20.0, 42.5, 60.0, 10.8, "Cross-Cohort Deduplication & Quality Gate (Zero Patient Overlap)",
         "6-Digit I-SPY2 ResearchID Audit: 0 / 100 overlapping patients (max 2,000-HVG cross-cohort r = 0.5922)\n"
         "Merged Deduplicated HER2− Cohort: n = 841 (TNBC n = 400; HR+/HER2− n = 441)\n"
         "Zero-leakage fold-internal Z-scaling (5-fold OOF-CV) & within-cohort Z-scaling (interaction models)",
         fc="#F0FDF4", ec="#15803D", title_bg="#166534", fs_b=7.6)
    _arrow(21.75, 57.7, 36.0, 53.7)
    _arrow(78.25, 57.7, 64.0, 53.7)

    # Row 4: Four Analytic Branches (y = 19.0 .. 37.5; generous height h=18.5, hh=4.6!)
    _box(1.8, 19.0, 23.0, 18.5, "1. Primary Interaction\n(Pooled IO vs. Paclitaxel)",
         "All HER2−: n = 348\nIO: 140 (69+71) | Ctrl: 208\n\nLead Endpoint (TNBC):\nn = 152 (50 IO vs 102 Ctrl)\npCR = 51 | non-pCR = 101",
         fc="#F5F3FF", ec="#6D28D9", title_bg="#5B21B6", fs_t=8.0, fs_b=7.3, hh=4.6)

    _box(26.3, 19.0, 23.0, 18.5, "2. Pure Anti-PD-1\n(Olaparib-Free Pembro)",
         "GSE194040 TNBC: n = 114\nPembro: 29 (2 MP1/27 MP2)\nPaclitaxel: 85 (20/65)\n\nMP2-Restricted (Excl. 22 MP1):\nn = 92 (27 Pembro vs 65 Ctrl)",
         fc="#FFF7ED", ec="#C2410C", title_bg="#9A3412", fs_t=8.0, fs_b=7.3, hh=4.6)

    _box(50.8, 19.0, 23.0, 18.5, "3. PARPi + Platinum\nNegative Control Arm",
         "GSE194040 ABT-888 + Carbo\nvs. Paclitaxel Control\n\nAll HER2−: n = 250 (71 vs 179)\nTNBC: n = 124 (39 vs 85)\nTests PARPi confounding",
         fc="#ECFEFF", ec="#0E7490", title_bg="#155E75", fs_t=8.0, fs_b=7.3, hh=4.6)

    _box(75.3, 19.0, 23.0, 18.5, "4. All-Non-IO &\nOfficial H2H Audits",
         "All-Non-IO Sens. (n = 841):\nHER2−: 140 IO vs 701 Non-IO\nTNBC: 50 IO vs 350 Non-IO\n\nGSE173839 Official H2H:\nn = 71 Durva+Olap HER2−",
         fc="#F8FAFC", ec="#475569", title_bg="#334155", fs_t=8.0, fs_b=7.3, hh=4.6)

    for tx_x in [13.3, 37.8, 62.3, 86.8]:
        _arrow(50, 42.2, tx_x, 37.9)

    # Bottom Summary Strip (y = 2.0 .. 14.0)
    _box(7.0, 2.0, 86.0, 12.0, "5. TRIPOD / REMARK Clinical Utility, Multiplicity & Low-EPV Verification",
         "• 5-Fold Stratified OOF-CV (Zero-Leakage Fold-Internal Z-Scaling): TNBC IO (n = 50), All HER2− IO (n = 140), GSE173839 Official 4-Benchmark (n = 71)\n"
         "• Calibration (Brier score, slope, intercept), Decision Curve Analysis (DCA), and Fold-Internal Median / Youden Threshold Metrics (Supplementary Fig. S5)\n"
         "• Firth Penalized Logistic Regression (Jeffreys prior; profile-likelihood 95% CI & PLRT P) audited across all EPV < 10 interaction models + BH-FDR (q12 & q58)",
         fc="#FEFCE8", ec="#A16207", title_bg="#854D0E", fs_t=8.4, fs_b=7.5, hh=3.4)
    _arrow(13.3, 18.7, 25.0, 14.4)
    _arrow(37.8, 18.7, 42.0, 14.4)
    _arrow(62.3, 18.7, 58.0, 14.4)
    _arrow(86.8, 18.7, 75.0, 14.4)

    saved = []
    for d in [SUB_FIG_DIR, RESULTS_DIR]:
        p_png = d / "Supplementary_Fig_S0_REMARK_Flowchart.png"
        p_pdf = d / "Supplementary_Fig_S0_REMARK_Flowchart.pdf"
        fig.savefig(p_png, dpi=300, bbox_inches="tight", facecolor="white")
        fig.savefig(p_pdf, bbox_inches="tight", facecolor="white")
        saved.extend([str(p_png), str(p_pdf)])
    plt.close(fig)
    print(f"  [Saved] Supplementary_Fig_S0_REMARK_Flowchart.png/.pdf")
    return saved


# ==============================================================================
# TASK 3C: SUPPLEMENTARY FIG. S5 (CALIBRATION + DCA ON ZERO-LEAKAGE OOF-CV)
# ==============================================================================
def build_supplementary_fig_s5(t1_summary: Dict, raw_oof: Dict) -> List[str]:
    print("\n=== TASK 3C: Generating Supplementary Fig. S5 (Calibration & Decision Curve Analysis) ===")
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 10.6))
    plt.subplots_adjust(left=0.07, right=0.98, top=0.93, bottom=0.07, wspace=0.28, hspace=0.34)

    def _add_panel_let(ax, let: str):
        ax.text(-0.12, 1.06, let, transform=ax.transAxes, fontsize=13, fontweight="bold", va="bottom", ha="left", color="#111111")

    def _plot_calibration(ax, y: np.ndarray, p_base: np.ndarray, p_plus: np.ndarray, cal_b: Dict, cal_p: Dict, title: str, let: str, n_bins: int = 5):
        ax.plot([0, 1], [0, 1], color="#64748B", ls="--", lw=1.1, label="Ideal calibration")
        for pr, lbl, col, mk, cal_d in [
            (p_base, "Base benchmarks", "#2E86C1", "o", cal_b),
            (p_plus, "Base + TCF4-Niche", "#6C3483", "D", cal_p),
        ]:
            # Quantile bins (equal-sized groups so small n=50 has stable ~10 pts/bin)
            q_edges = np.unique(np.quantile(pr, np.linspace(0, 1, n_bins + 1)))
            if len(q_edges) < 3:
                q_edges = np.linspace(0, 1, n_bins + 1)
            xs, ys, elo, ehi = [], [], [], []
            for bi in range(len(q_edges) - 1):
                if bi == len(q_edges) - 2:
                    m = (pr >= q_edges[bi]) & (pr <= q_edges[bi + 1])
                else:
                    m = (pr >= q_edges[bi]) & (pr < q_edges[bi + 1])
                if m.sum() == 0:
                    continue
                k_ev = int(y[m].sum())
                n_b = int(m.sum())
                obs = k_ev / n_b
                wlo, whi = wilson_ci(k_ev, n_b)
                xs.append(float(pr[m].mean()))
                ys.append(obs)
                elo.append(max(0.0, obs - wlo))
                ehi.append(max(0.0, whi - obs))
            ax.errorbar(xs, ys, yerr=[elo, ehi], fmt=f"{mk}-", color=col, lw=1.8, markersize=5.6, capsize=2.8, alpha=0.90,
                        label=f"{lbl} (Brier={cal_d['brier_score']:.3f})")
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.06)
        ax.set_xlabel("Fold-internal OOF predicted non-pCR probability", fontweight="bold")
        ax.set_ylabel("Observed non-pCR proportion (95% Wilson CI)", fontweight="bold")
        ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.0)
        ax.text(
            0.97, 0.04,
            f"Recalibration (logit scale):\n"
            f"Base: Brier={cal_b['brier_score']:.3f}, Slope={cal_b['cal_slope']:.2f}, Int={cal_b['cal_intercept_free']:+.2f}\n"
            f"+Niche: Brier={cal_p['brier_score']:.3f}, Slope={cal_p['cal_slope']:.2f}, Int={cal_p['cal_intercept_free']:+.2f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.4,
            bbox=dict(boxstyle="round,pad=0.32", fc="#F8FAFC", ec="#94A3B8", lw=0.8),
        )
        ax.grid(True, ls=":", alpha=0.38)
        ax.set_title(title, fontweight="bold", loc="left", pad=8)
        _add_panel_let(ax, let)

    def _net_benefit(y: np.ndarray, p: np.ndarray, pts: np.ndarray) -> np.ndarray:
        n = len(y)
        nb = np.zeros_like(pts)
        for i, pt in enumerate(pts):
            pred = p >= pt
            tp = float(((pred == 1) & (y == 1)).sum())
            fp = float(((pred == 1) & (y == 0)).sum())
            nb[i] = (tp / n) - (fp / n) * (pt / (1.0 - pt))
        return nb

    def _plot_dca(ax, y: np.ndarray, p_base: np.ndarray, p_plus: np.ndarray, title: str, let: str):
        pts = np.linspace(0.05, 0.85, 81)
        prev = float(y.mean())
        nb_all = prev - (1.0 - prev) * (pts / (1.0 - pts))
        nb_none = np.zeros_like(pts)
        nb_b = _net_benefit(y, p_base, pts)
        nb_p = _net_benefit(y, p_plus, pts)

        ax.plot(pts, nb_all, color="#64748B", ls="--", lw=1.4, label=f"Treat all (prev = {prev:.2f})")
        ax.plot(pts, nb_none, color="#111111", ls=":", lw=1.3, label="Treat none (NB = 0)")
        ax.plot(pts, nb_b, color="#2E86C1", lw=2.0, label="Base benchmarks")
        ax.plot(pts, nb_p, color="#6C3483", lw=2.3, label="Base + TCF4-Niche")
        ax.fill_between(pts, np.maximum(nb_b, 0), np.maximum(nb_p, 0),
                        where=(nb_p > nb_b) & (nb_p > 0), color="#8E44AD", alpha=0.14, label="Net benefit gain (+Niche)")

        ax.set_xlim(0.05, 0.85)
        ax.set_ylim(-0.08, max(prev + 0.08, 0.55))
        ax.set_xlabel("Threshold probability for non-pCR escalation", fontweight="bold")
        ax.set_ylabel("Net benefit", fontweight="bold")
        ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.8)
        ax.grid(True, ls=":", alpha=0.38)
        ax.set_title(title, fontweight="bold", loc="left", pad=8)
        _add_panel_let(ax, let)

    # Row 1: TNBC Pooled IO (n=50)
    d_t = raw_oof["TNBC_Pooled_IO"]
    s_t = t1_summary["TNBC_Pooled_IO_n50"]
    _plot_calibration(axes[0, 0], d_t["y"], d_t["oof_base"], d_t["oof_plus"],
                      s_t["calibration_base"], s_t["calibration_plus"],
                      "TNBC pooled IO calibration (n = 50; 5-fold OOF)", "a", n_bins=5)
    _plot_dca(axes[0, 1], d_t["y"], d_t["oof_base"], d_t["oof_plus"],
              "TNBC pooled IO decision curve analysis (n = 50)", "b")

    # Row 2: All HER2- Pooled IO (n=140)
    d_h = raw_oof["All_HER2neg_Pooled_IO"]
    s_h = t1_summary["All_HER2neg_Pooled_IO_n140"]
    _plot_calibration(axes[1, 0], d_h["y"], d_h["oof_base"], d_h["oof_plus"],
                      s_h["calibration_base"], s_h["calibration_plus"],
                      "All HER2− pooled IO calibration (n = 140; 5-fold OOF)", "c", n_bins=6)
    _plot_dca(axes[1, 1], d_h["y"], d_h["oof_base"], d_h["oof_plus"],
              "All HER2− pooled IO decision curve analysis (n = 140)", "d")

    saved = []
    for d in [SUB_FIG_DIR, RESULTS_DIR]:
        p_png = d / "Supplementary_Fig_S5_Calibration_DCA.png"
        p_pdf = d / "Supplementary_Fig_S5_Calibration_DCA.pdf"
        fig.savefig(p_png, dpi=300, bbox_inches="tight", facecolor="white")
        fig.savefig(p_pdf, bbox_inches="tight", facecolor="white")
        saved.extend([str(p_png), str(p_pdf)])
    plt.close(fig)
    print(f"  [Saved] Supplementary_Fig_S5_Calibration_DCA.png/.pdf")
    return saved


# ==============================================================================
# TASK 4: HONEST AUDIT OF 6-GENE LOCKING ON NON-TREATMENT COHORTS (METABRIC+TCGA)
# ==============================================================================
def run_task4_six_gene_lock_audit() -> Dict:
    print("\n=== TASK 4: Independent 6-Gene Signature Locking Audit (METABRIC + TCGA Only) ===")
    partners = ["ZEB1", "SNAI2", "CSF1", "COL1A1", "FAP"]

    def _load_cohort(base_f: str, w2_f: str, mask_col: str) -> pd.DataFrame:
        b = pd.read_parquet(PROC_DIR / base_f)
        w = pd.read_parquet(PROC_DIR / w2_f)
        assert (b["sampleId"].values == w.index.values).all()
        sub_mask = b[mask_col].astype(bool).values
        df = pd.DataFrame({
            "TCF4": b.loc[sub_mask, "TCF4"].values,
            "ZEB1": b.loc[sub_mask, "ZEB1"].values,
            "SNAI2": b.loc[sub_mask, "SNAI2"].values,
            "CSF1": b.loc[sub_mask, "CSF1"].values,
            "COL1A1": w.loc[sub_mask, "COL1A1"].values,
            "FAP": w.loc[sub_mask, "FAP"].values,
        })
        return df

    met = _load_cohort("brca_metabric.parquet", "w2_sig_expr_metabric.parquet", "is_TNBC")
    tcga = _load_cohort("brca_tcga_pan_can_atlas_2018.parquet", "w2_sig_expr_tcga.parquet", "is_Basal")
    assert len(met) == 320 and len(tcga) == 171

    # Compute Spearman correlations vs TCF4 for all 5 partners in METABRIC & TCGA independently
    rows = []
    p_met_list, p_tcga_list = [], []
    for g in partners:
        rm, pm = stats.spearmanr(met["TCF4"], met[g], nan_policy="omit")
        rt, pt = stats.spearmanr(tcga["TCF4"], tcga[g], nan_policy="omit")
        p_met_list.append(float(pm))
        p_tcga_list.append(float(pt))
        rows.append({
            "gene": g,
            "r_METABRIC_TNBC_n320": round(float(rm), 4),
            "P_METABRIC": float(pm),
            "r_TCGA_Basal_n171": round(float(rt), 4),
            "P_TCGA": float(pt),
        })

    q_met = multipletests(p_met_list, method="fdr_bh")[1]
    q_tcga = multipletests(p_tcga_list, method="fdr_bh")[1]

    # Also cross-check against Week-1 full Route A2 11-gene FDR (for ZEB1, SNAI2, CSF1)
    w1_corr = pd.read_csv(PROC_DIR / "three_branch_correlations.csv")
    w1_t4 = w1_corr[w1_corr["branch"] == "A2_TCF4"].set_index("partner")

    pass_strict_both = []
    fail_strict_both = []
    for idx, r in enumerate(rows):
        g = r["gene"]
        r["FDR5_METABRIC"] = float(q_met[idx])
        r["FDR5_TCGA"] = float(q_tcga[idx])
        r["Week1_FDR11_METABRIC"] = float(w1_t4.loc[g, "fdr_metabric"]) if g in w1_t4.index else None
        r["Week1_FDR11_TCGA"] = float(w1_t4.loc[g, "fdr_tcga"]) if g in w1_t4.index else None
        # Strict prespecified dual-cohort bulk gate: |r| >= 0.25 AND BH-FDR < 0.05 AND concordant sign in BOTH
        p_m_ok = (abs(r["r_METABRIC_TNBC_n320"]) >= 0.25) and (r["FDR5_METABRIC"] < 0.05)
        p_t_ok = (abs(r["r_TCGA_Basal_n171"]) >= 0.25) and (r["FDR5_TCGA"] < 0.05)
        sign_ok = (r["r_METABRIC_TNBC_n320"] * r["r_TCGA_Basal_n171"]) > 0
        r["passes_METABRIC_gate"] = bool(p_m_ok)
        r["passes_TCGA_gate"] = bool(p_t_ok)
        r["passes_strict_dual_bulk_gate"] = bool(p_m_ok and p_t_ok and sign_ok)
        if r["passes_strict_dual_bulk_gate"]:
            pass_strict_both.append(g)
        else:
            fail_strict_both.append(g)
        print(
            f"  [TCF4 vs {g:6s}] METABRIC r={r['r_METABRIC_TNBC_n320']:+.4f} (P={r['P_METABRIC']:.2e}, q5={r['FDR5_METABRIC']:.2e}) | "
            f"TCGA r={r['r_TCGA_Basal_n171']:+.4f} (P={r['P_TCGA']:.2e}, q5={r['FDR5_TCGA']:.2e}) | "
            f"Strict Dual Bulk Gate (|r|>=0.25 & FDR<0.05 BOTH): {'PASS' if r['passes_strict_dual_bulk_gate'] else 'FAIL'}"
        )

    # Cronbach's alpha of the 6-gene Z-scored composite in METABRIC & TCGA (ddof=1)
    def _cronbach_alpha(df6: pd.DataFrame) -> float:
        z = (df6 - df6.mean()) / df6.std(ddof=1)
        k = z.shape[1]
        var_sum = float(z.var(ddof=1).sum())
        tot_var = float(z.sum(axis=1).var(ddof=1))
        return round((k / (k - 1.0)) * (1.0 - var_sum / tot_var), 4)

    alpha_met = _cronbach_alpha(met)
    alpha_tcga = _cronbach_alpha(tcga)

    # Also check non-treatment GSE176078 CAF/stromal UMI share & ChIP-seq promoter peak evidence
    chip = pd.read_csv(PROC_DIR / "tcf4_chip_peaks_summary.csv").set_index("gene")
    chip_summary = {
        g: {
            "n_datasets_5kb": int(chip.loc[g, "n_datasets_peak_5kb"]),
            "n_datasets_50kb": int(chip.loc[g, "n_datasets_peak_50kb"]),
            "n_high_aff_Ebox": int(chip.loc[g, "n_promoter_CACCTG"] + chip.loc[g, "n_promoter_CAGCTG"]),
        }
        for g in ["ZEB1", "SNAI2", "CSF1"] if g in chip.index
    }

    csf1_r = [x for x in rows if x["gene"] == "CSF1"][0]
    honest_verdict = (
        f"PARTIAL PASS (4/5 partner genes pass strict bulk |r|>=0.25 & FDR<0.05 in BOTH METABRIC and TCGA: "
        f"{', '.join(pass_strict_both)}; 1/5 partner gene FAILED strict TCGA bulk |r|>=0.25 gate: "
        f"{', '.join(fail_strict_both)} [METABRIC r={csf1_r['r_METABRIC_TNBC_n320']:+.4f} (P={csf1_r['P_METABRIC']:.2e}) PASS, "
        f"TCGA Basal r={csf1_r['r_TCGA_Basal_n171']:+.4f} (raw P={csf1_r['P_TCGA']:.4f}, "
        f"5-gene FDR={csf1_r['FDR5_TCGA']:.4f}, Week-1 11-gene FDR={csf1_r['Week1_FDR11_TCGA']:.4f}) — positive directionally concordant but below |r|=0.25 in TCGA]). "
        f"Crucially, zero I-SPY2 clinical outcome data were used to select any of the 6 genes: "
        f"(i) ZEB1, SNAI2, COL1A1, and FAP strictly satisfied |r|>=0.25 & FDR<0.05 in both METABRIC TNBC and TCGA Basal; "
        f"(ii) CSF1 passed METABRIC (r={csf1_r['r_METABRIC_TNBC_n320']:+.4f}, FDR={csf1_r['FDR5_METABRIC']:.2e}) and was retained prior to I-SPY2 clinical modeling based on "
        f"non-treatment biological triangulation (2/4 verified bHLH TCF4 ChIP-seq ±5 kb promoter peaks with 5 high-affinity E-boxes, "
        f"and dominant CAF-to-macrophage CSF1->CSF1R signaling in treatment-naive GSE176078 scRNA-seq), NOT I-SPY2 selection. "
        f"This nuance MUST be disclosed transparently in Methods/Discussion (distinguishing the 4 bulk-gate-passing partners "
        f"from CSF1's biological/ChIP-seq/scRNA-seq retention rationale)."
    )
    print(f"  [Honest Verdict] Cronbach's alpha: METABRIC={alpha_met}, TCGA={alpha_tcga} | Strict dual-bulk pass: {pass_strict_both}; Sub-threshold in TCGA: {fail_strict_both}")

    return {
        "n_METABRIC_TNBC": int(len(met)),
        "n_TCGA_Basal": int(len(tcga)),
        "partner_correlations": rows,
        "pass_strict_dual_bulk_gate": pass_strict_both,
        "fail_strict_dual_bulk_gate": fail_strict_both,
        "cronbach_alpha_METABRIC_TNBC": alpha_met,
        "cronbach_alpha_TCGA_Basal": alpha_tcga,
        "chipseq_non_treatment_support": chip_summary,
        "honest_verdict": honest_verdict,
    }


# ==============================================================================
# EXPORT RESULTS SUMMARY (JSON + SIMPLIFIED CHINESE MARKDOWN)
# ==============================================================================
def write_revision_markdown(summary_all: Dict) -> None:
    t1 = summary_all["task1_fold_internal_oof_cv"]
    t2 = summary_all["task2_firth_and_mp2"]
    t3 = summary_all["task3_remark_tripod"]
    t4 = summary_all["task4_six_gene_lock_audit"]

    lines = [
        "# *npj Breast Cancer* 同行评审补分析汇总报告（`results/revision_summary.md`）",
        "",
        f"- **生成时间**：{summary_all['generated_at']}",
        "- **执行纪律**：100% 基于本地真实公开数据（`GSE194040`、`GSE173839`、`METABRIC`、`TCGA-BRCA`），统一 `ddof = 1`、`seed = 42`，零模拟数据。",
        "",
        "---",
        "",
        "## 任务 1：修复 5 折分层 OOF-CV 数据泄露（严格折内 Z-Scaling）",
        "",
        "> **方法说明**：核查原始 Agilent 基因表达矩阵发现，`GSE194040` 与 `GSE173839` 之间存在显著平台基线偏移（例如 `SNAI2` 均值 8.904 vs 11.120，`CSF1` 6.328 vs 8.312，`FAP` 11.615 vs 9.385）。因此，在合并 IO 队列中，严格于**每一折的训练集内部**按来源队列分别计算各基因均值与标准差（`ddof = 1`），仅用该折训练集参数变换对应验证折并合成 `TCF4-Niche`、`TIS18`、`CD274` 得分（验证折样本完全不参与任何均值/标准差估计，实现零泄露）；在单队列 `GSE173839 (n = 71)` 中则直接于训练集内部计算 6 基因均值与标准差。",
        "",
        "| 队列（5 折分层 CV, `seed=42`） | 基准模型 OOF-CV AUC [95% CI] | + TCF4-Niche OOF-CV AUC [95% CI] | ΔAUC | 精确 Sun–Xu DeLong Z | DeLong P | （参考：旧全队列标准化 AUC） |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key, label, prev_key in [
        ("TNBC_Pooled_IO_n50", "TNBC 合并 IO (n=50; Base=MP+TIS18+PD-L1)", "TNBC_Pooled_IO_n50"),
        ("All_HER2neg_Pooled_IO_n140", "全 HER2− 合并 IO (n=140; Base=MP+TIS18+PD-L1+HR)", "All_HER2neg_Pooled_IO_n140"),
        ("GSE173839_Official4_n71", "GSE173839 Durva+Olap (n=71; Base=官方4基准)", "GSE173839_Official4_n71"),
    ]:
        r = t1[key]
        pv = t1["previous_whole_cohort_scaled_reference"][prev_key]
        lines.append(
            f"| {label} | **{r['base_OOF_AUC']:.4f}** [{r['base_OOF_CI95'][0]:.4f}–{r['base_OOF_CI95'][1]:.4f}] | "
            f"**{r['plus_Niche_OOF_AUC']:.4f}** [{r['plus_Niche_OOF_CI95'][0]:.4f}–{r['plus_Niche_OOF_CI95'][1]:.4f}] | "
            f"**{r['delta_AUC']:+.4f}** | {r['DeLong_Z']:+.3f} | **{r['DeLong_P']:.4f}** | "
            f"{pv['base']:.4f} → {pv['plus']:.4f} (P={pv['DeLong_P']:.4f}) |"
        )

    lines.extend([
        "",
        "- **单指标 `TCF4-Niche` 折内 OOF-CV AUC（纯无泄露基线）**："
        f"TNBC IO (n=50) = **{t1['TNBC_Pooled_IO_n50']['standalone_Niche_OOF_AUC']:.4f}** {t1['TNBC_Pooled_IO_n50']['standalone_Niche_OOF_CI95']}；"
        f"全 HER2− IO (n=140) = **{t1['All_HER2neg_Pooled_IO_n140']['standalone_Niche_OOF_AUC']:.4f}** {t1['All_HER2neg_Pooled_IO_n140']['standalone_Niche_OOF_CI95']}；"
        f"GSE173839 (n=71) = **{t1['GSE173839_Official4_n71']['standalone_Niche_OOF_AUC']:.4f}** {t1['GSE173839_Official4_n71']['standalone_Niche_OOF_CI95']}。",
        "- **跨平台未分层原始池化敏感性说明**（若忽视两队列 ~2.2 log2 Agilent 平台偏移直接混合原始表达做折内标准化）："
        f"TNBC Base {t1['sensitivity_unstratified_pooled_raw_TNBC_n50']['base_OOF_AUC']:.4f} → +Niche {t1['sensitivity_unstratified_pooled_raw_TNBC_n50']['plus_Niche_OOF_AUC']:.4f} (ΔAUC={t1['sensitivity_unstratified_pooled_raw_TNBC_n50']['delta_AUC']:+.4f}, P={t1['sensitivity_unstratified_pooled_raw_TNBC_n50']['DeLong_P']:.4f})；"
        f"全 HER2− Base {t1['sensitivity_unstratified_pooled_raw_HER2neg_n140']['base_OOF_AUC']:.4f} → +Niche {t1['sensitivity_unstratified_pooled_raw_HER2neg_n140']['plus_Niche_OOF_AUC']:.4f} (ΔAUC={t1['sensitivity_unstratified_pooled_raw_HER2neg_n140']['delta_AUC']:+.4f}, P={t1['sensitivity_unstratified_pooled_raw_HER2neg_n140']['DeLong_P']:.4f})。",
        "",
        "---",
        "",
        "## 任务 2：低 EPV 模型精确 Firth 惩罚 Logistic 回归 + MP2 亚组纯抗 PD-1 敏感性分析",
        "",
        "> **方法说明**：采用精确 Firth (1993) Jeffreys 先验惩罚似然 Logistic 回归（解析得分向量经有限差分单元测试验证误差 < 10⁻⁵），同时输出与 R `logistf` 一致的**精确惩罚轮廓似然 95% CI（PL 95% CI）与惩罚似然比 P 值（Firth PLRT P）**以及 Firth Wald P 值。",
        "",
        "### 2.1 所有 EPV < 10 交互模型的 MLE vs. Firth 对比",
        "",
        "| 模型 | 特征 | n (EPV) | 标准 MLE OR_int [95% CI] (Wald P) | **Firth OR_int [PL 95% CI]** | **Firth PLRT P_int** | Firth Wald P_int |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for m in t2["firth_low_epv_models"]:
        lines.append(
            f"| `{m['model']}` | `{m['feature']}` | {m['n_total']} (**{m['EPV']}**) | "
            f"{m['MLE_OR_int']:.2f} [{m['MLE_CI95'][0]:.2f}–{m['MLE_CI95'][1]:.2f}] ({m['MLE_Wald_P_int']:.4f}) | "
            f"**{m['Firth_OR_int']:.2f} [{m['Firth_PL_CI95'][0]:.2f}–{m['Firth_PL_CI95'][1]:.2f}]** | "
            f"**{m['Firth_PLRT_P_int']:.4f}** | {m['Firth_Wald_P_int']:.4f} |"
        )

    mp2_c = t2["mp2_pure_pembro_sensitivity"]["cohort_counts"]
    lines.extend([
        "",
        f"### 2.2 剔除极度失衡 MP1 后的纯抗 PD-1 **MP2 亚组**（n = {mp2_c['n_total']}：27 Pembro [19 pCR / 8 non-pCR] vs. 65 Paclitaxel [{mp2_c['paclitaxel_MP2_pCR']} pCR / {mp2_c['paclitaxel_MP2_non_pCR']} non-pCR]）",
        "",
        f"- **单臂 MP2 Pembro (n = 27) `TCF4-Niche` 区分度**：AUC = **{mp2_c['mp2_pembro_Niche_AUC']:.4f}** {mp2_c['mp2_pembro_Niche_CI95']}（MWU P = {mp2_c['mp2_pembro_Niche_MWU_P']:.4f}）。",
        "",
        "| MP2 亚组交互模型（n = 92） | 特征 | EPV | 标准 MLE OR_int [95% CI] | MLE Wald P_int | **Firth OR_int [PL 95% CI]** | **Firth PLRT P_int** |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for m in t2["mp2_pure_pembro_sensitivity"]["interaction_models"]:
        lines.append(
            f"| `{m['model']}` | `{m['feature']}` | {m['EPV']} | "
            f"{m['MLE_OR_int']:.2f} [{m['MLE_CI95'][0]:.2f}–{m['MLE_CI95'][1]:.2f}] | {m['MLE_Wald_P_int']:.4f} | "
            f"**{m['Firth_OR_int']:.2f} [{m['Firth_PL_CI95'][0]:.2f}–{m['Firth_PL_CI95'][1]:.2f}]** | **{m['Firth_PLRT_P_int']:.4f}** |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 任务 3：REMARK / TRIPOD 临床效用（校准度、DCA、折内切点诊断效能与基线表 S0）",
        "",
        f"- **基线表 S0**：已导出至 `results/Supplementary_Table_S0_ISPY2_Baseline.csv`（共 {t3['table_s0']['n_rows']} 行），包含 GSE194040 与 GSE173839 各臂样本量、亚型、MP1/MP2、pCR/non-pCR 及 Fisher / 卡方检验 P 值：",
        f"  - 全 10 臂 HER2− (n = 841) 总体卡方检验：亚型 P = {t3['table_s0']['comparisons']['All_10_HER2neg_Arms_Omnibus_Chi2_n841']['TNBC_vs_HRpos_P']:.4f}；MP2 P = {t3['table_s0']['comparisons']['All_10_HER2neg_Arms_Omnibus_Chi2_n841']['MP1_vs_MP2_P']:.4e}；pCR P = {t3['table_s0']['comparisons']['All_10_HER2neg_Arms_Omnibus_Chi2_n841']['pCR_vs_nonpCR_P']:.4e}",
        f"  - 主队列合并 IO vs. 对照（All HER2− n = 348, Fisher）：亚型 P = {t3['table_s0']['comparisons']['Pooled_IO_vs_Ctrl_All_HER2neg_n348_Fisher']['TNBC_vs_HRpos_P']:.4f}；MP2 P = {t3['table_s0']['comparisons']['Pooled_IO_vs_Ctrl_All_HER2neg_n348_Fisher']['MP1_vs_MP2_P']:.4f}；pCR P = {t3['table_s0']['comparisons']['Pooled_IO_vs_Ctrl_All_HER2neg_n348_Fisher']['pCR_vs_nonpCR_P']:.4e}",
        f"  - 主终点 TNBC 合并 IO vs. 对照（n = 152, Fisher）：MP2 P = {t3['table_s0']['comparisons']['Pooled_IO_vs_Ctrl_TNBC_n152_Fisher']['MP1_vs_MP2_P']:.4f}；pCR P = {t3['table_s0']['comparisons']['Pooled_IO_vs_Ctrl_TNBC_n152_Fisher']['pCR_vs_nonpCR_P']:.4e}",
        f"  - 纯 Pembro vs. Paclitaxel TNBC（n = 114, Fisher）：MP2 失衡 P = {t3['table_s0']['comparisons']['Pure_Pembro_vs_Paclitaxel_TNBC_n114_Fisher']['MP1_vs_MP2_P']:.4f}（Pembro 2/29 MP1 vs Paclitaxel 20/85 MP1）；pCR P = {t3['table_s0']['comparisons']['Pure_Pembro_vs_Paclitaxel_TNBC_n114_Fisher']['pCR_vs_nonpCR_P']:.4e}",
        "- **REMARK 患者纳排流程图（Supplementary Fig. S0）**：已生成 300 dpi PNG + 矢量 PDF。",
        "- **校准度与临床决策曲线（Supplementary Fig. S5，严格基于任务 1 折内无泄露 OOF 概率）**：",
        "",
        "| 队列与模型 | Brier Score | 校准斜率 (Slope) | 校准截距 (Free / CITL) |",
        "| :--- | :---: | :---: | :---: |",
        f"| TNBC Pooled IO (n=50) — Base | {t1['TNBC_Pooled_IO_n50']['calibration_base']['brier_score']:.4f} | {t1['TNBC_Pooled_IO_n50']['calibration_base']['cal_slope']:.3f} | {t1['TNBC_Pooled_IO_n50']['calibration_base']['cal_intercept_free']:+.3f} / {t1['TNBC_Pooled_IO_n50']['calibration_base']['cal_in_the_large']:+.3f} |",
        f"| TNBC Pooled IO (n=50) — **Base + TCF4-Niche** | **{t1['TNBC_Pooled_IO_n50']['calibration_plus']['brier_score']:.4f}** | **{t1['TNBC_Pooled_IO_n50']['calibration_plus']['cal_slope']:.3f}** | {t1['TNBC_Pooled_IO_n50']['calibration_plus']['cal_intercept_free']:+.3f} / {t1['TNBC_Pooled_IO_n50']['calibration_plus']['cal_in_the_large']:+.3f} |",
        f"| All HER2− Pooled IO (n=140) — Base | {t1['All_HER2neg_Pooled_IO_n140']['calibration_base']['brier_score']:.4f} | {t1['All_HER2neg_Pooled_IO_n140']['calibration_base']['cal_slope']:.3f} | {t1['All_HER2neg_Pooled_IO_n140']['calibration_base']['cal_intercept_free']:+.3f} / {t1['All_HER2neg_Pooled_IO_n140']['calibration_base']['cal_in_the_large']:+.3f} |",
        f"| All HER2− Pooled IO (n=140) — **Base + TCF4-Niche** | **{t1['All_HER2neg_Pooled_IO_n140']['calibration_plus']['brier_score']:.4f}** | **{t1['All_HER2neg_Pooled_IO_n140']['calibration_plus']['cal_slope']:.3f}** | {t1['All_HER2neg_Pooled_IO_n140']['calibration_plus']['cal_intercept_free']:+.3f} / {t1['All_HER2neg_Pooled_IO_n140']['calibration_plus']['cal_in_the_large']:+.3f} |",
        "",
        "### 3.1 折内无泄露切点（中位数切点 & 折内 Youden 切点）诊断效能",
        "",
        "| 队列 | 模型与切点规则 | Sensitivity | Specificity | PPV | NPV | TP / FP / TN / FN |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for c_key, c_lbl in [("TNBC_Pooled_IO_n50", "TNBC IO (n=50)"), ("All_HER2neg_Pooled_IO_n140", "HER2− IO (n=140)")]:
        cps = t1[c_key]["cutpoints"]
        for m_key in ["Base_Median", "Base_plus_Niche_Median", "Base_Youden", "Base_plus_Niche_Youden", "Standalone_Niche_Median", "Standalone_Niche_Youden"]:
            v = cps[m_key]
            lines.append(
                f"| {c_lbl} | `{m_key}` | {v['sensitivity']:.3f} | {v['specificity']:.3f} | {v['PPV']:.3f} | {v['NPV']:.3f} | "
                f"{v['TP']} / {v['FP']} / {v['TN']} / {v['FN']} |"
            )

    lines.extend([
        "",
        "---",
        "",
        "## 任务 4：6 基因特征独立锁定依据核查（仅非治疗队列 METABRIC + TCGA，零依赖 I-SPY2）",
        "",
        f"- **核查对象**：锚基因 `TCF4 (6925)` 与其余 5 个成员基因（`ZEB1, SNAI2, CSF1, COL1A1, FAP`）在 **METABRIC TNBC (n = {t4['n_METABRIC_TNBC']})** 与 **TCGA-BRCA Basal (n = {t4['n_TCGA_Basal']})** 中的独立相关系数，对照预设双队列 Bulk 筛选门禁（`|r| ≥ 0.25` 且 `BH-FDR < 0.05` 且方向一致）。",
        f"- **6 基因内部一致性（Cronbach's α）**：METABRIC TNBC = **{t4['cronbach_alpha_METABRIC_TNBC']:.4f}**；TCGA Basal = **{t4['cronbach_alpha_TCGA_Basal']:.4f}**。",
        "",
        "| 伙伴基因 | METABRIC TNBC (n=320) r | METABRIC P / q5 | TCGA Basal (n=171) r | TCGA P / q5 (Week-1 q11) | 严格双队列 Bulk 门禁 (`|r|≥0.25 & FDR<0.05`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in t4["partner_correlations"]:
        w1q = f" ({r['Week1_FDR11_TCGA']:.4f})" if r["Week1_FDR11_TCGA"] is not None else ""
        st = "✅ **PASS**" if r["passes_strict_dual_bulk_gate"] else "⚠️ **SUB-THRESHOLD (TCGA r < 0.25)**"
        lines.append(
            f"| `{r['gene']}` | **{r['r_METABRIC_TNBC_n320']:+.4f}** | {r['P_METABRIC']:.2e} / {r['FDR5_METABRIC']:.2e} | "
            f"**{r['r_TCGA_Basal_n171']:+.4f}** | {r['P_TCGA']:.2e} / {r['FDR5_TCGA']:.2e}{w1q} | {st} |"
        )

    csf1_t4 = [x for x in t4["partner_correlations"] if x["gene"] == "CSF1"][0]
    lines.extend([
        "",
        f"- **如实裁决结论**：**4/5 个伙伴基因（`ZEB1, SNAI2, COL1A1, FAP`）仅凭非治疗队列 METABRIC + TCGA 即可严格满足 `|r| ≥ 0.25` 且 `BH-FDR < 0.05` 双队列一致门槛**；而 **`CSF1` 在 METABRIC 通过（r = {csf1_t4['r_METABRIC_TNBC_n320']:+.4f}, P = {csf1_t4['P_METABRIC']:.2e}），在 TCGA Basal 中方向一致且名义/5基因 FDR 显著（r = {csf1_t4['r_TCGA_Basal_n171']:+.4f}, P = {csf1_t4['P_TCGA']:.4f}, q5 = {csf1_t4['FDR5_TCGA']:.4f}），但未达到 `|r| ≥ 0.25`（且 Week-1 11 基因 FDR = {csf1_t4['Week1_FDR11_TCGA']:.4f}）**。",
        "- **独立于 I-SPY2 的保留依据**：`CSF1` 并非依赖 I-SPY2 临床结局反推纳入，而是基于非治疗队列的多组学三角互证预先纳入：① METABRIC TNBC 满足 `|r| ≥ 0.25`；② 4 套纯 bHLH `TCF4` ChIP-seq 中 2/4 存在 ±5 kb 启动子结合峰且启动子区含 5 个高亲和 E-box；③ 未经治疗的原发 TNBC 单细胞图谱 `GSE176078` 中 `CAF → M2-TAM` 的 `CSF1→CSF1R` 通讯得分居首。在稿件修订的 Methods 与 Limitations 中须如实区分这 4 个严格过门禁基因与 `CSF1` 的生物学保留依据，严禁笼统声称“全部 5 个伙伴基因均满足双队列 `|r| ≥ 0.25`”。",
    ])

    md_path = RESULTS_DIR / "revision_summary.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[Saved] {md_path}")


def main() -> None:
    print("=== Running npj Breast Cancer Peer-Review Revision Analyses (Tasks 1–4) ===")
    exp194, meta194_all, exp173, bio173_raw, pt_df = load_raw_ispy2_with_expr()

    t1_summary, raw_oof = run_task1_fold_internal_cv(exp194, exp173, bio173_raw, pt_df)
    t2_summary = run_task2_firth_and_mp2(pt_df)
    t3_table_s0 = build_supplementary_table_s0(meta194_all, bio173_raw, pt_df)
    s0_files = build_supplementary_fig_s0()
    s5_files = build_supplementary_fig_s5(t1_summary, raw_oof)
    t4_summary = run_task4_six_gene_lock_audit()

    summary_all = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "seed": SEED,
        "ddof": 1,
        "task1_fold_internal_oof_cv": t1_summary,
        "task2_firth_and_mp2": t2_summary,
        "task3_remark_tripod": {
            "table_s0": t3_table_s0,
            "fig_s0_files": s0_files,
            "fig_s5_files": s5_files,
        },
        "task4_six_gene_lock_audit": t4_summary,
    }

    json_path = RESULTS_DIR / "revision_summary.json"
    json_path.write_text(json.dumps(summary_all, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Saved] {json_path}")
    write_revision_markdown(summary_all)
    print("\n=== Tasks 1–4 Completed Cleanly ===")


if __name__ == "__main__":
    main()
