#!/usr/bin/env python3
"""
Standalone 5-Second Reviewer Replication Script
================================================
Manuscript:
  "bHLH TCF4 vascular-stromal program associates with neoadjuvant immunotherapy
   nonresponse in triple-negative breast cancer" (Su et al., npj Breast Cancer)

Runs strictly from the included de-identified patient-level file:
  data/Supplementary_Data_ISPY2_PatientLevel_v4.csv

Reproduces with zero external downloads:
  1. Lead primary interaction: TNBC TCF4-Niche x IO (n=152) & All HER2- (n=348)
  2. Divergent Wnt control: All HER2- TCF7L2 x IO (n=348)
  3. Proliferation-adjusted interaction: +MKI67 and +Mitotic_Score (TNBC n=152)
  4. PARPi + Platinum negative control: Veliparib+Carboplatin vs Paclitaxel (n=124)
  5. CSF1-ablated 5-gene sensitivity: Niche_noCSF1 x IO (TNBC n=152)
  6. Low-EPV Firth (1993) penalized logistic regression (+All 5 Benchmarks, EPV=5.7)
  7. Strictly fold-internal 5-fold stratified OOF-CV (using raw_* & cv5_fold_* cols)
  8. Bulk M2_TAM vs CD8_T Spearman correlations (TNBC IO n=50 & Primary n=152)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.metrics import roc_auc_score
import statsmodels.api as sm

REPO_ROOT = Path(__file__).resolve().parent
DATA_CSV = REPO_ROOT / "data" / "Supplementary_Data_ISPY2_PatientLevel_v4.csv"
RAW_NICHE_COLS = ["raw_TCF4", "raw_ZEB1", "raw_SNAI2", "raw_CSF1", "raw_COL1A1", "raw_FAP"]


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
    inv_info = np.linalg.inv(info)
    h = np.einsum("ij,jk,ik->i", X, inv_info, X) * w
    score = X.T @ (y - p + h * (0.5 - p))
    return pen_ll, score, info


def fit_firth_logistic(
    X: np.ndarray,
    y: np.ndarray,
    fixed_idx: Optional[int] = None,
    fixed_val: float = 0.0,
    init_beta: Optional[np.ndarray] = None,
    max_iter: int = 100,
    tol: float = 1e-9,
) -> Dict:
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
        max_step = float(np.max(np.abs(step_f)))
        if max_step > 5.0:
            step_f = step_f * (5.0 / max_step)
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


def firth_profile_ci_and_plrt(X: np.ndarray, y: np.ndarray, col_idx: int, full_fit: Dict) -> Dict:
    b_hat = float(full_fit["beta"][col_idx])
    ll_max = float(full_fit["pen_ll"])
    se_hat = math.sqrt(max(float(np.linalg.inv(full_fit["info"])[col_idx, col_idx]), 1e-12))
    null_fit = fit_firth_logistic(X, y, fixed_idx=col_idx, fixed_val=0.0, init_beta=full_fit["beta"])
    plrt_stat = max(0.0, 2.0 * (ll_max - float(null_fit["pen_ll"])))
    plrt_p = float(stats.chi2.sf(plrt_stat, df=1))
    target_ll = ll_max - 0.5 * float(stats.chi2.ppf(0.95, df=1))

    def _prof(val: float) -> float:
        cf = fit_firth_logistic(X, y, fixed_idx=col_idx, fixed_val=val, init_beta=full_fit["beta"])
        return float(cf["pen_ll"]) - target_ll

    lo_b = b_hat - 1.5 * se_hat
    for _ in range(25):
        if _prof(lo_b) < 0:
            break
        lo_b -= 1.5 * se_hat
    ci_lo = float(optimize.brentq(_prof, lo_b, b_hat, xtol=1e-5, maxiter=60))

    hi_b = b_hat + 1.5 * se_hat
    for _ in range(25):
        if _prof(hi_b) < 0:
            break
        hi_b += 1.5 * se_hat
    ci_hi = float(optimize.brentq(_prof, b_hat, hi_b, xtol=1e-5, maxiter=60))

    return {"OR": math.exp(b_hat), "CI_lo": math.exp(ci_lo), "CI_hi": math.exp(ci_hi), "PLRT_P": plrt_p}


def fit_interaction(df: pd.DataFrame, marker: str, tx_col: str, adj_cols: List[str], firth: bool = False) -> Dict:
    d = df.copy()
    d["ix"] = d[marker].astype(float) * d[tx_col].astype(float)
    X_df = sm.add_constant(d[[marker, tx_col, "ix"] + adj_cols].astype(float), has_constant="add")
    y = d["non_pCR"].astype(int).to_numpy()
    res = sm.Logit(y, X_df).fit(disp=False, maxiter=200)
    b = float(res.params["ix"])
    se = float(res.bse["ix"])
    out = {
        "n": len(d),
        "OR_int": math.exp(b),
        "CI_lo": math.exp(b - 1.96 * se),
        "CI_hi": math.exp(b + 1.96 * se),
        "P_int": float(res.pvalues["ix"]),
    }
    if firth:
        ff = fit_firth_logistic(X_df.to_numpy(dtype=float), y.astype(float))
        fp = firth_profile_ci_and_plrt(X_df.to_numpy(dtype=float), y.astype(float), col_idx=3, full_fit=ff)
        out.update({"Firth_OR": fp["OR"], "Firth_CI_lo": fp["CI_lo"], "Firth_CI_hi": fp["CI_hi"], "Firth_PLRT_P": fp["PLRT_P"]})
    return out


def reproduce_fold_internal_oof(pt: pd.DataFrame, fold_col: str, cohort_stratified: bool = True) -> float:
    sub = pt[pt[fold_col].notna()].copy().reset_index(drop=True)
    oof = np.zeros(len(sub), dtype=float)
    for k in range(1, 6):
        tr = sub[fold_col] != k
        te = sub[fold_col] == k
        z_tr = pd.DataFrame(index=sub.index[tr], columns=RAW_NICHE_COLS, dtype=float)
        z_te = pd.DataFrame(index=sub.index[te], columns=RAW_NICHE_COLS, dtype=float)
        if cohort_stratified:
            for coh in sub["cohort"].unique():
                mtr = tr & (sub["cohort"] == coh)
                mte = te & (sub["cohort"] == coh)
                mu = sub.loc[mtr, RAW_NICHE_COLS].mean(axis=0)
                sd = sub.loc[mtr, RAW_NICHE_COLS].std(axis=0, ddof=1)
                z_tr.loc[mtr] = (sub.loc[mtr, RAW_NICHE_COLS] - mu) / sd
                z_te.loc[mte] = (sub.loc[mte, RAW_NICHE_COLS] - mu) / sd
            raw_tr = z_tr.mean(axis=1)
            raw_te = z_te.mean(axis=1)
            for coh in sub["cohort"].unique():
                mtr = tr & (sub["cohort"] == coh)
                mte = te & (sub["cohort"] == coh)
                cmu = raw_tr.loc[mtr].mean()
                csd = raw_tr.loc[mtr].std(ddof=1)
                oof[mte.to_numpy()] = ((raw_te.loc[mte] - cmu) / csd).to_numpy()
        else:
            mu = sub.loc[tr, RAW_NICHE_COLS].mean(axis=0)
            sd = sub.loc[tr, RAW_NICHE_COLS].std(axis=0, ddof=1)
            raw_tr = ((sub.loc[tr, RAW_NICHE_COLS] - mu) / sd).mean(axis=1)
            raw_te = ((sub.loc[te, RAW_NICHE_COLS] - mu) / sd).mean(axis=1)
            oof[te.to_numpy()] = ((raw_te - raw_tr.mean()) / raw_tr.std(ddof=1)).to_numpy()
    return float(roc_auc_score(sub["non_pCR"].to_numpy(), oof))


def main() -> None:
    print("=" * 78)
    print("STANDALONE REPLICATION: bHLH TCF4 Vascular-Stromal Program in TNBC")
    print("=" * 78)
    pt = pd.read_csv(DATA_CSV)
    print(f"Loaded {DATA_CSV.name}: n = {len(pt)} HER2- patients ({int(pt['is_TNBC'].sum())} TNBC)\n")

    prim_all = pt[(pt["is_IO"] == 1) | (pt["is_Chemo_Ctrl"] == 1)].copy()
    prim_tnbc = prim_all[prim_all["is_TNBC"] == True].copy()
    parpi_tnbc = pt[(pt["cohort"] == "GSE194040") & (pt["is_TNBC"] == True) & ((pt["is_PARPi_Ctrl"] == 1) | (pt["is_Chemo_Ctrl"] == 1))].copy()
    tnbc_io = pt[(pt["is_TNBC"] == True) & (pt["is_IO"] == 1)].copy()

    # 1. Primary & proliferation & CSF1 & PARPi & TCF7L2 interactions
    r_lead = fit_interaction(prim_tnbc, "TCF4_Niche_z", "is_IO", ["is_Durva"])
    r_mki = fit_interaction(prim_tnbc, "TCF4_Niche_z", "is_IO", ["is_Durva", "MKI67_z"])
    r_mit = fit_interaction(prim_tnbc, "TCF4_Niche_z", "is_IO", ["is_Durva", "Mitotic_Score_z"])
    r_all5 = fit_interaction(prim_tnbc, "TCF4_Niche_z", "is_IO", ["is_Durva", "mp_bin", "CD274_z", "TIS18_z", "M2_TAM_z", "CD8_T_z"], firth=True)
    r_csf1 = fit_interaction(prim_tnbc, "Niche_noCSF1_z", "is_IO", ["is_Durva"])
    r_parpi = fit_interaction(parpi_tnbc, "TCF4_Niche_z", "is_PARPi_Ctrl", [])
    r_her2 = fit_interaction(prim_all, "TCF4_Niche_z", "is_IO", ["is_Durva", "hr"])
    r_tcf7 = fit_interaction(prim_all, "TCF7L2_z", "is_IO", ["is_Durva", "hr"])

    # 2. Apparent AUCs & Spearman M2-CD8
    auc_niche = float(roc_auc_score(tnbc_io["non_pCR"], tnbc_io["TCF4_Niche_z"]))
    auc_tcf4 = float(roc_auc_score(tnbc_io["non_pCR"], tnbc_io["TCF4_z"]))
    auc_m2 = float(roc_auc_score(tnbc_io["non_pCR"], tnbc_io["M2_TAM_z"]))
    rho_50, p_50 = stats.spearmanr(tnbc_io["CD8_T_z"], tnbc_io["M2_TAM_z"])
    rho_152, p_152 = stats.spearmanr(prim_tnbc["CD8_T_z"], prim_tnbc["M2_TAM_z"])

    # 3. Strictly fold-internal 5-fold OOF-CV directly from raw_* & cv5_fold_*
    oof_tnbc = reproduce_fold_internal_oof(pt, "cv5_fold_TNBC_IO", cohort_stratified=True)
    oof_her2 = reproduce_fold_internal_oof(pt, "cv5_fold_HER2neg_IO", cohort_stratified=True)

    print(f"1. Lead Primary TNBC Niche x IO (n={r_lead['n']}):     OR_int = {r_lead['OR_int']:.2f} [{r_lead['CI_lo']:.2f}-{r_lead['CI_hi']:.2f}], P = {r_lead['P_int']:.4f}")
    print(f"2. TNBC + MKI67 Proliferation (n={r_mki['n']}):       OR_int = {r_mki['OR_int']:.2f} [{r_mki['CI_lo']:.2f}-{r_mki['CI_hi']:.2f}], P = {r_mki['P_int']:.4f}")
    print(f"3. TNBC + Mitotic_Score (n={r_mit['n']}):             OR_int = {r_mit['OR_int']:.2f} [{r_mit['CI_lo']:.2f}-{r_mit['CI_hi']:.2f}], P = {r_mit['P_int']:.4f}")
    print(f"4. TNBC + All 5 Benchmarks (EPV=5.7):       MLE OR_int = {r_all5['OR_int']:.2f} (P={r_all5['P_int']:.4f}) | Firth OR_int = {r_all5['Firth_OR']:.2f} [{r_all5['Firth_CI_lo']:.2f}-{r_all5['Firth_CI_hi']:.2f}], PLRT P = {r_all5['Firth_PLRT_P']:.4f}")
    print(f"5. TNBC CSF1-Ablated 5-Gene (n={r_csf1['n']}):        OR_int = {r_csf1['OR_int']:.2f} [{r_csf1['CI_lo']:.2f}-{r_csf1['CI_hi']:.2f}], P = {r_csf1['P_int']:.4f}")
    print(f"6. TNBC PARPi + Platinum Ctrl (n={r_parpi['n']}):      OR_int = {r_parpi['OR_int']:.2f} [{r_parpi['CI_lo']:.2f}-{r_parpi['CI_hi']:.2f}], P = {r_parpi['P_int']:.4f}")
    print(f"7. All HER2- Niche x IO (n={r_her2['n']}):            OR_int = {r_her2['OR_int']:.2f} [{r_her2['CI_lo']:.2f}-{r_her2['CI_hi']:.2f}], P = {r_her2['P_int']:.4f}")
    print(f"8. All HER2- TCF7L2 x IO (n={r_tcf7['n']}):           OR_int = {r_tcf7['OR_int']:.2f} [{r_tcf7['CI_lo']:.2f}-{r_tcf7['CI_hi']:.2f}], P = {r_tcf7['P_int']:.4f}")
    print(f"9. Apparent TNBC IO AUCs (n=50):            Niche = {auc_niche:.3f} | TCF4 = {auc_tcf4:.3f} | M2_TAM = {auc_m2:.3f}")
    print(f"10. Fold-Internal 5-Fold OOF-CV (Niche):    TNBC (n=50) = {oof_tnbc:.4f} | All HER2- (n=140) = {oof_her2:.4f}")
    print(f"11. Bulk M2-CD8 Spearman rho:               TNBC IO (n=50) = {rho_50:+.3f} (P={p_50:.4f}) | Primary (n=152) = {rho_152:+.3f} (P={p_152:.2e})")

    # Exact reproducibility assertions against manuscript tables
    assert round(r_lead["OR_int"], 2) == 3.98 and round(r_lead["P_int"], 4) == 0.0042
    assert round(r_mki["OR_int"], 2) == 3.98 and round(r_mki["P_int"], 4) == 0.0041
    assert round(r_mit["OR_int"], 2) == 3.98 and round(r_mit["P_int"], 4) == 0.0044
    assert round(r_all5["Firth_OR"], 2) == 4.16 and round(r_all5["Firth_PLRT_P"], 4) == 0.0012
    assert round(r_csf1["OR_int"], 2) == 4.67 and round(r_csf1["P_int"], 4) == 0.0021
    assert round(r_parpi["OR_int"], 2) == 1.17 and round(r_parpi["P_int"], 4) == 0.7185
    assert round(r_her2["OR_int"], 2) == 1.87 and round(r_her2["P_int"], 4) == 0.0222
    assert round(r_tcf7["OR_int"], 2) == 0.51 and round(r_tcf7["P_int"], 4) == 0.0095
    assert round(auc_niche, 3) == 0.810 and round(auc_tcf4, 3) == 0.769 and round(auc_m2, 3) == 0.364
    assert round(oof_tnbc, 4) == 0.7549 and round(oof_her2, 4) == 0.6960
    assert round(rho_50, 3) == 0.451 and round(rho_152, 3) == 0.452
    print("\n[ALL 11 REPLICATION ASSERTIONS PASSED WITH ZERO NUMERICAL DRIFT]")


if __name__ == "__main__":
    main()
