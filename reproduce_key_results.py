#!/usr/bin/env python3
"""
Standalone Reviewer Replication Script (v1.1.4)
========================================================
Manuscript:
  "bHLH TCF4 vascular-stromal program associates with neoadjuvant immunotherapy
   nonresponse in triple-negative breast cancer" (Su et al., npj Breast Cancer)

Runs strictly from the included de-identified files in data/:
  - data/Supplementary_Data_ISPY2_PatientLevel.csv
  - data/ISPY2_Platform_And_SingleSampleRank.csv
  - data/Supplementary_Table_S0_ISPY2_Baseline.csv
  - data/Supplementary_Tables_npjBC.xlsx
  - data/v4_extended64_table2_fdr.csv

Reproduces 18 locked manuscript assertions with zero external downloads:
   1. Lead primary interaction: TNBC TCF4-Niche x IO (n=152)
   2. Proliferation-adjusted interaction: +MKI67 (TNBC n=152)
   3. Proliferation-adjusted interaction: +Mitotic_Score (TNBC n=152)
   4. Low-EPV Firth (1993) penalized logistic regression (+All 5 Benchmarks, EPV=5.7)
   5. CSF1-ablated 5-gene sensitivity: Niche_noCSF1 x IO (TNBC n=152)
   6. PARPi + Platinum negative control: Veliparib+Carboplatin vs Paclitaxel (n=124)
   7. All HER2- primary interaction: TCF4-Niche x IO (n=348)
   8. Divergent Wnt control: All HER2- TCF7L2 x IO (n=348)
   9. Apparent TNBC IO AUCs (n=50): Niche, TCF4, M2_TAM
  10. Strictly fold-internal 5-fold stratified OOF-CV (TNBC n=50 & All HER2- n=140)
  11. Bulk M2_TAM vs CD8_T Spearman correlations (TNBC IO n=50 & Primary n=152)
  12. Keller symmetric dual-interaction: Mitotic_Score x IO Firth (TNBC n=152)
  13. Single-platform sensitivity: GPL20078-only TNBC Firth (n=123)
  14. Single-sample within-sample rank score: TNBC IO AUC (n=50) & Firth P_int (n=152)
  15. Table_S0 Part A vs Part B MammaPrint (MP1/MP2) zero-drift reconciliation
  16. Table_S5 m=64 extended BH-FDR exact recomputation (max error <= 1e-6)
  17. S8A Keller separation and profile likelihood audit
  18. S8N cohort-relaxed model and post hoc component diagnostic
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import openpyxl
import pandas as pd
from scipy import optimize, stats
from sklearn.metrics import roc_auc_score
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

REPO_ROOT = Path(__file__).resolve().parent
DATA_CSV = REPO_ROOT / "data" / "Supplementary_Data_ISPY2_PatientLevel.csv"
PLAT_RANK_CSV = REPO_ROOT / "data" / "ISPY2_Platform_And_SingleSampleRank.csv"
TABLE_S0_CSV = REPO_ROOT / "data" / "Supplementary_Table_S0_ISPY2_Baseline.csv"
TABLE_S5_CSV = REPO_ROOT / "data" / "v4_extended64_table2_fdr.csv"
TABLES_XLSX = REPO_ROOT / "data" / "Supplementary_Tables_npjBC.xlsx"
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
    max_iter: int = 120,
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
    for _ in range(30):
        if _prof(lo_b) < 0:
            break
        lo_b -= 1.5 * se_hat
    ci_lo = float(optimize.brentq(_prof, lo_b, b_hat, xtol=1e-5, maxiter=60))

    hi_b = b_hat + 1.5 * se_hat
    for _ in range(30):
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


def _parse_leading_int(val: object) -> int:
    m = re.match(r"^\s*([\d,]+)", str(val))
    if not m:
        raise ValueError(f"Cannot parse leading integer from {val!r}")
    return int(m.group(1).replace(",", ""))


def verify_table_s0_mp_reconciliation(pt: pd.DataFrame) -> Dict[str, int]:
    s0 = pd.read_csv(TABLE_S0_CSV)
    part_a = s0[s0["Section"] == "Part_A_All_7_Cohorts_Flow"]
    part_b = s0[s0["Section"] == "Part_B_ISPY2_Arm_Baseline"]
    part_s = s0[s0["Section"] == "Part_B_ISPY2_Summary"]

    a194 = part_a[part_a["Cohort"].str.contains("GSE194040", na=False)].iloc[0]
    a173 = part_a[part_a["Cohort"].str.contains("GSE173839", na=False)].iloc[0]
    b194 = part_b[part_b["Cohort"].str.contains("GSE194040", na=False)]
    b173 = part_b[part_b["Cohort"].str.contains("GSE173839", na=False)]
    s_all = part_s[part_s["Treatment_Arm"].str.contains("All HER2-", na=False)].iloc[0]

    a194_mp1, a194_mp2 = _parse_leading_int(a194["MP1_n_pct"]), _parse_leading_int(a194["MP2_n_pct"])
    a173_mp1, a173_mp2 = _parse_leading_int(a173["MP1_n_pct"]), _parse_leading_int(a173["MP2_n_pct"])
    b194_mp1 = int(sum(_parse_leading_int(v) for v in b194["MP1_n_pct"]))
    b194_mp2 = int(sum(_parse_leading_int(v) for v in b194["MP2_n_pct"]))
    b173_mp1 = int(sum(_parse_leading_int(v) for v in b173["MP1_n_pct"]))
    b173_mp2 = int(sum(_parse_leading_int(v) for v in b173["MP2_n_pct"]))
    s_all_mp1, s_all_mp2 = _parse_leading_int(s_all["MP1_n_pct"]), _parse_leading_int(s_all["MP2_n_pct"])

    pt_mp1 = int((pt["mp_bin"] == 0).sum())
    pt_mp2 = int((pt["mp_bin"] == 1).sum())

    # Cross-check Excel workbook Table_S0_Cohort_Baseline matches CSV Part A
    wb = openpyxl.load_workbook(TABLES_XLSX, data_only=True)
    ws0 = wb["Table_S0_Cohort_Baseline"]
    xl_rows = [[ws0.cell(r, c).value for c in range(1, ws0.max_column + 1)] for r in range(1, ws0.max_row + 1)]
    xl_194 = [r for r in xl_rows if r[0] == "Part_A_All_7_Cohorts_Flow" and "GSE194040" in str(r[1])][0]
    xl_173 = [r for r in xl_rows if r[0] == "Part_A_All_7_Cohorts_Flow" and "GSE173839" in str(r[1])][0]
    xl_diff = (
        abs(_parse_leading_int(xl_194[10]) - b194_mp1)
        + abs(_parse_leading_int(xl_194[11]) - b194_mp2)
        + abs(_parse_leading_int(xl_173[10]) - b173_mp1)
        + abs(_parse_leading_int(xl_173[11]) - b173_mp2)
    )

    total_diff = (
        abs(a194_mp1 - b194_mp1)
        + abs(a194_mp2 - b194_mp2)
        + abs(a173_mp1 - b173_mp1)
        + abs(a173_mp2 - b173_mp2)
        + abs((a194_mp1 + a173_mp1) - s_all_mp1)
        + abs((a194_mp2 + a173_mp2) - s_all_mp2)
        + abs(s_all_mp1 - pt_mp1)
        + abs(s_all_mp2 - pt_mp2)
        + xl_diff
    )
    return {
        "gse194040_partA_mp1": a194_mp1,
        "gse194040_partA_mp2": a194_mp2,
        "gse173839_partA_mp1": a173_mp1,
        "gse173839_partA_mp2": a173_mp2,
        "total_mp1": pt_mp1,
        "total_mp2": pt_mp2,
        "total_diff": int(total_diff),
    }


def verify_table_s5_bh_fdr() -> Tuple[int, float]:
    ext64 = pd.read_csv(TABLE_S5_CSV)
    pvals = ext64["P_int"].to_numpy(dtype=float)
    q_stored = ext64["BH_FDR_Extended64"].to_numpy(dtype=float)
    q_recomp = multipletests(pvals, method="fdr_bh")[1]
    max_err = float(np.max(np.abs(q_recomp - q_stored)))
    return int(len(ext64)), max_err


def audit_sensitivity():
    """Recompute S8A and S8N. Check free score residuals and profile endpoints."""
    import json
    df=pd.read_csv(DATA_CSV)
    df=df[(df.is_IO==1)|(df.is_Chemo_Ctrl==1)]
    a=openpyxl.load_workbook(TABLES_XLSX,data_only=True).worksheets[-1]
    for i in [*range(3,15),323]:
     allhr=9<=i<=14
     d=df if allhr else df[df.is_TNBC==1]
     assert d.ResearchID.nunique()==len(d)==(348 if allhr else 152)
     x,t,c=d.TCF4_Niche_z,d.is_IO,d.is_Durva
     z=d[a.cell(i,11).value.split()[0]] if i!=323 else c
     X=np.column_stack([np.ones(len(d)),x,t,x*t,c]+([d.hr] if allhr else [])+([x*c] if i==323 else [] if z.equals(c) else [z])+[z*t]).astype(float)
     y=d.non_pCR.to_numpy(float)
     if i==6:assert list(y[(d.mp_bin==0)&(t==1)])==[1]*4
     m=sm.Logit(y,X).fit(disp=False,maxiter=35)
     ok=bool(m.mle_retvals['converged'])
     f=fit_firth_logistic(X,y);n=fit_firth_logistic(X,y,3,0.,f['beta'])
     p=firth_profile_ci_and_plrt(X,y,3,f)
     def err(b,j=None):
      u=_firth_ll_and_score(b['beta'],X,y)[1]
      return max(abs(u if j==None else np.delete(u,j)))
     errmax=max(err(f),err(n,3))
     for k in ['CI_lo','CI_hi']:
      q=fit_firth_logistic(X,y,3,math.log(p[k]),f['beta'])
      errmax=max(errmax,err(q,3))
      assert abs(2*(f['pen_ll']-q['pen_ll'])-stats.chi2.ppf(.95,1))<.0001
     assert errmax<1e-7 and ok==(i!=6)
     r=[float(np.exp(m.params[3])),*np.exp(m.conf_int()[3]),m.pvalues[3]]
    
     if i!=323:
      assert abs(p['OR']-a.cell(i,8).value)<.00006 and abs(p['PLRT_P']-a.cell(i,10).value)<1e-7
      if ok:assert abs(r[0]-a.cell(i,5).value)<.00006
      assert [a.cell(i,j).value for j in (13,15,16,17)]==[ok,True,True,False]
      assert np.allclose([p['CI_lo'],p['CI_hi']],json.loads(a.cell(i,9).value),rtol=0,atol=.00006)
      if i==6:
       assert a['B6'].value=='Keller_MP_x_IO' and '4/4 non-pCR' in a['N6'].value
       assert abs(p['OR']-3.757434)<1e-5 and abs(p['PLRT_P']-.002834655)<1e-7
     else:
      assert a['A323'].value=='Pooled_common_score_x_IO' and a['D323'].value==152
      assert [a.cell(i,j).value for j in range(16,20)]==[True,True,True,False]
      assert np.allclose(r,[3.087921,1.168252,8.161984,.022993698],atol=1e-6,rtol=0)
      assert np.allclose(r,[a['J323'].value,*json.loads(a['K323'].value),a['L323'].value],atol=1e-6,rtol=0)
      fp=[p['OR'],p['CI_lo'],p['CI_hi'],p['PLRT_P']]
      assert np.allclose(fp,[a['M323'].value,*json.loads(a['N323'].value),a['O323'].value],atol=1e-6,rtol=0)
      assert np.allclose(fp,[2.714688,1.155766,7.348644,.020918292],atol=1e-5,rtol=0)
    print("17. S8A: 12 Keller fits, MP1 IO 4/4 non-pCR, TNBC MP MLE nonconvergent (expected), Firth OR 3.7574, PLRT P 0.002835. Zero fallback.")
    print(f"18. S8N: common score-by-IO interaction, MLE {r[0]:.6f}, P {r[3]:.8f}, Firth {fp[0]:.6f}, PLRT P {fp[3]:.8f}")
    import statsmodels.formula.api as sf
    rho=d.TCF4_Niche_z.corr(d.Niche_noTCF4_z,method='spearman')
    joint=sf.logit("non_pCR ~ TCF4_z*is_IO + Niche_noTCF4_z*is_IO + is_Durva",d).fit(disp=False)
    key='TCF4_z:is_IO'
    limits=np.exp(joint.conf_int().loc[key])
    assert joint.mle_retvals["converged"] and abs(rho-.98790656)<1e-6
    assert np.allclose([np.exp(joint.params[key]),*limits,joint.pvalues[key]],[2.23655,.6995,7.1506,.174656],atol=.0001)
    print("Post hoc attribution: rho",rho,"conditional interaction OR",np.exp(joint.params[key]),"CI",list(map(float,limits)),"Wald P",joint.pvalues[key])

def main() -> None:
    if not __debug__: raise RuntimeError("Assertions require normal Python mode")
    print("=" * 82)
    print("STANDALONE REPLICATION (v1.1.4): bHLH TCF4 Vascular-Stromal Program in TNBC")
    print("=" * 82)
    pt = pd.read_csv(DATA_CSV)
    pt["ResearchID"] = pt["ResearchID"].astype(str)
    ann = pd.read_csv(PLAT_RANK_CSV)
    ann["ResearchID"] = ann["ResearchID"].astype(str)
    pt = pt.merge(ann[["ResearchID", "platform", "Niche_SS_Rank_SharedGenes"]], on="ResearchID", how="left", validate="one_to_one")
    print(f"Loaded {DATA_CSV.name}: n = {len(pt)} HER2- patients ({int(pt['is_TNBC'].sum())} TNBC)\n")

    prim_all = pt[(pt["is_IO"] == 1) | (pt["is_Chemo_Ctrl"] == 1)].copy()
    prim_tnbc = prim_all[prim_all["is_TNBC"] == True].copy()
    parpi_tnbc = pt[(pt["cohort"] == "GSE194040") & (pt["is_TNBC"] == True) & ((pt["is_PARPi_Ctrl"] == 1) | (pt["is_Chemo_Ctrl"] == 1))].copy()
    tnbc_io = pt[(pt["is_TNBC"] == True) & (pt["is_IO"] == 1)].copy()

    # Original 11 assertions
    r_lead = fit_interaction(prim_tnbc, "TCF4_Niche_z", "is_IO", ["is_Durva"])
    r_mki = fit_interaction(prim_tnbc, "TCF4_Niche_z", "is_IO", ["is_Durva", "MKI67_z"])
    r_mit = fit_interaction(prim_tnbc, "TCF4_Niche_z", "is_IO", ["is_Durva", "Mitotic_Score_z"])
    r_all5 = fit_interaction(prim_tnbc, "TCF4_Niche_z", "is_IO", ["is_Durva", "mp_bin", "CD274_z", "TIS18_z", "M2_TAM_z", "CD8_T_z"], firth=True)
    r_csf1 = fit_interaction(prim_tnbc, "Niche_noCSF1_z", "is_IO", ["is_Durva"])
    r_parpi = fit_interaction(parpi_tnbc, "TCF4_Niche_z", "is_PARPi_Ctrl", [])
    r_her2 = fit_interaction(prim_all, "TCF4_Niche_z", "is_IO", ["is_Durva", "hr"])
    r_tcf7 = fit_interaction(prim_all, "TCF7L2_z", "is_IO", ["is_Durva", "hr"])

    auc_niche = float(roc_auc_score(tnbc_io["non_pCR"], tnbc_io["TCF4_Niche_z"]))
    auc_tcf4 = float(roc_auc_score(tnbc_io["non_pCR"], tnbc_io["TCF4_z"]))
    auc_m2 = float(roc_auc_score(tnbc_io["non_pCR"], tnbc_io["M2_TAM_z"]))
    rho_50, p_50 = stats.spearmanr(tnbc_io["CD8_T_z"], tnbc_io["M2_TAM_z"])
    rho_152, p_152 = stats.spearmanr(prim_tnbc["CD8_T_z"], prim_tnbc["M2_TAM_z"])
    oof_tnbc = reproduce_fold_internal_oof(pt, "cv5_fold_TNBC_IO", cohort_stratified=True)
    oof_her2 = reproduce_fold_internal_oof(pt, "cv5_fold_HER2neg_IO", cohort_stratified=True)

    # New assertion 12: Keller symmetric Mitotic_Score x IO (TNBC n=152, Firth)
    d_keller = prim_tnbc.copy()
    d_keller["Mitotic_x_IO"] = d_keller["Mitotic_Score_z"] * d_keller["is_IO"]
    r_keller_mit = fit_interaction(d_keller, "TCF4_Niche_z", "is_IO", ["is_Durva", "Mitotic_Score_z", "Mitotic_x_IO"], firth=True)

    # New assertion 13: Single-platform GPL20078-only TNBC (n=123, Firth)
    prim_tnbc_gpl = prim_tnbc[prim_tnbc["platform"] == "GPL20078"].copy()
    r_gpl20078 = fit_interaction(prim_tnbc_gpl, "TCF4_Niche_z", "is_IO", ["is_Durva"], firth=True)

    # New assertion 14: Single-sample within-sample rank TNBC IO AUC (n=50) & Firth P_int (n=152)
    auc_ss_rank = float(roc_auc_score(tnbc_io["non_pCR"], tnbc_io["Niche_SS_Rank_SharedGenes"]))
    d_ss = prim_tnbc.copy()
    d_ss["ss_10pct"] = d_ss["Niche_SS_Rank_SharedGenes"] * 10.0
    r_ss_rank = fit_interaction(d_ss, "ss_10pct", "is_IO", ["is_Durva"], firth=True)

    # New assertion 15: Table_S0 Part A vs Part B MP1/MP2 reconciliation == 0
    s0_chk = verify_table_s0_mp_reconciliation(pt)

    # New assertion 16: Table_S5 m=64 BH-FDR max error <= 1e-6
    m_s5, max_err_s5 = verify_table_s5_bh_fdr()

    print(f" 1. Lead Primary TNBC Niche x IO (n={r_lead['n']}):      OR_int = {r_lead['OR_int']:.2f} [{r_lead['CI_lo']:.2f}-{r_lead['CI_hi']:.2f}], P = {r_lead['P_int']:.4f}")
    print(f" 2. TNBC + MKI67 Proliferation (n={r_mki['n']}):        OR_int = {r_mki['OR_int']:.2f} [{r_mki['CI_lo']:.2f}-{r_mki['CI_hi']:.2f}], P = {r_mki['P_int']:.4f}")
    print(f" 3. TNBC + Mitotic_Score (n={r_mit['n']}):              OR_int = {r_mit['OR_int']:.2f} [{r_mit['CI_lo']:.2f}-{r_mit['CI_hi']:.2f}], P = {r_mit['P_int']:.4f}")
    print(f" 4. TNBC + All 5 Benchmarks (EPV=5.7):        Firth OR_int = {r_all5['Firth_OR']:.2f} [{r_all5['Firth_CI_lo']:.2f}-{r_all5['Firth_CI_hi']:.2f}], PLRT P = {r_all5['Firth_PLRT_P']:.4f}")
    print(f" 5. TNBC CSF1-Ablated 5-Gene (n={r_csf1['n']}):         OR_int = {r_csf1['OR_int']:.2f} [{r_csf1['CI_lo']:.2f}-{r_csf1['CI_hi']:.2f}], P = {r_csf1['P_int']:.4f}")
    print(f" 6. TNBC PARPi + Platinum Ctrl (n={r_parpi['n']}):       OR_int = {r_parpi['OR_int']:.2f} [{r_parpi['CI_lo']:.2f}-{r_parpi['CI_hi']:.2f}], P = {r_parpi['P_int']:.4f}")
    print(f" 7. All HER2- Niche x IO (n={r_her2['n']}):             OR_int = {r_her2['OR_int']:.2f} [{r_her2['CI_lo']:.2f}-{r_her2['CI_hi']:.2f}], P = {r_her2['P_int']:.4f}")
    print(f" 8. All HER2- TCF7L2 x IO (n={r_tcf7['n']}):            OR_int = {r_tcf7['OR_int']:.2f} [{r_tcf7['CI_lo']:.2f}-{r_tcf7['CI_hi']:.2f}], P = {r_tcf7['P_int']:.4f}")
    print(f" 9. Apparent TNBC IO AUCs (n=50):             Niche = {auc_niche:.3f} | TCF4 = {auc_tcf4:.3f} | M2_TAM = {auc_m2:.3f}")
    print(f"10. Fold-Internal 5-Fold OOF-CV (Niche):      TNBC (n=50) = {oof_tnbc:.4f} | All HER2- (n=140) = {oof_her2:.4f}")
    print(f"11. Bulk M2-CD8 Spearman rho:                 TNBC IO (n=50) = {rho_50:+.3f} (P={p_50:.4f}) | Primary (n=152) = {rho_152:+.3f} (P={p_152:.2e})")
    print(f"12. Keller Mitotic_Score x IO (TNBC n={r_keller_mit['n']}):   Firth OR_int = {r_keller_mit['Firth_OR']:.2f} [{r_keller_mit['Firth_CI_lo']:.2f}-{r_keller_mit['Firth_CI_hi']:.2f}], PLRT P = {r_keller_mit['Firth_PLRT_P']:.4f}")
    print(f"13. GPL20078-Only TNBC (n={r_gpl20078['n']}):               Firth OR_int = {r_gpl20078['Firth_OR']:.2f} [{r_gpl20078['Firth_CI_lo']:.2f}-{r_gpl20078['Firth_CI_hi']:.2f}], PLRT P = {r_gpl20078['Firth_PLRT_P']:.4f}")
    print(f"14. Single-Sample Rank TNBC (n=50 / n=152):   IO AUC = {auc_ss_rank:.3f} | Firth PLRT P_int = {r_ss_rank['Firth_PLRT_P']:.4f}")
    print(f"15. Table_S0 Part A vs Part B MP1/MP2:        GSE194040={s0_chk['gse194040_partA_mp1']}/{s0_chk['gse194040_partA_mp2']}, GSE173839={s0_chk['gse173839_partA_mp1']}/{s0_chk['gse173839_partA_mp2']}, Total={s0_chk['total_mp1']}/{s0_chk['total_mp2']}, Diff={s0_chk['total_diff']}")
    print(f"16. Table_S5 Extended m={m_s5} BH-FDR Check:    max |q_recomp - q_stored| = {max_err_s5:.2e}")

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
    assert round(r_keller_mit["Firth_OR"], 2) == 4.36 and round(r_keller_mit["Firth_PLRT_P"], 4) == 0.0020
    assert round(r_gpl20078["Firth_OR"], 2) == 3.59 and round(r_gpl20078["Firth_PLRT_P"], 4) == 0.0036
    assert round(auc_ss_rank, 3) == 0.761 and round(r_ss_rank["Firth_PLRT_P"], 4) == 0.0006
    assert s0_chk["total_diff"] == 0
    audit_sensitivity()
    assert m_s5 == 64 and max_err_s5 <= 1e-6

    print("\n[18/18 replication checks passed within specified tolerances — ALL PASS]")


if __name__ == "__main__":
    main()
