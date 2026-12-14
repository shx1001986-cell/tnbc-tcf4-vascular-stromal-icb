#!/usr/bin/env python3
"""
Module 2.1: TP53 Interaction & Survival Audit (METABRIC & TCGA-BRCA).

Strictly adheres to Scientific Red Lines:
  - Red Line 1: Explicitly labels TCF4 (bHLH/E2-2, Entrez 6925) and keeps TCF7L2 (Wnt, 6934) separate.
  - Red Line 4: NEVER uses surv_cutpoint p-hacking. Always outputs:
      (1) Full-breast-cancer Cox interaction model: OS ~ Gene_z + TP53_mut + Gene_z:TP53_mut
      (2) All-BRCA TP53-WT vs TP53-Mut stratified continuous Cox
      (3) TNBC/Basal continuous Cox (per 1-SD)
      (4) TNBC/Basal median-split Kaplan-Meier & Cox (HR, 95% CI, log-rank P)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "figures"

PRIMARY_GENES = [
    ("USP10", "USP10"),
    ("TCF4", "TCF4 (bHLH/E2-2)"),
    ("TRIM65", "TRIM65"),
]
ALL_AUDIT_GENES = PRIMARY_GENES + [("TCF7L2", "TCF7L2 (Wnt ctrl)")]


def fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "NA"
    if p < 1e-4:
        return f"{p:.2e}"
    if p < 0.001:
        return f"{p:.4f}"
    return f"{p:.3f}"


def fit_cox_interaction(
    df: pd.DataFrame, gene: str, time_col: str, event_col: str
) -> Dict[str, object]:
    """Fit full-cohort Cox model: Surv(time, event) ~ Gene_z + TP53_mut + Gene_z:TP53_mut."""
    sub = df[[gene, "TP53_mut", time_col, event_col]].dropna().copy()
    sub = sub[sub[time_col] > 0]
    if len(sub) < 30 or sub[event_col].sum() < 10 or sub["TP53_mut"].nunique() < 2:
        return {"n": len(sub), "events": int(sub[event_col].sum()) if len(sub) else 0, "ok": False}

    sd = float(sub[gene].std(ddof=0))
    if sd <= 1e-9:
        return {"n": len(sub), "events": int(sub[event_col].sum()), "ok": False}

    sub["Gene_z"] = (sub[gene] - sub[gene].mean()) / sd
    sub["TP53_mut"] = sub["TP53_mut"].astype(float)
    sub["Gene_x_TP53"] = sub["Gene_z"] * sub["TP53_mut"]

    cph = CoxPHFitter()
    cph.fit(
        sub[["Gene_z", "TP53_mut", "Gene_x_TP53", time_col, event_col]],
        duration_col=time_col,
        event_col=event_col,
    )
    s = cph.summary

    def _extract(term: str) -> Tuple[float, float, float, float]:
        return (
            float(s.loc[term, "exp(coef)"]),
            float(s.loc[term, "exp(coef) lower 95%"]),
            float(s.loc[term, "exp(coef) upper 95%"]),
            float(s.loc[term, "p"]),
        )

    hr_g, lo_g, hi_g, p_g = _extract("Gene_z")
    hr_tp, lo_tp, hi_tp, p_tp = _extract("TP53_mut")
    hr_int, lo_int, hi_int, p_int = _extract("Gene_x_TP53")

    return {
        "ok": True,
        "n": int(len(sub)),
        "events": int(sub[event_col].sum()),
        "n_tp53_wt": int((sub["TP53_mut"] == 0).sum()),
        "n_tp53_mut": int((sub["TP53_mut"] == 1).sum()),
        "HR_gene_in_WT": hr_g,
        "HR_gene_in_WT_lo": lo_g,
        "HR_gene_in_WT_hi": hi_g,
        "P_gene_in_WT": p_g,
        "HR_TP53_mut": hr_tp,
        "P_TP53_mut": p_tp,
        "HR_interaction": hr_int,
        "HR_interaction_lo": lo_int,
        "HR_interaction_hi": hi_int,
        "P_interaction": p_int,
    }


def fit_cox_univariate(
    df: pd.DataFrame, gene: str, time_col: str, event_col: str
) -> Dict[str, object]:
    """Fit continuous (1-SD z-score) AND median-split Cox + log-rank KM in a given stratum."""
    sub = df[[gene, time_col, event_col]].dropna().copy()
    sub = sub[sub[time_col] > 0]
    n = len(sub)
    events = int(sub[event_col].sum()) if n else 0
    if n < 15 or events < 5:
        return {
            "ok": False,
            "n": n,
            "events": events,
            "cont_HR": np.nan,
            "cont_CI_lo": np.nan,
            "cont_CI_hi": np.nan,
            "cont_P": np.nan,
            "med_HR": np.nan,
            "med_CI_lo": np.nan,
            "med_CI_hi": np.nan,
            "med_cox_P": np.nan,
            "logrank_P": np.nan,
            "median_cutoff": np.nan,
        }

    sd = float(sub[gene].std(ddof=0))
    sub["Gene_z"] = (sub[gene] - sub[gene].mean()) / (sd if sd > 1e-9 else 1.0)
    med = float(sub[gene].median())
    sub["High"] = (sub[gene] >= med).astype(float)
    # Handle ties at median gracefully
    if sub["High"].nunique() < 2:
        sub["High"] = (sub[gene] > med).astype(float)

    cph_cont = CoxPHFitter()
    cph_cont.fit(sub[["Gene_z", time_col, event_col]], duration_col=time_col, event_col=event_col)
    sc = cph_cont.summary.loc["Gene_z"]

    cph_med = CoxPHFitter()
    cph_med.fit(sub[["High", time_col, event_col]], duration_col=time_col, event_col=event_col)
    sm = cph_med.summary.loc["High"]

    hi = sub[sub["High"] == 1]
    lo = sub[sub["High"] == 0]
    lr = logrank_test(hi[time_col], lo[time_col], event_observed_A=hi[event_col], event_observed_B=lo[event_col])

    return {
        "ok": True,
        "n": int(n),
        "events": int(events),
        "n_high": int(len(hi)),
        "n_low": int(len(lo)),
        "median_cutoff": round(med, 4),
        "cont_HR": float(sc["exp(coef)"]),
        "cont_CI_lo": float(sc["exp(coef) lower 95%"]),
        "cont_CI_hi": float(sc["exp(coef) upper 95%"]),
        "cont_P": float(sc["p"]),
        "med_HR": float(sm["exp(coef)"]),
        "med_CI_lo": float(sm["exp(coef) lower 95%"]),
        "med_CI_hi": float(sm["exp(coef) upper 95%"]),
        "med_cox_P": float(sm["p"]),
        "logrank_P": float(lr.p_value),
    }


def run_cohort_survival(
    df: pd.DataFrame, cohort_name: str, tnbc_label: str, endpoints: List[Tuple[str, str, str]]
) -> Tuple[List[Dict], List[Dict]]:
    inter_rows = []
    strata_rows = []

    strata_defs = [
        ("All_BRCA", df),
        ("All_BRCA_TP53_WT", df[df["TP53_mut"] == 0]),
        ("All_BRCA_TP53_Mut", df[df["TP53_mut"] == 1]),
        (tnbc_label, df[df["is_TNBC"] == True]),
        (f"{tnbc_label}_TP53_WT", df[(df["is_TNBC"] == True) & (df["TP53_mut"] == 0)]),
        (f"{tnbc_label}_TP53_Mut", df[(df["is_TNBC"] == True) & (df["TP53_mut"] == 1)]),
    ]

    for ep_name, t_col, e_col in endpoints:
        if t_col not in df.columns or e_col not in df.columns:
            continue
        for gene, gene_label in ALL_AUDIT_GENES:
            if gene not in df.columns:
                continue
            # 1. Full BRCA Gene x TP53 interaction
            res_int = fit_cox_interaction(df, gene, t_col, e_col)
            res_int.update(
                {
                    "cohort": cohort_name,
                    "endpoint": ep_name,
                    "gene": gene,
                    "gene_label": gene_label,
                }
            )
            inter_rows.append(res_int)

            # 2. Stratified continuous + median-split KM/Cox
            for st_name, st_df in strata_defs:
                res_st = fit_cox_univariate(st_df, gene, t_col, e_col)
                res_st.update(
                    {
                        "cohort": cohort_name,
                        "endpoint": ep_name,
                        "stratum": st_name,
                        "gene": gene,
                        "gene_label": gene_label,
                    }
                )
                strata_rows.append(res_st)

    return inter_rows, strata_rows


def plot_fig1_survival(
    metabric: pd.DataFrame,
    tcga: pd.DataFrame,
    inter_df: pd.DataFrame,
    strata_df: pd.DataFrame,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig = plt.figure(figsize=(17.6, 14.0))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.30, 1.0, 1.0], hspace=0.42, wspace=0.28)

    # --- Row 1: Two spacious forest plots (METABRIC OS & TCGA-BRCA OS) ---
    gs_top = gs[0, :].subgridspec(1, 2, wspace=0.46)
    cohort_specs = [
        ("METABRIC", "TNBC", "A. METABRIC OS: TP53 Interaction & Stratified Cox HR (per 1-SD)"),
        ("TCGA-BRCA", "Basal_TNBC", "B. TCGA-BRCA OS: TP53 Interaction & Stratified Cox HR (per 1-SD)"),
    ]

    for col_i, (cname, tnbc_st, title) in enumerate(cohort_specs):
        ax = fig.add_subplot(gs_top[0, col_i])
        y_positions = []
        y_labels = []
        y_curr = 0.0
        stratum_order = [
            ("All_BRCA_TP53_WT", "All TP53-WT", "#2980b9", "o"),
            ("All_BRCA_TP53_Mut", "All TP53-Mut", "#c0392b", "s"),
            (tnbc_st, "TNBC (All)" if tnbc_st == "TNBC" else "Basal/TNBC", "#27ae60", "D"),
        ]

        gene_headers_y = []
        for g_idx, (gene, glabel) in enumerate(PRIMARY_GENES):
            int_row = inter_df[
                (inter_df["cohort"] == cname)
                & (inter_df["endpoint"] == "OS")
                & (inter_df["gene"] == gene)
            ].iloc[0]
            p_int = int_row["P_interaction"]
            hr_int = int_row["HR_interaction"]

            block_ys = []
            for st_key, st_disp, color, marker in stratum_order:
                r = strata_df[
                    (strata_df["cohort"] == cname)
                    & (strata_df["endpoint"] == "OS")
                    & (strata_df["gene"] == gene)
                    & (strata_df["stratum"] == st_key)
                ].iloc[0]
                hr = r["cont_HR"]
                lo = r["cont_CI_lo"]
                hi = r["cont_CI_hi"]
                pval = r["cont_P"]
                n_val = int(r["n"])

                if np.isfinite(hr):
                    ax.errorbar(
                        hr,
                        y_curr,
                        xerr=[[max(0.0, hr - lo)], [max(0.0, hi - hr)]],
                        fmt=marker,
                        color=color,
                        markersize=6.5,
                        capsize=3.5,
                        linewidth=1.6,
                        zorder=4,
                    )
                    txt = f"HR={hr:.2f} [{lo:.2f}-{hi:.2f}], P={fmt_p(pval)} (n={n_val})"
                    ax.text(
                        2.18,
                        y_curr,
                        txt,
                        va="center",
                        ha="left",
                        fontsize=7.9,
                        color="#222222",
                    )
                y_positions.append(y_curr)
                y_labels.append(f"{glabel} | {st_disp}")
                block_ys.append(y_curr)
                y_curr += 1.0

            gene_headers_y.append((float(np.mean(block_ys)), glabel, hr_int, p_int))
            if g_idx < len(PRIMARY_GENES) - 1:
                ax.axhline(y_curr - 0.35, color="#dddddd", linestyle="-", linewidth=0.9)
                y_curr += 0.45

        ax.axvline(1.0, color="#444444", linestyle="--", linewidth=1.1, zorder=2)
        ax.set_yticks(y_positions)
        ax.set_yticklabels(y_labels, fontsize=8.3)
        ax.invert_yaxis()
        ax.set_xlim(0.38, 4.95)
        ax.set_xticks([0.5, 1.0, 1.5, 2.0])
        ax.set_xlabel("Hazard Ratio per 1-SD Expression (95% CI)", fontweight="bold")
        ax.set_title(title, fontweight="bold", pad=10, fontsize=10.0)
        ax.grid(axis="x", linestyle=":", alpha=0.45)

        # Dedicated Interaction P badge safely in the far-right column (no overlap with CI bars)
        for ym, glabel, hr_int, p_int in gene_headers_y:
            sig = np.isfinite(p_int) and p_int < 0.05
            sig_col = "#c0392b" if sig else "#555555"
            ax.text(
                4.22,
                ym,
                f"Int. P\n{fmt_p(p_int)}",
                va="center",
                ha="center",
                fontsize=7.9,
                fontweight="bold" if sig else "normal",
                color=sig_col,
                bbox=dict(boxstyle="round,pad=0.25", fc="#fdf2f2" if sig else "#f8f9fa", ec=sig_col, lw=0.8),
            )

    # --- Rows 2 & 3: Median-Split KM curves in METABRIC TNBC (Row 2) and TCGA-BRCA Basal/TNBC (Row 3) ---
    km_rows = [
        (1, metabric[metabric["is_TNBC"] == True], "METABRIC", "TNBC", "METABRIC TNBC (ER-/PR-/HER2-)"),
        (2, tcga[tcga["is_TNBC"] == True], "TCGA-BRCA", "Basal_TNBC", "TCGA-BRCA Basal/TNBC"),
    ]
    panel_letters = [["C", "D", "E"], ["F", "G", "H"]]

    for r_idx, (grid_row, sub_df, cname, st_key, cohort_disp) in enumerate(km_rows):
        for g_idx, (gene, glabel) in enumerate(PRIMARY_GENES):
            ax = fig.add_subplot(gs[grid_row, g_idx])
            d = sub_df[[gene, "OS_MONTHS", "OS_EVENT"]].dropna().copy()
            d = d[d["OS_MONTHS"] > 0]
            med = float(d[gene].median())
            d["High"] = d[gene] >= med

            hi = d[d["High"]]
            lo = d[~d["High"]]

            km_hi = KaplanMeierFitter()
            km_lo = KaplanMeierFitter()
            km_hi.fit(hi["OS_MONTHS"], hi["OS_EVENT"], label=f"High (>=med, n={len(hi)})")
            km_lo.fit(lo["OS_MONTHS"], lo["OS_EVENT"], label=f"Low (<med, n={len(lo)})")

            km_lo.plot_survival_function(ax=ax, ci_show=True, color="#2980b9", lw=2.0, ci_alpha=0.14)
            km_hi.plot_survival_function(ax=ax, ci_show=True, color="#c0392b", lw=2.0, ci_alpha=0.14)

            st_row = strata_df[
                (strata_df["cohort"] == cname)
                & (strata_df["endpoint"] == "OS")
                & (strata_df["gene"] == gene)
                & (strata_df["stratum"] == st_key)
            ].iloc[0]

            stats_txt = (
                f"Median HR = {st_row['med_HR']:.2f} ({st_row['med_CI_lo']:.2f}-{st_row['med_CI_hi']:.2f})\n"
                f"Log-rank P = {fmt_p(st_row['logrank_P'])}\n"
                f"Cont. Cox HR = {st_row['cont_HR']:.2f}, P = {fmt_p(st_row['cont_P'])}"
            )
            ax.text(
                0.03,
                0.05,
                stats_txt,
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=7.9,
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#bbbbbb", alpha=0.92),
            )
            ax.set_ylim(-0.02, 1.06)
            ax.set_xlabel("Overall Survival (Months)", fontweight="bold")
            ax.set_ylabel("Survival Probability" if g_idx == 0 else "", fontweight="bold")
            letter = panel_letters[r_idx][g_idx]
            ax.set_title(f"{letter}. {cohort_disp}: {glabel}", fontweight="bold", fontsize=9.8, pad=8)
            ax.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.9)
            ax.grid(True, linestyle=":", alpha=0.4)

    fig.suptitle(
        "Fig 1. TP53 Interaction Cox Audit & TNBC Median-Split / Continuous OS Survival (No surv_cutpoint P-hacking)",
        fontsize=12.5,
        fontweight="bold",
        y=0.992,
    )
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "Fig1_TP53_Interaction_Survival.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "Fig1_TP53_Interaction_Survival.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    metabric = pd.read_parquet(PROC_DIR / "brca_metabric.parquet")
    tcga = pd.read_parquet(PROC_DIR / "brca_tcga_pan_can_atlas_2018.parquet")

    inter_m, strata_m = run_cohort_survival(
        metabric,
        cohort_name="METABRIC",
        tnbc_label="TNBC",
        endpoints=[("OS", "OS_MONTHS", "OS_EVENT"), ("RFS", "RFS_MONTHS", "RFS_EVENT")],
    )
    inter_t, strata_t = run_cohort_survival(
        tcga,
        cohort_name="TCGA-BRCA",
        tnbc_label="Basal_TNBC",
        endpoints=[("OS", "OS_MONTHS", "OS_EVENT"), ("PFS", "PFS_MONTHS", "PFS_EVENT")],
    )

    inter_df = pd.DataFrame(inter_m + inter_t)
    strata_df = pd.DataFrame(strata_m + strata_t)

    inter_df.to_csv(PROC_DIR / "survival_interaction_audit.csv", index=False)
    strata_df.to_csv(PROC_DIR / "survival_tnbc_audit.csv", index=False)

    print("\n=== Full Breast Cancer OS ~ Gene_z + TP53_mut + Gene_z:TP53_mut (Interaction Audit) ===")
    os_int = inter_df[inter_df["endpoint"] == "OS"][
        ["cohort", "gene_label", "n", "events", "HR_gene_in_WT", "P_gene_in_WT", "HR_interaction", "P_interaction"]
    ]
    print(os_int.to_string(index=False))

    print("\n=== TNBC / Basal OS Continuous & Median-Split Survival Audit ===")
    os_tnbc = strata_df[
        (strata_df["endpoint"] == "OS") & (strata_df["stratum"].isin(["TNBC", "Basal_TNBC"]))
    ][
        [
            "cohort",
            "stratum",
            "gene_label",
            "n",
            "events",
            "cont_HR",
            "cont_CI_lo",
            "cont_CI_hi",
            "cont_P",
            "med_HR",
            "logrank_P",
        ]
    ]
    print(os_tnbc.to_string(index=False))

    plot_fig1_survival(metabric, tcga, inter_df, strata_df)
    print(f"\nSaved Fig1_TP53_Interaction_Survival.png/.pdf to {FIG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
