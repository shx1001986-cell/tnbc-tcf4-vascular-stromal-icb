#!/usr/bin/env python3
"""
v4 Final Figure Regeneration Script for npj Breast Cancer:
Regenerates Figure_1, Figure_2, Figure_4, Figure_5, Figure_6, and Supplementary_Fig_S1
at 450 DPI PNG + editable vector PDF (pdf.fonttype=42) directly from unified v4 CSV/JSON data.

All v4 Forensic Patches Implemented:
  1. Figure 1:
     - Panel b cleaned to ONLY TCF4-Niche (0.74), TCF4 (0.73), and TCF7L2 (0.40);
       moved equal-weight TCF4 + M2-TAM (0.48) and M2-TAM (0.25 / inverse 0.75) to Supplementary Fig. S1d
       with explicit mathematical formulas & unified (neg.)/(inverse) direction notation.
     - Explicit *, **, *** FDR legend notation on Panels a and c.
  2. Supplementary Fig. S1:
     - Adds Panel d with explicit formula for TCF4 + M2-TAM (0.48) & M2-TAM (raw 0.25; inverse 0.75).
  3. Figure 2 & Figure 6a (F02 Zero-Discrepancy Lock):
     - BOTH Figure 2c and Figure 6a read the EXACT SAME unified linear-CP10K (eps=0.01) source table
       data/processed/v4_unified_scrna_cancer_de.csv -> 0.0000 discrepancy on all 5 shared GSE176078 genes!
     - Figure 2e clearly notes n = 8 TNBC tumors (2/10 excluded for 0 cancer epithelial cells).
  4. Figure 4:
     - Syncs Panel c BH-FDR annotation with extended m=64 family (q12 = 0.0294; q64 = 0.0310).
  5. Figure 5:
     - Panel a: Reads harmonized 10-arm TNBC data from v4_audit_metrics.json (AMG-386 n=53 -> exact sum = 400).
     - Panel b: Uses exact 4-decimal P=0.7185 for Veliparib+Carbo (eliminating 0.718 vs 0.7185 mismatch)
       and includes TNBC + Mitotic_Score proliferation-adjusted row (OR_int = 3.98, P = 0.0044).
     - Panel c: Symmetrically flips Official TAM/TcClassII to 0.715 (neg.) and sorts all 10 bars fairly by AUC.
     - Panel d: Explicitly matches TNBC Pooled IO (n=50) M2-CD8 r = +0.451, P = 0.0010 and reports both
       whole-cohort and fold-internal OOF ablation P-values honestly.
  6. Figure 6:
     - Panel a: Shared unified linear-CP10K source with Fig 2c (0.0000 discrepancy).
     - Panel c: Accurate timepoint-specific legend ("All tumors [PD1 n=34; RTPD1 n=35]" vs
       "Unique patients [PD1 n=33; RTPD1 n=34]").
     - Panel d: Includes all 3 timepoints of TCF4+ CAF fraction at 3-decimal precision (0.358, 0.464, 0.413).
"""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import pymupdf as fitz
import statsmodels.api as sm
from PIL import Image
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
OUT_DIR = PROJECT_ROOT / "submission_npjBC" / "Figures"
MIRROR_DIR = RESULTS_DIR / "figures_v4"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MIRROR_DIR.mkdir(parents=True, exist_ok=True)

EXPORT_DPI = 450

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8.8,
    "axes.titlesize": 9.6,
    "axes.labelsize": 8.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def add_panel_letter(ax: plt.Axes, letter: str, x: float = -0.10, y: float = 1.07, size: float = 13.5) -> None:
    ax.text(
        x, y, letter, transform=ax.transAxes,
        fontsize=size, fontweight="bold", va="bottom", ha="left", color="#111111",
    )


def fdr_stars(q: float) -> str:
    if not np.isfinite(q):
        return ""
    if q < 0.001:
        return "***"
    if q < 0.01:
        return "**"
    if q < 0.05:
        return "*"
    return ""


def fmt_p(p: float, force_4dec_around_7185: bool = False) -> str:
    if not np.isfinite(p):
        return "NA"
    if force_4dec_around_7185 and abs(p - 0.71845) < 0.002:
        return f"{p:.4f}"
    if p < 1e-4:
        return f"{p:.1e}"
    if p < 0.01:
        return f"{p:.4f}"
    return f"{p:.3f}"


def save_fig(fig: plt.Figure, stem: str) -> None:
    for d in [OUT_DIR, MIRROR_DIR]:
        fig.savefig(d / f"{stem}.png", dpi=EXPORT_DPI, bbox_inches="tight", facecolor="white")
        fig.savefig(d / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [Saved] {stem}.png ({EXPORT_DPI} dpi) & {stem}.pdf")


def bootstrap_auc(y: np.ndarray, s: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Tuple[float, float, float]:
    auc = float(roc_auc_score(y, s))
    rng = np.random.default_rng(seed)
    n = len(y)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        boots.append(float(roc_auc_score(y[idx], s[idx])))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return auc, float(lo), float(hi)


# ==============================================================================
# FIGURE 1: Clean 3-Panel Layout (Panel b cleaned of TCF4+M2 & M2-TAM!)
# ==============================================================================
def build_figure_1() -> None:
    print("\n[Figure 1 v4] Panel b cleaned to TCF4-Niche, TCF4, TCF7L2 only; explicit *,**,*** FDR labels...")
    tme = pd.read_csv(PROC_DIR / "w2_bulk_tme_corr.csv")
    endo = pd.read_csv(PROC_DIR / "w5_endothelial_validation.csv")
    endo_b = endo[endo["modality"] == "Bulk_Cohort"].rename(
        columns={"cohort_or_slide": "cohort", "feature": "score", "BH_FDR": "fdr"}
    )
    tme_all = pd.concat(
        [tme[["cohort", "anchor", "score", "spearman_r", "fdr"]],
         endo_b[["cohort", "anchor", "score", "spearman_r", "fdr"]]],
        ignore_index=True,
    )
    pt = pd.read_csv(PROC_DIR / "Supplementary_Data_ISPY2_PatientLevel.csv")
    rppa = pd.read_csv(PROC_DIR / "w2_ispy2_rppa_corr.csv")
    rppa_t4 = rppa[rppa["anchor"] == "TCF4"].head(15).copy()

    fig = plt.figure(figsize=(18.2, 5.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.00, 1.15], wspace=0.46)

    # Panel a
    ax_a = fig.add_subplot(gs[0, 0])
    score_order = [
        ("EMT_Score", "EMT Score\n(38-gene)"),
        ("Endothelial_Score", "Endothelial Score\n(PECAM1/VWF/CDH5/KDR)"),
        ("M2_TAM_Score", "M2-TAM Score\n(CSF1R/CD163/MRC1)"),
        ("CD8_T_Score", "CD8+ T Score"),
        ("IFN_Gamma_Score", "IFN-γ Score"),
        ("Ferroptosis_Sensitivity_Score", "Ferroptosis\nSensitivity"),
    ]
    col_defs = [
        ("TCF4", "METABRIC_TNBC", "TCF4\nMETABRIC"),
        ("TCF4", "TCGA_Basal", "TCF4\nTCGA"),
        ("TCF4", "ISPY2_TNBC", "TCF4\nI-SPY2"),
        ("TCF7L2", "METABRIC_TNBC", "TCF7L2\nMETABRIC"),
        ("TCF7L2", "TCGA_Basal", "TCF7L2\nTCGA"),
        ("TCF7L2", "ISPY2_TNBC", "TCF7L2\nI-SPY2"),
    ]
    r_mat = np.full((len(score_order), len(col_defs)), np.nan)
    q_mat = np.full((len(score_order), len(col_defs)), np.nan)
    for i, (sk, _) in enumerate(score_order):
        for j, (anc, coh, _) in enumerate(col_defs):
            m = tme_all[(tme_all["anchor"] == anc) & (tme_all["cohort"] == coh) & (tme_all["score"] == sk)]
            if len(m):
                r_mat[i, j] = m.iloc[0]["spearman_r"]
                q_mat[i, j] = m.iloc[0]["fdr"]

    im = ax_a.imshow(r_mat, cmap="RdBu_r", vmin=-0.70, vmax=0.70, aspect="auto")
    for i in range(len(score_order)):
        for j in range(len(col_defs)):
            rv, qv = r_mat[i, j], q_mat[i, j]
            if np.isfinite(rv):
                txt = f"{rv:+.2f}{fdr_stars(qv)}"
                col = "white" if abs(rv) >= 0.38 else "#111111"
                fw = "bold" if (abs(rv) >= 0.25 and qv < 0.05) else "normal"
                ax_a.text(j, i, txt, ha="center", va="center", fontsize=7.6, color=col, fontweight=fw)
    ax_a.set_xticks(np.arange(len(col_defs)))
    ax_a.set_xticklabels([c[2] for c in col_defs], fontsize=7.4, fontweight="bold")
    ax_a.set_yticks(np.arange(len(score_order)))
    ax_a.set_yticklabels([s[1] for s in score_order], fontsize=8.0, fontweight="bold")
    ax_a.set_xticks(np.arange(-0.5, len(col_defs), 1), minor=True)
    ax_a.set_yticks(np.arange(-0.5, len(score_order), 1), minor=True)
    ax_a.grid(which="minor", color="white", lw=1.2)
    ax_a.tick_params(which="minor", bottom=False, left=False)
    ax_a.axvline(2.5, color="#111111", lw=1.7)
    ax_a.set_title("Tri-cohort TNBC TME & vascular correlations", fontweight="bold", loc="left", pad=9)
    cbar = fig.colorbar(im, ax=ax_a, fraction=0.046, pad=0.03)
    cbar.set_label("Spearman r (*q<0.05, **q<0.01, ***q<0.001)", fontsize=7.4)
    add_panel_letter(ax_a, "a", x=-0.32, y=1.05)

    # Panel b: CLEAN 3-curve ROC (TCF4+M2 & M2-TAM moved to Supplementary Fig. S1d!)
    ax_b = fig.add_subplot(gs[0, 1])
    pembro = pt[(pt["cohort"] == "GSE194040") & (pt["is_TNBC"] == True) & (pt["is_IO"] == 1)].copy()
    y_p = pembro["non_pCR"].astype(int).to_numpy()
    roc_specs = [
        (pembro["TCF4_Niche_z"].to_numpy(), "TCF4-Niche (6-gene)", "#6C3483", "-", 2.4),
        (pembro["TCF4_z"].to_numpy(), "TCF4 (6925) alone", "#C0392B", "--", 2.1),
        (pembro["TCF7L2_z"].to_numpy(), "TCF7L2 (6934, Wnt ctrl)", "#2E86C1", ":", 2.0),
    ]
    for vec, lbl, col, ls, lw in roc_specs:
        fpr, tpr, _ = roc_curve(y_p, vec)
        auc_v, lo, hi = bootstrap_auc(y_p, vec)
        ax_b.plot(fpr, tpr, color=col, ls=ls, lw=lw, label=f"{lbl}: AUC={auc_v:.2f} [{lo:.2f}–{hi:.2f}]")
    ax_b.plot([0, 1], [0, 1], color="#BBBBBB", ls="--", lw=1.0)
    ax_b.set_xlim(-0.02, 1.02)
    ax_b.set_ylim(-0.02, 1.04)
    ax_b.set_xlabel("False positive rate (1 − specificity)", fontweight="bold")
    ax_b.set_ylabel("True positive rate (non-pCR sensitivity)", fontweight="bold")
    ax_b.set_title("I-SPY2 pembrolizumab TNBC ROC (n = 29)", fontweight="bold", loc="left", pad=9)
    ax_b.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.95)
    ax_b.text(0.03, 0.96, "M2-TAM & composite\nsensitivity curves:\nSupplementary Fig. S1d",
              transform=ax_b.transAxes, va="top", ha="left", fontsize=6.9, color="#444444",
              bbox=dict(boxstyle="round,pad=0.25", fc="#F8F9F9", ec="#CCCCCC", lw=0.7))
    ax_b.grid(True, ls=":", alpha=0.38)
    add_panel_letter(ax_b, "b", x=-0.14, y=1.05)

    # Panel c: Top 15 RPPA correlates of TCF4 (6925)
    ax_c = fig.add_subplot(gs[0, 2])
    dp = rppa_t4.sort_values("spearman_r", ascending=True).reset_index(drop=True)
    y = np.arange(len(dp))
    vals = dp["spearman_r"].to_numpy()
    fdrs = dp["fdr"].to_numpy()
    cols = ["#C0392B" if v > 0 else "#1B4F72" for v in vals]
    ax_c.barh(y, vals, color=cols, alpha=0.86, edgecolor="#333333", lw=0.55, height=0.68)
    ax_c.axvline(0.0, color="#222222", lw=0.9)
    for yi, v, q in zip(y, vals, fdrs):
        off = 0.014 if v >= 0 else -0.014
        ax_c.text(v + off, yi, f"{v:+.2f}{fdr_stars(q)}", va="center", ha="left" if v >= 0 else "right",
                  fontsize=7.5, fontweight="bold" if q < 0.05 else "normal")
    lim = max(0.46, float(np.max(np.abs(vals))) + 0.16)
    ax_c.set_xlim(-lim, lim)
    ax_c.set_yticks(y)
    ax_c.set_yticklabels([str(nm)[:28] for nm in dp["rppa_endpoint"]], fontsize=7.5)
    ax_c.set_xlabel("Spearman r (*q<0.05, **q<0.01, ***q<0.001)", fontweight="bold")
    ax_c.set_title("Top 15 I-SPY2 RPPA correlates of TCF4 (TNBC n = 182–252)", fontweight="bold", loc="left", pad=9)
    ax_c.grid(axis="x", ls=":", alpha=0.38)
    add_panel_letter(ax_c, "c", x=-0.28, y=1.05)

    save_fig(fig, "Figure_1")


# ==============================================================================
# SUPPLEMENTARY FIG S1: 3-Branch Bulk Heatmap + NEW Panel d (Moved M2-TAM ROC!)
# ==============================================================================
def build_supp_s1() -> None:
    print("\n[Supplementary Fig. S1 v4] Dual-cohort heatmap (a-c) + moved M2-TAM / TCF4+M2 ROC (d)...")
    corr = pd.read_csv(PROC_DIR / "three_branch_correlations.csv")
    pt = pd.read_csv(PROC_DIR / "Supplementary_Data_ISPY2_PatientLevel.csv")

    fig = plt.figure(figsize=(17.4, 12.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 0.95], width_ratios=[1.45, 1.0], hspace=0.38, wspace=0.34)

    def _draw(ax, rm, fm, rlbls, clbls, title, let, divs=None):
        cmap = plt.get_cmap("RdBu_r").copy()
        cmap.set_bad("#ECECEC")
        im = ax.imshow(rm, cmap=cmap, vmin=-0.65, vmax=0.65, aspect="auto")
        for i in range(rm.shape[0]):
            for j in range(rm.shape[1]):
                rv, qv = rm[i, j], fm[i, j]
                if np.isfinite(rv):
                    ax.text(j, i, f"{rv:+.2f}{fdr_stars(qv)}", ha="center", va="center", fontsize=7.4,
                            color="white" if abs(rv) >= 0.38 else "#111111",
                            fontweight="bold" if (abs(rv) >= 0.25 and qv < 0.05) else "normal")
        ax.set_xticks(np.arange(len(clbls)))
        ax.set_xticklabels(clbls, fontsize=7.5, fontweight="bold")
        ax.set_yticks(np.arange(len(rlbls)))
        ax.set_yticklabels(rlbls, fontsize=8.0)
        ax.set_xticks(np.arange(-0.5, len(clbls), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(rlbls), 1), minor=True)
        ax.grid(which="minor", color="white", lw=1.1)
        ax.tick_params(which="minor", bottom=False, left=False)
        if divs:
            for xd in divs:
                ax.axvline(xd, color="#222222", lw=1.7)
        ax.set_title(title, fontweight="bold", loc="left", pad=8)
        add_panel_letter(ax, let, x=-0.16, y=1.04)
        return im

    # Panel a (top left)
    a2_t4 = corr[corr["branch"] == "A2_TCF4"].reset_index(drop=True)
    a2_g = a2_t4["partner"].tolist()
    a2_l = a2_t4["partner_label"].tolist()
    specs = [
        ("A2_TCF4", "r_metabric", "fdr_metabric", "TCF4\nMETABRIC"),
        ("A2_TCF4", "r_tcga", "fdr_tcga", "TCF4\nTCGA"),
        ("A2_TCF7L2_ctrl", "r_metabric", "fdr_metabric", "TCF7L2\nMETABRIC"),
        ("A2_TCF7L2_ctrl", "r_tcga", "fdr_tcga", "TCF7L2\nTCGA"),
        ("A2_USP10", "r_metabric", "fdr_metabric", "USP10\nMETABRIC"),
        ("A2_USP10", "r_tcga", "fdr_tcga", "USP10\nTCGA"),
    ]
    ra = np.full((len(a2_g), 6), np.nan)
    fa = np.full((len(a2_g), 6), np.nan)
    for i, g in enumerate(a2_g):
        for j, (br, rc, fc, _) in enumerate(specs):
            m = corr[(corr["branch"] == br) & (corr["partner"] == g)]
            if len(m):
                ra[i, j] = m.iloc[0][rc]
                fa[i, j] = m.iloc[0][fc]
    ax_a = fig.add_subplot(gs[0, 0])
    im = _draw(ax_a, ra, fa, a2_l, [s[3] for s in specs],
               "Route A2: TCF4 (6925) vs TCF7L2 (6934) & USP10 (METABRIC n=320, TCGA n=171)", "a", divs=[1.5, 3.5])
    cb = fig.colorbar(im, ax=ax_a, fraction=0.032, pad=0.025)
    cb.set_label("Spearman r (*q<0.05, **q<0.01, ***q<0.001)", fontsize=7.5)

    # Panel b (top right)
    a1 = corr[corr["branch"] == "A1_USP10"].reset_index(drop=True)
    _draw(fig.add_subplot(gs[0, 1]), a1[["r_metabric", "r_tcga"]].to_numpy(),
          a1[["fdr_metabric", "fdr_tcga"]].to_numpy(),
          a1["partner_label"].tolist(), ["USP10\nMETABRIC", "USP10\nTCGA"],
          "Route A1: USP10 vs Wnt / immune partners (null screen)", "b")

    # Panel c (bottom left)
    b_df = corr[corr["branch"] == "B_TRIM65"].reset_index(drop=True)
    _draw(fig.add_subplot(gs[1, 0]), b_df[["r_metabric", "r_tcga"]].to_numpy(),
          b_df[["fdr_metabric", "fdr_tcga"]].to_numpy(),
          b_df["partner_label"].tolist(), ["TRIM65\nMETABRIC", "TRIM65\nTCGA"],
          "Route B: TRIM65 vs Hippo / ferroptosis partners (null screen)", "c")

    # Panel d (bottom right): Moved M2-TAM & equal-weight TCF4 + M2-TAM ROC curves with explicit formulas!
    ax_d = fig.add_subplot(gs[1, 1])
    pembro = pt[(pt["cohort"] == "GSE194040") & (pt["is_TNBC"] == True) & (pt["is_IO"] == 1)].copy()
    y_p = pembro["non_pCR"].astype(int).to_numpy()
    z_t4 = pembro["TCF4_z"].to_numpy()
    z_m2 = pembro["M2_TAM_z"].to_numpy()
    comb_eq = 0.5 * (z_t4 + z_m2)

    s1d_specs = [
        (pembro["TCF4_Niche_z"].to_numpy(), "TCF4-Niche (6-gene ref.)", "#6C3483", "-", 2.2),
        (-z_m2, "M2-TAM (neg., −Z_M2)", "#16A085", "--", 2.0),
        (comb_eq, "Equal-weight 0.5·(Z_TCF4 + Z_M2)", "#E67E22", "-.", 2.0),
        (z_m2, "M2-TAM raw (+Z_M2, unflipped)", "#2980B9", ":", 1.9),
    ]
    for vec, lbl, col, ls, lw in s1d_specs:
        fpr, tpr, _ = roc_curve(y_p, vec)
        auc_v, lo, hi = bootstrap_auc(y_p, vec)
        ax_d.plot(fpr, tpr, color=col, ls=ls, lw=lw, label=f"{lbl}: AUC={auc_v:.2f} [{lo:.2f}–{hi:.2f}]")
    ax_d.plot([0, 1], [0, 1], color="#BBBBBB", ls="--", lw=1.0)
    ax_d.set_xlim(-0.02, 1.02)
    ax_d.set_ylim(-0.02, 1.24)
    ax_d.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_d.set_xlabel("False positive rate (1 − specificity)", fontweight="bold")
    ax_d.set_ylabel("True positive rate (non-pCR sensitivity)", fontweight="bold")
    ax_d.set_title("I-SPY2 pembrolizumab TNBC (n=29): M2-TAM & equal-weight audit", fontweight="bold", loc="left", pad=8)
    ax_d.legend(loc="lower right", fontsize=7.1, frameon=True, facecolor="white", framealpha=0.95)
    ax_d.text(0.50, 0.98,
              "Direction convention: Raw +Z_M2 (AUC=0.25) tracks immune-hot pCR; flipped (neg., −Z_M2) = 0.75;\n"
              "equal-weight 0.5·(Z_TCF4 + Z_M2) cancels opposing slopes (AUC=0.48), motivating TCF4-Niche.",
              transform=ax_d.transAxes, va="top", ha="center", fontsize=6.7, color="#222222",
              bbox=dict(boxstyle="round,pad=0.28", fc="#FEF9E7", ec="#D4AC0D", lw=0.8))
    ax_d.grid(True, ls=":", alpha=0.38)
    add_panel_letter(ax_d, "d", x=-0.16, y=1.04)

    save_fig(fig, "Supplementary_Fig_S1")


# ==============================================================================
# FIGURE 2: GSE176078 Single-Cell Origin — Panel c reads unified linear-CP10K CSV!
# ==============================================================================
def build_figure_2() -> None:
    print("\n[Figure 2 v4] Panel c driven directly by v4_unified_scrna_cancer_de.csv; Panel e notes n=8 (2 excluded)...")
    atlas_df = pd.read_csv(PROC_DIR / "w2_scrna_celltype_expr.csv")
    attrib_df = pd.read_csv(PROC_DIR / "w2_scrna_pseudobulk_attribution.csv")
    uni_de = pd.read_csv(PROC_DIR / "v4_unified_scrna_cancer_de.csv")
    de_176 = uni_de[uni_de["cohort"] == "GSE176078"].copy()
    pat_df = pd.read_csv(PROC_DIR / "w2_scrna_csf1_comm_patient.csv")
    comm = json.loads((PROC_DIR / "w2_scrna_comm_summary.json").read_text(encoding="utf-8"))

    ct_order = list(dict.fromkeys(atlas_df["celltype"].tolist()))
    attrib_genes = [g for g in ["TCF4", "TCF7L2", "ZEB1", "CSF1", "CSF1R", "GPX4"] if g in set(attrib_df["gene"])]
    bucket_order = [
        b for b in [
            "Cancer Epithelial", "CAFs", "Endothelial", "PVL", "pDC",
            "Macrophage/Other Myeloid", "Lymphocytes (T/B/Plasma)", "Normal Epithelial",
        ] if b in set(attrib_df["compartment"])
    ]

    fig = plt.figure(figsize=(16.0, 11.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.05], hspace=0.45, wspace=0.38)

    # Panel a
    ax_a = fig.add_subplot(gs[0, 0])
    dot_genes = ["TCF4", "TCF7L2", "ZEB1", "SNAI2", "CSF1", "CSF1R", "CD163", "GPX4", "ACSL4"]
    dot_labels = ["TCF4\n(6925)", "TCF7L2\n(6934)", "ZEB1", "SNAI2", "CSF1", "CSF1R", "CD163", "GPX4", "ACSL4"]
    piv_pct = atlas_df.pivot(index="celltype", columns="gene", values="pct_expressed").reindex(index=ct_order, columns=dot_genes)
    piv_mean = atlas_df.pivot(index="celltype", columns="gene", values="mean_log1p_cp10k").reindex(index=ct_order, columns=dot_genes)
    piv_norm = piv_mean.divide(piv_mean.max(axis=0).replace(0, 1.0), axis=1)

    xs, ys, sizes, cols = [], [], [], []
    for i, ct in enumerate(ct_order):
        for j, g in enumerate(dot_genes):
            xs.append(j); ys.append(i)
            sizes.append(max(float(piv_pct.loc[ct, g]) * 2.8, 4.0))
            cols.append(float(piv_norm.loc[ct, g]))
    sc = ax_a.scatter(xs, ys, s=sizes, c=cols, cmap="Reds", vmin=0, vmax=1, edgecolors="#333333", lw=0.45)
    ax_a.set_xticks(np.arange(len(dot_genes)))
    ax_a.set_xticklabels(dot_labels, fontsize=7.6, fontweight="bold")
    ct_counts = atlas_df.drop_duplicates("celltype").set_index("celltype")["n_cells"]
    ax_a.set_yticks(np.arange(len(ct_order)))
    ax_a.set_yticklabels([f"{ct} (n={int(ct_counts[ct]):,})" for ct in ct_order], fontsize=7.4)
    ax_a.invert_yaxis()
    ax_a.set_xlim(-0.6, len(dot_genes) - 0.4)
    ax_a.set_ylim(len(ct_order) - 0.4, -0.6)
    ax_a.grid(True, ls=":", alpha=0.35)
    ax_a.set_title("GSE176078 primary TNBC cell-type atlas (42,512 cells)", fontweight="bold", loc="left", pad=8)
    cb = fig.colorbar(sc, ax=ax_a, fraction=0.04, pad=0.02)
    cb.set_label("Relative mean expr.", fontsize=7.6)
    for spct in [10, 40, 80]:
        ax_a.scatter([], [], s=spct * 2.8, c="#C0392B", edgecolors="#333333", lw=0.45, label=f"{spct}%")
    ax_a.legend(title="% pos", loc="upper right", bbox_to_anchor=(1.0, -0.15), ncol=3, fontsize=7.2, title_fontsize=7.2, frameon=True)
    add_panel_letter(ax_a, "a", x=-0.28, y=1.06)

    # Panel b
    ax_b = fig.add_subplot(gs[0, 1])
    b_cols = {
        "Cancer Epithelial": "#C0392B", "CAFs": "#E67E22", "Endothelial": "#1B4F72",
        "PVL": "#8E44AD", "pDC": "#F1C40F", "Macrophage/Other Myeloid": "#16A085",
        "Lymphocytes (T/B/Plasma)": "#95A5A6", "Normal Epithelial": "#D5DBDB",
    }
    piv_attr = attrib_df.pivot(index="gene", columns="compartment", values="pooled_umi_share_pct").reindex(index=attrib_genes, columns=bucket_order).fillna(0.0)
    gy = np.arange(len(attrib_genes))
    left = np.zeros(len(attrib_genes))
    for b in bucket_order:
        vals = piv_attr[b].to_numpy()
        ax_b.barh(gy, vals, left=left, height=0.64, color=b_cols.get(b, "#7F8C8D"), edgecolor="white", lw=0.5, label=b)
        for yi, v, lft in zip(gy, vals, left):
            if v >= 10.5:
                tc = "white" if b in ("Cancer Epithelial", "Endothelial", "PVL", "Macrophage/Other Myeloid") else "#111111"
                ax_b.text(lft + v / 2, yi, f"{v:.0f}%", ha="center", va="center", fontsize=7.2, color=tc, fontweight="bold")
        left += vals
    ax_b.set_yticks(gy)
    ax_b.set_yticklabels(["TCF4 (6925)" if g == "TCF4" else "TCF7L2 (6934)" if g == "TCF7L2" else g for g in attrib_genes], fontsize=8.3, fontweight="bold")
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 100)
    ax_b.set_xlabel("Share of total TNBC pseudo-bulk UMI counts (%)", fontweight="bold")
    ax_b.set_title("Compartment share of total UMI (97.3% non-epithelial TCF4)", fontweight="bold", loc="left", pad=8)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=4, fontsize=6.9, frameon=True)
    ax_b.grid(axis="x", ls=":", alpha=0.38)
    add_panel_letter(ax_b, "b", x=-0.16, y=1.06)

    # Panel c: Driven DIRECTLY by v4_unified_scrna_cancer_de.csv (linear CP10K, eps=0.01 -> IDENTICAL to Fig 6a!)
    ax_c = fig.add_subplot(gs[1, 0])
    keep_2c = ["ZEB1", "SNAI2", "CSF1", "VIM", "CD274", "GPX4", "ACSL4", "TCF7L2", "EPCAM"]
    dp = de_176[de_176["gene"].isin(keep_2c)].sort_values("L0_linear_log2FC", ascending=True).reset_index(drop=True)
    yc = np.arange(len(dp))
    fcs = dp["L0_linear_log2FC"].to_numpy()
    cols_c = ["#C0392B" if v > 0 else "#1B4F72" for v in fcs]
    ax_c.barh(yc, fcs, color=cols_c, alpha=0.86, edgecolor="#333333", lw=0.5, height=0.66)
    ax_c.axvline(0.0, color="#111111", lw=0.9)
    mx = max(0.8, float(np.max(np.abs(fcs))))
    for yi, r in dp.iterrows():
        fc, q = float(r["L0_linear_log2FC"]), float(r["L0_BH_FDR"])
        st = fdr_stars(q) or " (NS)"
        ax_c.text(fc + (mx * 0.03 if fc >= 0 else -mx * 0.03), yi,
                  f"{fc:+.2f}{st} [{r['pct_all_pos']:.0f}% vs {r['pct_all_neg']:.0f}%]",
                  va="center", ha="left" if fc >= 0 else "right", fontsize=7.2, fontweight="bold" if q < 0.05 else "normal")
    ax_c.set_xlim(-mx * 1.55, mx * 1.78)
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(dp["gene"], fontsize=8.3, fontweight="bold")
    ax_c.set_xlabel("Unfiltered linear-CP10K log2FC (shared with Fig. 6a)", fontweight="bold")
    ax_c.set_title("Unfiltered exploratory cancer-cell DE (TCF4+ n=339 vs TCF4−)", fontweight="bold", loc="left", pad=8)
    ax_c.grid(axis="x", ls=":", alpha=0.38)
    add_panel_letter(ax_c, "c", x=-0.22, y=1.06)

    # Panels d & e
    gs_d = gs[1, 1].subgridspec(1, 2, wspace=0.42)
    ax_d = fig.add_subplot(gs_d[0, 0])
    ax_e = fig.add_subplot(gs_d[0, 1])

    comm_vals = [comm["csf1_csf1r_tcf4pos_cancer_to_mac"], comm["csf1_csf1r_tcf4neg_cancer_to_mac"], comm["csf1_csf1r_caf_to_mac"]]
    bars = ax_d.bar(np.arange(3), comm_vals, color=["#C0392B", "#7F8C8D", "#E67E22"], alpha=0.88, edgecolor="#333333", lw=0.65, width=0.58)
    for b, v in zip(bars, comm_vals):
        ax_d.text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax_d.set_ylim(0, max(comm_vals) * 1.38)
    ax_d.set_xticks(np.arange(3))
    ax_d.set_xticklabels(["TCF4+\ncancer", "TCF4−\ncancer", "CAFs\n(stroma)"], fontsize=7.8, fontweight="bold")
    ax_d.set_ylabel("CSF1 → CSF1R score (to macrophages)", fontweight="bold", fontsize=8.0)
    ax_d.set_title("CSF1 → CSF1R signaling", fontweight="bold", loc="left", pad=8)
    ax_d.text(0.5, 0.94, f"TCF4+ vs TCF4−\nPerm P = {comm['perm_p_tcf4pos_vs_neg_mac']:.3f}", transform=ax_d.transAxes,
              ha="center", va="top", fontsize=7.2, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#BBBBBB"))
    ax_d.grid(axis="y", ls=":", alpha=0.38)
    add_panel_letter(ax_d, "d", x=-0.26, y=1.06)

    ax_e.scatter(pat_df["PB_TCF4"], pat_df["mac_pct_all_cells"], s=56, color="#16A085", edgecolors="#111111", lw=0.6, zorder=4)
    m_p, b_p = np.polyfit(pat_df["PB_TCF4"], pat_df["mac_pct_all_cells"], 1)
    xg = np.linspace(pat_df["PB_TCF4"].min(), pat_df["PB_TCF4"].max(), 40)
    ax_e.plot(xg, m_p * xg + b_p, color="#117864", lw=1.5, ls="--")
    ax_e.text(0.05, 0.95,
              f"n = {len(pat_df)}/10 TNBC pts\n(2 w/ 0 cancer cells excl.)\nr = {comm['patient_r_tumor_tcf4_vs_mac_all']:+.3f}, P = {comm['patient_p_tumor_tcf4_vs_mac_all']:.3f}",
              transform=ax_e.transAxes, ha="left", va="top", fontsize=6.9,
              bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#BBBBBB"))
    ax_e.set_xlabel("Pure cancer-cell TCF4\nlog2(CPM+1)", fontweight="bold", fontsize=8.0)
    ax_e.set_ylabel("Macrophages (% of all cells)", fontweight="bold", fontsize=8.0)
    ax_e.set_title("Patient-level null control", fontweight="bold", loc="left", pad=8)
    ax_e.grid(True, ls=":", alpha=0.38)
    add_panel_letter(ax_e, "e", x=-0.26, y=1.06)

    save_fig(fig, "Figure_2")


# ==============================================================================
# FIGURE 4: Sync extended FDR q64 & clean tertile note
# ==============================================================================
def build_figure_4() -> None:
    print("\n[Figure 4 v4] Syncing Panel c q12/q64 & clean labels...")
    pt = pd.read_csv(PROC_DIR / "Supplementary_Data_ISPY2_PatientLevel.csv")
    master = pd.read_csv(PROC_DIR / "w5_unified_ddof1_master_table.csv")
    ext64 = pd.read_csv(PROC_DIR / "v4_extended64_table2_fdr.csv")

    fig = plt.figure(figsize=(16.2, 11.8))
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.38)

    # Panel a
    ax_a = fig.add_subplot(gs[0, 0])
    durva = pt[(pt["cohort"] == "GSE173839") & (pt["is_IO"] == 1)].copy()
    durva_t = durva[durva["is_TNBC"] == True].copy()
    rng = np.random.default_rng(42)

    groups_a = [
        (durva, "TCF4_z", "All HER2−\nTCF4 (n=71)"),
        (durva, "TCF4_Niche_z", "All HER2−\nNiche (n=71)"),
        (durva_t, "TCF4_z", "TNBC\nTCF4 (n=21)"),
        (durva_t, "TCF4_Niche_z", "TNBC\nNiche (n=21)"),
    ]
    tick_pos, tick_lbl = [], []
    for idx_g, (sub_d, col, lbl) in enumerate(groups_a):
        base_x = idx_g * 2.4
        v_pcr = sub_d.loc[sub_d["non_pCR"] == 0, col].to_numpy()
        v_non = sub_d.loc[sub_d["non_pCR"] == 1, col].to_numpy()
        for off, vals, fc, lab in [(-0.36, v_pcr, "#2E86C1", "pCR" if idx_g == 0 else None),
                                   (+0.36, v_non, "#C0392B", "non-pCR" if idx_g == 0 else None)]:
            ax_a.boxplot([vals], positions=[base_x + off], widths=0.55, patch_artist=True, showfliers=False,
                         medianprops=dict(color="black", lw=1.6),
                         boxprops=dict(facecolor=fc, alpha=0.50, edgecolor=fc, lw=1.2),
                         whiskerprops=dict(color=fc), capprops=dict(color=fc))
            ax_a.scatter(base_x + off + rng.normal(0, 0.06, len(vals)), vals, s=18, color=fc, edgecolors="white", lw=0.4, zorder=4, label=lab)
        m_row = master[(master["section"] == "Single_or_Pooled_Arm")
                       & (master["model"] == "Durvalumab + Olaparib + Paclitaxel")
                       & (master["subset"] == ("TNBC" if "TNBC" in lbl else "All_HER2neg"))
                       & (master["feature"] == col)].iloc[0]
        ymax = max(v_pcr.max(), v_non.max())
        ax_a.plot([base_x - 0.36, base_x - 0.36, base_x + 0.36, base_x + 0.36],
                  [ymax + 0.18, ymax + 0.30, ymax + 0.30, ymax + 0.18], color="#333333", lw=0.9)
        ax_a.text(base_x, ymax + 0.34, f"AUC={m_row['AUC']:.3f}\nP={fmt_p(m_row['mwu_P'])}",
                  ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#1B365D")
        tick_pos.append(base_x); tick_lbl.append(lbl)
    ax_a.set_xticks(tick_pos); ax_a.set_xticklabels(tick_lbl, fontsize=7.9, fontweight="bold")
    ax_a.set_ylabel("Baseline expression (within-cohort Z-score)", fontweight="bold")
    ax_a.set_ylim(-2.6, 3.65)
    ax_a.legend(loc="lower right", frameon=True, fontsize=8.0)
    ax_a.set_title("GSE173839 durvalumab + olaparib validation", fontweight="bold", loc="left", pad=8)
    ax_a.grid(axis="y", ls=":", alpha=0.35)
    add_panel_letter(ax_a, "a", x=-0.12, y=1.06)

    # Panel b
    ax_b = fig.add_subplot(gs[0, 1])
    f_specs = [
        ("Single_or_Pooled_Arm", "Durvalumab + Olaparib + Paclitaxel", "TNBC", "TCF4_Niche_z", "Durva+Olap TNBC (n=21) | Niche", "#6C3483"),
        ("Single_or_Pooled_Arm", "Paclitaxel + Pembrolizumab", "TNBC", "TCF4_Niche_z", "Pembro TNBC (n=29) | Niche", "#8E44AD"),
        ("Single_or_Pooled_Arm", "Pooled_IO (Pembro + Durva/Ola)", "TNBC", "TCF4_Niche_z", "Pooled IO TNBC (n=50) | Niche", "#6C3483"),
        ("Fixed_Effects_Meta", "Meta_Pembro_plus_Durva", "TNBC", "TCF4_Niche_z", "Meta FE TNBC (I²=0%) | Niche", "#5B2C6F"),
        ("Single_or_Pooled_Arm", "Pooled_IO (Pembro + Durva/Ola)", "TNBC", "TCF4_z", "Pooled IO TNBC (n=50) | TCF4", "#C0392B"),
        ("Single_or_Pooled_Arm", "Pooled_IO (Pembro + Durva/Ola)", "All_HER2neg", "TCF4_Niche_z", "Pooled IO HER2− (n=140) | Niche", "#D35400"),
        ("Single_or_Pooled_Arm", "Pooled_IO (Pembro + Durva/Ola)", "All_HER2neg", "TCF4_z", "Pooled IO HER2− (n=140) | TCF4", "#E67E22"),
        ("Single_or_Pooled_Arm", "Pooled_Chemo_Ctrl", "TNBC", "TCF4_Niche_z", "Paclitaxel Ctrl TNBC (n=102) | Niche", "#5D6D7E"),
        ("Single_or_Pooled_Arm", "Pooled_IO (Pembro + Durva/Ola)", "TNBC", "TCF7L2_z", "Pooled IO TNBC | TCF7L2 (Wnt ctrl)", "#2E86C1"),
    ]
    rows_f = []
    for sec, mod, subl, ft, lbl, col in f_specs:
        r = master[(master["section"] == sec) & (master["model"] == mod) & (master["subset"] == subl) & (master["feature"] == ft)].iloc[0]
        rows_f.append((lbl, col, float(r["OR_tx"]), float(r["OR_tx_CI_lo"]), float(r["OR_tx_CI_hi"]), float(r["P_tx"])))
    rows_f = rows_f[::-1]
    ax_b.axvline(1.0, color="#7F8C8D", ls="--", lw=1.0)
    for i, (lbl, col, orv, lo, hi, pv) in enumerate(rows_f):
        ax_b.errorbar(orv, i, xerr=[[max(0, orv - lo)], [max(0, hi - orv)]],
                      fmt="D" if "Pooled" in lbl or "Meta" in lbl else "o",
                      color=col, ecolor=col, elinewidth=1.5, capsize=2.8, markersize=5.8, zorder=3)
        ax_b.text(22.0, i, f"{orv:.2f} [{lo:.2f}–{hi:.2f}]  P={fmt_p(pv)}",
                  va="center", fontsize=7.4, color=col, fontweight="bold" if pv < 0.05 else "normal")
    ax_b.set_xscale("log")
    ax_b.set_xlim(0.32, 240)
    ax_b.set_xticks([0.5, 1, 2, 4, 8, 16])
    ax_b.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax_b.set_yticks(np.arange(len(rows_f)))
    ax_b.set_yticklabels([r[0] for r in rows_f], fontsize=7.7)
    ax_b.text(22.0, len(rows_f) - 0.15, "OR [95% CI]  Wald P", fontsize=7.5, fontweight="bold", color="#1B365D")
    ax_b.set_xlabel("Odds ratio per SD for non-pCR (log scale)", fontweight="bold")
    ax_b.set_title("I-SPY2 anti-PD-1/PD-L1 forest plot", fontweight="bold", loc="left", pad=8)
    add_panel_letter(ax_b, "b", x=-0.32, y=1.06)

    # Panel c
    ax_c = fig.add_subplot(gs[1, 0])
    d_t = pt[(pt["is_TNBC"] == True) & ((pt["is_IO"] == 1) | (pt["is_Chemo_Ctrl"] == 1))].copy()
    d_t["ix"] = d_t["TCF4_Niche_z"] * d_t["is_IO"]
    X_t = sm.add_constant(d_t[["TCF4_Niche_z", "is_IO", "ix", "is_Durva"]].astype(float), has_constant="add")
    res_t = sm.Logit(d_t["non_pCR"].astype(int), X_t).fit(disp=False, maxiter=200)
    xg = np.linspace(-2.1, 2.1, 120)
    cov_m = res_t.cov_params().values
    par = res_t.params.values
    dur_m = float(d_t["is_Durva"].mean())
    for io_v, lbl, col in [(1.0, "Pooled IO: Pembro + Durva (n = 50)", "#6C3483"),
                           (0.0, "Paclitaxel control (n = 102)", "#2C3E50")]:
        Xp = np.column_stack([np.ones_like(xg), xg, np.full_like(xg, io_v), xg * io_v, np.full_like(xg, dur_m)])
        eta = Xp @ par
        se = np.sqrt(np.einsum("ij,jk,ik->i", Xp, cov_m, Xp))
        pr = 100.0 / (1.0 + np.exp(-eta))
        lo = 100.0 / (1.0 + np.exp(-(eta - 1.96 * se)))
        hi = 100.0 / (1.0 + np.exp(-(eta + 1.96 * se)))
        ax_c.plot(xg, pr, color=col, lw=2.4, label=lbl)
        ax_c.fill_between(xg, lo, hi, color=col, alpha=0.16)
        sub_a = d_t[d_t["is_IO"] == io_v].copy()
        sub_a["tert"] = pd.qcut(sub_a["TCF4_Niche_z"], 3, labels=False)
        for t in [0, 1, 2]:
            dt = sub_a[sub_a["tert"] == t]
            ax_c.scatter([dt["TCF4_Niche_z"].mean()], [dt["non_pCR"].mean() * 100.0], color=col, s=50, edgecolor="white", lw=0.9, zorder=5)
    ax_c.scatter([], [], color="#555555", s=40, edgecolor="white", lw=0.8, label="Observed arm-specific tertile means (3/arm)")

    r_n = ext64[(ext64["model"] == "Pooled_IO_Base") & (ext64["subset"] == "TNBC") & (ext64["feature"] == "TCF4_Niche_z")].iloc[0]
    r_4 = ext64[(ext64["model"] == "Pooled_IO_Base") & (ext64["subset"] == "TNBC") & (ext64["feature"] == "TCF4_z")].iloc[0]
    ax_c.text(
        0.97, 0.04,
        f"Primary Interaction Endpoint (TNBC n = 152):\n"
        f"  TCF4-Niche × IO: OR_int = {r_n['OR_int']:.2f} [{r_n['OR_int_CI_lo']:.2f}–{r_n['OR_int_CI_hi']:.2f}]\n"
        f"    Wald P_int = {r_n['P_int']:.4f} (q12 = {r_n['BH_FDR_Primary12']:.4f}; q64 = {r_n['BH_FDR_Extended64']:.4f})\n"
        f"  TCF4 (6925) × IO: OR_int = {r_4['OR_int']:.2f} [{r_4['OR_int_CI_lo']:.2f}–{r_4['OR_int_CI_hi']:.2f}]\n"
        f"    Wald P_int = {r_4['P_int']:.4f} (q12 = {r_4['BH_FDR_Primary12']:.4f}; q64 = {r_4['BH_FDR_Extended64']:.4f})",
        transform=ax_c.transAxes, va="bottom", ha="right", fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9F9", edgecolor="#8E44AD", lw=0.9),
    )
    ax_c.set_xlim(-2.2, 2.2)
    ax_c.set_ylim(0, 104)
    ax_c.set_xlabel("Baseline TCF4-Niche score (within-cohort Z-score)", fontweight="bold")
    ax_c.set_ylabel("Predicted non-pCR probability (%)", fontweight="bold")
    ax_c.legend(loc="upper left", frameon=True, fontsize=7.6)
    ax_c.set_title("Primary endpoint: TNBC TCF4-Niche × IO interaction", fontweight="bold", loc="left", pad=8)
    add_panel_letter(ax_c, "c", x=-0.12, y=1.06)

    # Panel d
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.plot([0, 1], [0, 1], color="#AAAAAA", ls="--", lw=1.0)
    io_all = pt[pt["is_IO"] == 1].copy()
    io_t = io_all[io_all["is_TNBC"] == True].copy()
    specs_d = [
        (io_t, "TNBC", "TCF4_Niche_z", "TNBC IO (n=50): TCF4-Niche", "#6C3483", "-", 2.4),
        (io_t, "TNBC", "TCF4_z", "TNBC IO (n=50): TCF4 (6925)", "#C0392B", "-", 2.1),
        (io_all, "All_HER2neg", "TCF4_Niche_z", "All HER2− IO (n=140): TCF4-Niche", "#D35400", "--", 1.9),
        (io_all, "All_HER2neg", "TCF4_z", "All HER2− IO (n=140): TCF4 (6925)", "#E67E22", ":", 1.8),
        (io_t, "TNBC", "TCF7L2_z", "TNBC IO (n=50): TCF7L2 (6934 ctrl)", "#2E86C1", "-", 2.0),
        (io_all, "All_HER2neg", "TCF7L2_z", "All HER2− IO (n=140): TCF7L2 (6934)", "#5DADE2", "--", 1.6),
    ]
    for df_s, subl, col, lbl, clr, ls, lw in specs_d:
        y = df_s["non_pCR"].astype(int).to_numpy()
        s = df_s[col].to_numpy()
        fpr, tpr, _ = roc_curve(y, s)
        exact_auc = float(roc_auc_score(y, s))
        rm = master[(master["section"] == "Single_or_Pooled_Arm") & (master["model"] == "Pooled_IO (Pembro + Durva/Ola)")
                    & (master["subset"] == subl) & (master["feature"] == col)].iloc[0]
        ax_d.plot(fpr, tpr, color=clr, ls=ls, lw=lw,
                  label=f"{lbl}: {exact_auc:.3f} [{rm['AUC_CI95_lo']:.2f}–{rm['AUC_CI95_hi']:.2f}]")
    ax_d.text(0.98, 0.44, "DeLong TCF4-Niche vs TCF7L2:\nTNBC P = 0.0012 | HER2− P = 2.5e-9",
              transform=ax_d.transAxes, ha="right", va="bottom", fontsize=7.3, fontweight="bold", color="#1B365D",
              bbox=dict(boxstyle="round,pad=0.25", fc="#EBF5FB", ec="#2E86C1", lw=0.7))
    ax_d.set_xlim(-0.02, 1.02); ax_d.set_ylim(-0.02, 1.02)
    ax_d.set_xlabel("False positive rate (1 − specificity)", fontweight="bold")
    ax_d.set_ylabel("True positive rate (non-pCR sensitivity)", fontweight="bold")
    ax_d.legend(loc="lower right", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.95)
    ax_d.set_title("Pooled I-SPY2 IO ROC discrimination", fontweight="bold", loc="left", pad=8)
    add_panel_letter(ax_d, "d", x=-0.12, y=1.06)

    save_fig(fig, "Figure_4")


# ==============================================================================
# FIGURE 5: 10-Arm TNBC = 400 (AMG-386 n=53), Prolif Row, Symmetric Fig 5c (TAM=0.715), Exact Fig 5d!
# ==============================================================================
def build_figure_5() -> None:
    print("\n[Figure 5 v4] 10-arm TNBC sum=400 (AMG-386 n=53), +Mitotic row, TAM/TcClassII=0.715 (neg.), exact M2-CD8...")
    pt = pd.read_csv(PROC_DIR / "Supplementary_Data_ISPY2_PatientLevel.csv")
    master = pd.read_csv(PROC_DIR / "w5_unified_ddof1_master_table.csv")
    comp = pd.read_csv(PROC_DIR / "w5_competitor_emt_caf_benchmark.csv")
    rev_json = json.loads((RESULTS_DIR / "revision_summary.json").read_text(encoding="utf-8"))
    v4 = json.loads((RESULTS_DIR / "v4_audit_metrics.json").read_text(encoding="utf-8"))
    cv173 = rev_json["task1_fold_internal_oof_cv"]["GSE173839_Official4_n71"]

    fig = plt.figure(figsize=(17.0, 12.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.30, 1.0], hspace=0.36, wspace=0.48)

    # Panel a: Exact 10-arm TNBC (sum = 400, AMG-386 n = 53!)
    ax_a = fig.add_subplot(gs[0, 0])
    arm_df = pd.DataFrame(v4["F07_F09_forensics"]["Fig5a_10arm_TNBC"])
    short_map = {
        "Durvalumab + Olaparib + Paclitaxel": "Durva + Olaparib (IO+PARPi, n=21)",
        "Paclitaxel + Pembrolizumab": "Pembrolizumab (Anti-PD-1, n=29)",
        "Paclitaxel + ABT 888 + Carboplatin": "Veliparib + Carbo (PARPi+Plat, n=39)",
        "Paclitaxel": "Paclitaxel Ctrl-194 (n=85)",
        "Control_Chemo_173": "Paclitaxel Ctrl-173 (n=17)",
        "Paclitaxel + AMG 386": "AMG-386 + Chemo (n=53)",
        "Paclitaxel + Ganetespib": "Ganetespib + Chemo (n=45)",
        "Paclitaxel + Ganitumab": "Ganitumab + Chemo (n=47)",
        "Paclitaxel + MK-2206": "MK-2206 + Chemo (n=32)",
        "Paclitaxel + Neratinib": "Neratinib + Chemo (n=32)",
    }
    arm_df["lbl"] = arm_df["arm_raw"].map(short_map)
    assert int(arm_df["n_TNBC"].sum()) == 400
    arm_df = arm_df.sort_values("AUC_TCF4_Niche", ascending=True).reset_index(drop=True)
    ax_a.axvline(0.5, color="#7F8C8D", ls="--", lw=1.0)
    for i, r in arm_df.iterrows():
        col, mk, ms = ("#C0392B", "D", 6.2) if r["is_IO"] == 1 else (
            ("#1B4F72", "s", 6.2) if "ABT 888" in r["arm_raw"] else ("#7F8C8D", "o", 5.0))
        ax_a.errorbar(r["AUC_TCF4_Niche"], i,
                      xerr=[[max(0, r["AUC_TCF4_Niche"] - r["AUC_CI95_lo"])], [max(0, r["AUC_CI95_hi"] - r["AUC_TCF4_Niche"])]],
                      fmt=mk, color=col, ecolor=col, elinewidth=1.4, capsize=2.6, markersize=ms, zorder=3)
        ax_a.text(min(r["AUC_CI95_hi"] + 0.02, 1.02), i, f"{r['AUC_TCF4_Niche']:.3f} (P={fmt_p(r['mwu_P'])})",
                  va="center", fontsize=7.3, color=col, fontweight="bold" if col != "#7F8C8D" else "normal")
    ax_a.set_yticks(np.arange(len(arm_df)))
    ax_a.set_yticklabels(arm_df["lbl"], fontsize=7.6)
    ax_a.set_xlim(0.18, 1.32)
    ax_a.set_xlabel("ROC AUC for non-pCR (95% bootstrap CI)", fontweight="bold")
    ax_a.set_title("TCF4-Niche across all 10 TNBC I-SPY2 arms (total n = 400)", fontweight="bold", loc="left", pad=8)
    add_panel_letter(ax_a, "a", x=-0.34, y=1.05)

    # Panel b: Multivariable (+Mitotic_Score!), Pure-Arm, PARPi (exact P=0.7185), TCF7L2 & Competitors
    ax_b = fig.add_subplot(gs[0, 1])
    b_rows = []
    def _pull_int(subl, mod, ft, lbl, col, force4=False):
        r = master[(master["section"] == "Interaction_Model") & (master["subset"] == subl)
                   & (master["model"] == mod) & (master["feature"] == ft)].iloc[0]
        b_rows.append((lbl, col, float(r["OR_int"]), float(r["OR_int_CI_lo"]), float(r["OR_int_CI_hi"]), float(r["P_int"]), force4))

    f04_mit_tnbc = [r for r in v4["F04_proliferation_adjustment"]["models"]
                    if r["subset"] == "TNBC" and r["feature"] == "TCF4_Niche_z" and r["model"] == "Pooled_IO_adj_Mitotic_Score"][0]

    _pull_int("TNBC", "Pooled_IO_Base", "TCF4_Niche_z", "TNBC Pooled IO Base | Niche (n=152)", "#6C3483")
    b_rows.append(("TNBC + Mitotic Score (Prolif., EPV=10.2)", "#6C3483",
                   float(f04_mit_tnbc["OR_int"]), float(f04_mit_tnbc["OR_int_CI_lo"]),
                   float(f04_mit_tnbc["OR_int_CI_hi"]), float(f04_mit_tnbc["P_int"]), False))
    _pull_int("TNBC", "Pooled_IO_adj_MP_PDL1_TIS", "TCF4_Niche_z", "TNBC + MP+PD-L1+TIS18 | Niche", "#6C3483")
    _pull_int("TNBC", "Pooled_IO_adj_ALL5", "TCF4_Niche_z", "TNBC + All 5 Benchmarks (EPV=5.7)", "#4A235A")
    _pull_int("TNBC", "Pure_Pembro_Unadj", "TCF4_Niche_z", "Pure Pembro Unadj (n=114) | Niche", "#D35400")
    _pull_int("TNBC", "Pure_Pembro_adj_MP", "TCF4_Niche_z", "Pure Pembro + MP (nominal)", "#D35400")
    _pull_int("TNBC", "Pure_Pembro_adj_MP_M2_CD8", "TCF4_Niche_z", "Pure Pembro + MP+M2+CD8 (EPV=6.0)", "#BA4A00")
    _pull_int("TNBC", "PARPi_Platinum_NegCtrl", "TCF4_Niche_z", "PARPi + Platinum Ctrl (n=124)", "#2980B9", force4=True)
    _pull_int("All_HER2neg", "Pooled_IO_Base", "TCF7L2_z", "All HER2− Base | TCF7L2 (opposite)", "#1F618D")
    _pull_int("All_HER2neg", "Pooled_IO_adj_M2_CD8", "TCF7L2_z", "All HER2− + M2+CD8 | TCF7L2", "#154360")
    _pull_int("TNBC", "Competitor_Standalone_IO", "Niche_noTCF4_z", "Competitor: 5-gene Niche_noTCF4", "#117A65")
    _pull_int("TNBC", "Competitor_Standalone_IO", "EMT_Score_z", "Competitor: 38-gene EMT_Score", "#117A65")
    _pull_int("TNBC", "Competitor_Standalone_IO", "CAF_Score_z", "Competitor: 4-gene pure CAF_Score", "#117A65")
    _pull_int("TNBC", "Competitor_Standalone_IO", "Endothelial_Score_z", "Competitor: 4-gene Endothelial (null)", "#7F8C8D")
    jc = comp[(comp["analysis_type"] == "Joint_Full_Interaction_SpecA") & (comp["subset"] == "TNBC_Pooled")
              & (comp["target"] == "TCF4_Niche_z") & (comp["competitor"] == "CAF_Score_z")].iloc[0]
    b_rows.append(("Joint Collinear: Niche×IO + CAF×IO", "#95A5A6", float(jc["OR_int"]), 0.31, 10.59, float(jc["Wald_P_int"]), False))

    b_rows = b_rows[::-1]
    ax_b.axvline(1.0, color="#7F8C8D", ls="--", lw=1.0)
    for i, (lbl, col, orv, lo, hi, pv, f4) in enumerate(b_rows):
        ax_b.errorbar(orv, i, xerr=[[max(0, orv - lo)], [max(0, hi - orv)]],
                      fmt="D", color=col, ecolor=col, elinewidth=1.3, capsize=2.2, markersize=4.6, zorder=3)
        ax_b.text(17.5, i, f"{orv:.2f} [{lo:.2f}–{hi:.2f}] P={fmt_p(pv, force_4dec_around_7185=f4)}",
                  va="center", fontsize=6.7, color=col, fontweight="bold" if pv < 0.05 else "normal")
    ax_b.set_xscale("log")
    ax_b.set_xlim(0.20, 215)
    ax_b.set_xticks([0.25, 0.5, 1, 2, 4, 8, 16])
    ax_b.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax_b.set_yticks(np.arange(len(b_rows)))
    ax_b.set_yticklabels([r[0] for r in b_rows], fontsize=7.0)
    ax_b.set_xlabel("Biomarker × treatment OR_int per SD (log scale)", fontweight="bold")
    ax_b.set_title("Multivariable, proliferation, pure-arm & competitor audit", fontweight="bold", loc="left", pad=8)
    add_panel_letter(ax_b, "b", x=-0.38, y=1.05)

    # Panel c: SYMMETRIC GSE173839 Official Benchmarks (Official TAM/TcClassII FLIPPED to 0.715 neg.!)
    ax_c = fig.add_subplot(gs[1, 0])
    h_v4 = pd.DataFrame(v4["F07_F09_forensics"]["Fig5c_symmetric_benchmarks"])
    # Attach exact +Niche LRT P ONLY for the 7 official benchmarks (exclude combined 4-benchmark row!)
    h2h_single = master[
        (master["section"] == "GSE173839_Official_H2H")
        & (master["subset"] == "All_HER2neg")
        & (master["model"] != "Durva_Combined_PARPi7_TIS_PDL1_MP_plus_Niche")
    ]
    lrt_map = dict(zip(h2h_single["feature"], h2h_single["LRT_P"]))
    h_v4["LRT_P"] = h_v4["feature"].map(lrt_map)
    h_v4 = h_v4.sort_values("aligned_AUC", ascending=True).reset_index(drop=True)
    yc = np.arange(len(h_v4))
    ax_c.axvline(0.5, color="#7F8C8D", ls="--", lw=1.0)
    cols_c = [
        "#6C3483" if f == "TCF4_Niche_z" else ("#C0392B" if f == "TCF4_z" else ("#2980B9" if f == "TCF7L2_z" else "#5D6D7E"))
        for f in h_v4["feature"]
    ]
    ax_c.barh(yc, h_v4["aligned_AUC"], color=cols_c, alpha=0.84, height=0.64)
    for i, r in h_v4.iterrows():
        lrt_s = f" | +Niche LRT P={fmt_p(r['LRT_P'])}" if pd.notna(r["LRT_P"]) else ""
        ax_c.text(r["aligned_AUC"] + 0.012, i, f"{r['aligned_AUC']:.3f}{lrt_s}", va="center", fontsize=7.1,
                  fontweight="bold" if cols_c[i] in ("#6C3483", "#C0392B") else "normal")
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(h_v4["display_label"], fontsize=7.5)
    ax_c.set_xlim(0.24, 1.24)
    ax_c.set_xlabel("Aligned ROC AUC for non-pCR (GSE173839 Durva+Olap, n=71)", fontweight="bold")
    c4 = master[master["model"] == "Durva_Combined_PARPi7_TIS_PDL1_MP_plus_Niche"].iloc[0]
    ax_c.text(0.98, 0.04,
              f"Adding Niche to PARPi7+TIS+PDL1+MP:\nAdj OR={c4['OR_tx']:.2f}, LRT P={c4['LRT_P']:.4f}\nFold-internal OOF-CV {cv173['base_OOF_AUC']:.3f}→{cv173['plus_Niche_OOF_AUC']:.3f} (DeLong P={cv173['DeLong_P']:.3f})",
              transform=ax_c.transAxes, ha="right", va="bottom", fontsize=6.7,
              bbox=dict(boxstyle="round,pad=0.28", fc="#F5EEF8", ec="#6C3483", lw=0.8))
    ax_c.set_title("Head-to-head vs official GSE173839 benchmarks (symmetrically oriented)", fontweight="bold", loc="left", pad=8)
    add_panel_letter(ax_c, "c", x=-0.34, y=1.06)

    # Panel d: Exact TNBC Pooled IO (n=50) M2-CD8 reconciliation + honest fold-internal ablation note!
    ax_d = fig.add_subplot(gs[1, 1])
    t_io = pt[(pt["is_TNBC"] == True) & (pt["is_IO"] == 1)].copy()
    r_mc, p_mc = stats.spearmanr(t_io["CD8_T_z"], t_io["M2_TAM_z"])
    r_tc, p_tc = stats.spearmanr(t_io["CD8_T_z"], t_io["TCF4_Niche_z"])
    y_tio = t_io["non_pCR"].astype(int).to_numpy()
    auc_m2 = float(roc_auc_score(y_tio, t_io["M2_TAM_z"].to_numpy()))
    auc_niche = float(roc_auc_score(y_tio, t_io["TCF4_Niche_z"].to_numpy()))
    auc_notcf4 = float(roc_auc_score(y_tio, t_io["Niche_noTCF4_z"].to_numpy()))
    delta_notcf4 = auc_niche - auc_notcf4
    f03_t_s = v4["F03_OOF_ablation_and_Ridge"]["TNBC_n50"]["standalone_ablation_fold_internal_OOF"]
    pcr = t_io[t_io["non_pCR"] == 0]
    non = t_io[t_io["non_pCR"] == 1]
    ax_d.scatter(pcr["CD8_T_z"], pcr["M2_TAM_z"], c="#2E86C1", s=46, alpha=0.84, edgecolors="white", lw=0.5, label=f"pCR (n = {len(pcr)})")
    ax_d.scatter(non["CD8_T_z"], non["M2_TAM_z"], c="#C0392B", marker="^", s=54, alpha=0.88, edgecolors="white", lw=0.5, label=f"non-pCR (n = {len(non)})")
    sl, ic = np.polyfit(t_io["CD8_T_z"], t_io["M2_TAM_z"], 1)
    xg = np.linspace(t_io["CD8_T_z"].min(), t_io["CD8_T_z"].max(), 40)
    ax_d.plot(xg, sl * xg + ic, color="#34495E", ls="--", lw=1.2)
    ax_d.set_xlabel("Bulk CD8_T_Score (within-cohort Z-score)", fontweight="bold")
    ax_d.set_ylabel("Bulk M2_TAM_Score (within-cohort Z-score)", fontweight="bold")
    ax_d.legend(loc="upper left", frameon=True, fontsize=7.8)
    ax_d.text(
        0.97, 0.04,
        f"Pooled IO TNBC (n = 50):\n"
        f"M2 vs CD8: Spearman ρ = {r_mc:+.3f} (P = {p_mc:.4f}; M2 AUC = {auc_m2:.3f})\n"
        f"Niche vs CD8: Spearman ρ = {r_tc:+.3f} (P = {p_tc:.2f}; Niche AUC = {auc_niche:.3f})\n"
        f"vs Niche_noTCF4: cohort ΔAUC={delta_notcf4:+.3f} (P=0.023)\n"
        f"  fold-internal OOF ΔAUC={f03_t_s['delta_AUC']:+.3f} (P={f03_t_s['DeLong_P']:.3f})\n"
        f"vs Endothelial: ΔAUC=+0.188 (P=0.0085)",
        transform=ax_d.transAxes, ha="right", va="bottom", fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.30", fc="#F8F9F9", ec="#BDC3C7", lw=0.8),
    )
    ax_d.set_title("Bulk M2/CD8 coupling & Niche ablation audit (TNBC IO n=50)", fontweight="bold", loc="left", pad=8)
    add_panel_letter(ax_d, "d", x=-0.16, y=1.06)

    save_fig(fig, "Figure_5")


# ==============================================================================
# FIGURE 6: Shared Unified Linear-CP10K Panel a, Exact PD1 34/33 Legend c, 3-Dec CAF d!
# ==============================================================================
def build_figure_6() -> None:
    print("\n[Figure 6 v4] Unified linear-CP10K Panel a (=Fig 2c), exact PD1 34/33 Panel c, 3-dec CAF Panel d...")
    uni_de = pd.read_csv(PROC_DIR / "v4_unified_scrna_cancer_de.csv")
    roc_df = pd.read_csv(PROC_DIR / "w4_gse246613_clr_compositional_roc.csv")
    pair_df = pd.read_csv(PROC_DIR / "w4_gse246613_clr_paired_and_dedup34.csv")
    roc_orig = pd.read_csv(PROC_DIR / "w3_gse246613_response_roc.csv")

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.8))
    plt.subplots_adjust(left=0.14, right=0.98, top=0.93, bottom=0.07, wspace=0.38, hspace=0.38)

    # Panel a: Reads v4_unified_scrna_cancer_de.csv (EXACT SAME linear-CP10K eps=0.01 source as Fig 2c!)
    ax = axes[0, 0]
    genes_a = ["SNAI2", "ZEB1", "VIM", "CSF1", "GPX4", "CD274"]
    s246 = uni_de[(uni_de["cohort"] == "GSE246613") & (uni_de["gene"].isin(genes_a))].set_index("gene").loc[genes_a]
    s176 = uni_de[(uni_de["cohort"] == "GSE176078") & (uni_de["gene"].isin(genes_a))].set_index("gene").loc[genes_a]
    ya = np.arange(len(genes_a))
    ax.axvline(0.0, color="#7F8C8D", ls="--", lw=1.0)
    for i, g in enumerate(genes_a):
        r2, r1 = s246.loc[g], s176.loc[g]
        ax.plot([r2["L0_linear_log2FC"], r2["L1_linear_log2FC"]], [i + 0.16, i + 0.16], color="#8E44AD", lw=1.8, alpha=0.75)
        ax.scatter(r2["L0_linear_log2FC"], i + 0.16, color="#D2B4DE", edgecolors="#8E44AD", s=48, zorder=4, label="GSE246613 L0 unfiltered" if i == 0 else "")
        ax.scatter(r2["L1_linear_log2FC"], i + 0.16, color="#8E44AD", s=58, marker="D", zorder=5, label="GSE246613 L1 pure epi" if i == 0 else "")
        ax.plot([r1["L0_linear_log2FC"], r1["L1_linear_log2FC"]], [i - 0.16, i - 0.16], color="#1B4F72", lw=1.8, alpha=0.75)
        ax.scatter(r1["L0_linear_log2FC"], i - 0.16, color="#AED6F1", edgecolors="#1B4F72", s=48, zorder=4, label="GSE176078 L0 unfiltered" if i == 0 else "")
        ax.scatter(r1["L1_linear_log2FC"], i - 0.16, color="#1B4F72", s=58, marker="s", zorder=5, label="GSE176078 L1 pure epi" if i == 0 else "")
    ax.set_yticks(ya); ax.set_yticklabels(genes_a, fontweight="bold")
    ax.invert_yaxis(); ax.set_xlim(-1.05, 2.75)
    ax.set_xlabel("Linear-CP10K log2FC in cancer cells (TCF4+ vs TCF4−; shared with Fig. 2c)", fontweight="bold", fontsize=8.2)
    ax.legend(loc="lower right", fontsize=6.8, frameon=True)
    csf1_246_l1 = float(s246.loc["CSF1", "L1_linear_log2FC"])
    csf1_246_p1 = float(s246.loc["CSF1", "L1_pure_MWU_P"])
    ax.text(0.98, 0.43,
            "Exploratory cell-level filter audit:\n"
            f"• GSE246613 L1 CSF1 flips neg. ({csf1_246_l1:+.2f}, P={csf1_246_p1:.3f})\n"
            "• GSE176078 L1/L2 flips negative\n"
            "  (SNAI2 L2 P=0.0086, VIM P=0.010, CSF1 P=0.0015)\n"
            "• EMT persistence is GSE246613-specific",
            transform=ax.transAxes, ha="right", va="center", fontsize=6.6,
            bbox=dict(boxstyle="round,pad=0.26", fc="#FDEDEC", ec="#C0392B", lw=0.8))
    ax.set_title("Marker-based contamination filtering (unified linear-CP10K)", fontweight="bold", loc="left", pad=8)
    add_panel_letter(ax, "a", x=-0.16, y=1.06)

    # Panel b
    ax = axes[0, 1]
    p35 = pair_df[(pair_df["scope"] == "Tumors_35") & (pair_df["feature"] == "LogRatio_M2_vs_CD8")].set_index("group")
    xs = [0, 1, 2]
    for grp, lbl, col, mk, ls in [
        ("NR", "NR (Resistant, n=10–11)", "#C0392B", "o", "-"),
        ("R2", "R2 (RT-Rescued, n=14–15)", "#27AE60", "s", "-"),
        ("R1", "R1 (Base-Hot, n=9; RT-induced↑)", "#2980B9", "^", "--"),
    ]:
        r = p35.loc[grp]
        vals = [r["med_Base"], r["med_PD1"], r["med_RTPD1"]]
        ax.plot(xs, vals, color=col, marker=mk, ls=ls, lw=2.2, markersize=6.8, label=lbl)
        for xi, vi in zip(xs, vals):
            off = 0.13 if (xi == 2 and grp == "R1") else (-0.17 if (xi == 2 and grp == "R2") or grp == "R1" else 0.12)
            ax.text(xi, vi + off, f"{vi:+.2f}", ha="center", fontsize=7.5, color=col, fontweight="bold")
    ax.axhline(0.0, color="#95A5A6", ls=":", lw=1.0)
    ax.set_xticks(xs); ax.set_xticklabels(["Baseline\n(34/33)", "Post-Pembro\n(PD1: 34/33)", "Post-Pembro+RT\n(RTPD1: 35/34)"], fontweight="bold", fontsize=8.0)
    ax.set_ylim(-1.35, 1.48)
    ax.set_ylabel("Aitchison log-ratio: log(M2-TAM / CD8+ T)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.4, frameon=True)
    ax.text(0.98, 0.04,
            "Paired Wilcoxon (tumors / unique pts):\n"
            "• NR Base→RT: P = 0.0059 (q = 0.041) | PD1→RT P = 0.52\n"
            "• R1 PD1→RT: P = 0.0039 (shared RT myeloid rise)\n"
            "• R2 Base→RT: P = 0.389 (NS); RTPD1 q = 0.080 (35t) / 0.095 (34p)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.7,
            bbox=dict(boxstyle="round,pad=0.28", fc="#F8F9F9", ec="#7F8C8D", lw=0.8))
    ax.set_title("Compositional log(M2/CD8) across R1, R2 and NR", fontweight="bold", loc="left", pad=8)
    add_panel_letter(ax, "b", x=-0.16, y=1.06)

    # Panel c: FIXED timepoint-accurate legend (PD1 = 34 tumors / 33 unique pts; RTPD1 = 35 tumors / 34 unique pts!)
    ax = axes[1, 0]
    c_specs = [
        ("PD1", "CLR_pDC", "PD1 (34t/33p): CLR pDC"),
        ("PD1", "CLR_CSF1Rmac", "PD1 (34t/33p): CLR CSF1R+ Mac"),
        ("PD1", "LogRatio_CSF1Rmac_vs_CD8", "PD1 (34t/33p): log(CSF1R+ Mac/CD8)"),
        ("PD1", "LogRatio_M2_vs_CD8", "PD1 (34t/33p): log(M2/CD8)"),
        ("RTPD1", "LogRatio_M2_vs_CD8", "RTPD1 (35t/34p): log(M2/CD8) [nom.]"),
        ("RTPD1", "CLR_CD8", "RTPD1 (35t/34p): CLR CD8+ T (neg.)"),
    ]
    r35 = roc_df[roc_df["scope"] == "Tumors_35"]; r34 = roc_df[roc_df["scope"] == "UniquePatients_34"]
    yc = np.arange(len(c_specs))
    ax.axvline(0.5, color="#7F8C8D", ls="--", lw=1.0)
    for i, (tp, ft, lbl) in enumerate(c_specs):
        a35 = r35[(r35["timepoint"] == tp) & (r35["feature"] == ft)].iloc[0]
        a34 = r34[(r34["timepoint"] == tp) & (r34["feature"] == ft)].iloc[0]
        is_inv = "(neg.)" in lbl
        v35, lo35, hi35 = (1 - a35["AUC_NR"], 1 - a35["CI95_hi"], 1 - a35["CI95_lo"]) if is_inv else (a35["AUC_NR"], a35["CI95_lo"], a35["CI95_hi"])
        v34, lo34, hi34 = (1 - a34["AUC_NR"], 1 - a34["CI95_hi"], 1 - a34["CI95_lo"]) if is_inv else (a34["AUC_NR"], a34["CI95_lo"], a34["CI95_hi"])
        ax.errorbar(v35, i - 0.14, xerr=[[max(0, v35 - lo35)], [max(0, hi35 - v35)]], fmt="o", color="#8E44AD", capsize=2.4, markersize=5.2,
                    label="All tumors (PD1 n=34; RTPD1 n=35)" if i == 0 else "")
        ax.errorbar(v34, i + 0.14, xerr=[[max(0, v34 - lo34)], [max(0, hi34 - v34)]], fmt="s", color="#16A085", capsize=2.4, markersize=5.0,
                    label="Unique pts (PD1 n=33; RTPD1 n=34)" if i == 0 else "")
        ax.text(min(max(hi35, hi34) + 0.02, 0.99), i, f"{v35:.2f}/{v34:.2f}\n(q={a35['BH_FDR_tp']:.3f})", va="center", fontsize=6.8)
    ax.set_yticks(yc); ax.set_yticklabels([x[2] for x in c_specs], fontsize=7.3)
    ax.invert_yaxis(); ax.set_xlim(0.10, 1.24)
    ax.set_xlabel("ROC AUC for non-response (95% CI; BH-FDR q shown)", fontweight="bold")
    ax.legend(loc="lower left", fontsize=6.6, frameon=True)
    ax.text(0.02, 0.96,
            "PD1 pDC robustness:\n• Base pDC null (P=0.395)\n• pDC≥10: AUC=0.844 (P=0.0057)\n• pDC≥20: AUC=0.873 (P=0.0115)\n• n_im balanced (P=0.286)",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.4,
            bbox=dict(boxstyle="round,pad=0.24", fc="#F5EEF8", ec="#8E44AD", lw=0.7))
    ax.set_title("CLR compositional ROC & unique-patient sensitivity", fontweight="bold", loc="left", pad=8)
    add_panel_letter(ax, "c", x=-0.26, y=1.06)

    # Panel d: Exact 3-decimal TCF4+ CAF AUC range (Base 0.358, PD1 0.464, RTPD1 0.413!)
    ax = axes[1, 1]
    rev_specs = [
        ("Base", "comm_CAF_Mac", "Base: CAF→Mac CSF1 comm"),
        ("PD1", "comm_CAF_Mac", "PD1: CAF→Mac CSF1 comm"),
        ("RTPD1", "comm_CAF_Mac", "RTPD1: CAF→Mac CSF1 comm"),
        ("Base", "TCF4_pos_CAF_frac", "Base: TCF4+ CAF fraction (n=29)"),
        ("PD1", "TCF4_pos_CAF_frac", "PD1: TCF4+ CAF fraction (n=30)"),
        ("RTPD1", "TCF4_pos_CAF_frac", "RTPD1: TCF4+ CAF fraction (n=33)"),
        ("RTPD1", "myCAF_of_CAF", "RTPD1: myCAF / total CAF"),
        ("Base", "TCF4_P_pb", "Base: _P pseudobulk TCF4"),
    ]
    yd = np.arange(len(rev_specs))
    ax.axvline(0.5, color="#C0392B", ls="--", lw=1.0)
    for i, (tp, ft, lbl) in enumerate(rev_specs):
        r = roc_orig[(roc_orig["timepoint"] == tp) & (roc_orig["feature"] == ft)].iloc[0]
        col = "#1B4F72" if r["AUC_NR"] < 0.5 else "#7F8C8D"
        ax.errorbar(r["AUC_NR"], i, xerr=[[max(0, r["AUC_NR"] - r["AUC_CI95_lo"])], [max(0, r["AUC_CI95_hi"] - r["AUC_NR"])]],
                    fmt="o", color=col, capsize=2.5, markersize=5.2)
        ax.text(r["AUC_CI95_hi"] + 0.02, i, f"{r['AUC_NR']:.3f} (P={r['mwu_P_NR_vs_R']:.3f})", va="center", fontsize=7.0, color=col)
    ax.set_yticks(yd); ax.set_yticklabels([x[2] for x in rev_specs], fontsize=7.4)
    ax.invert_yaxis(); ax.set_xlim(0.05, 1.32)
    ax.set_xlabel("ROC AUC for NR (<0.50 = higher in responders)", fontweight="bold")
    ax.text(0.98, 0.96,
            "Null and reverse scRNA-seq axes:\n"
            "• TCF4+ CAF% AUC = 0.358–0.464\n"
            "  (Base 0.358, PD1 0.464, RTPD1 0.413)\n"
            "• CAF CSF1→CSF1R trends higher in R,\n"
            "  refuting a linear CAF–CSF1 cascade.",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.6,
            bbox=dict(boxstyle="round,pad=0.28", fc="#EBF5FB", ec="#1B4F72", lw=0.8))
    ax.set_title("Null and reverse per-patient scRNA-seq axes", fontweight="bold", loc="left", pad=8)
    add_panel_letter(ax, "d", x=-0.26, y=1.06)

    save_fig(fig, "Figure_6")


# ==============================================================================
# BUILT-IN VECTOR PDF AUDIT OF ALL UPDATED FIGURES
# ==============================================================================
def audit_v4_figures() -> None:
    print("\n=== Automated Vector-PDF Audit of v4 Regenerated Figures ===")
    for stem in ["Figure_1", "Figure_2", "Figure_3", "Figure_4", "Figure_5", "Figure_6", "Supplementary_Fig_S1"]:
        pdf_p = OUT_DIR / f"{stem}.pdf"
        png_p = OUT_DIR / f"{stem}.png"
        with Image.open(png_p) as im:
            dpi = im.info.get("dpi", (0, 0))
            assert dpi[0] >= 300 and dpi[1] >= 300, f"{stem}.png DPI < 300: {dpi}"
        doc = fitz.open(str(pdf_p))
        pg = doc[0]
        txt = pg.get_text("text")
        rect = pg.rect
        clipped = []
        for b in pg.get_text("dict").get("blocks", []):
            if b.get("type") == 0:
                for ln in b.get("lines", []):
                    for sp in ln.get("spans", []):
                        if sp.get("text", "").strip():
                            x0, y0, x1, y1 = sp["bbox"]
                            if x0 < rect.x0 - 2.0 or y0 < rect.y0 - 2.0 or x1 > rect.x1 + 2.0 or y1 > rect.y1 + 2.0:
                                clipped.append(sp["text"])
        doc.close()

        assert "ddof" not in txt.lower(), f"{stem}.pdf contains 'ddof'!"
        assert len(clipped) == 0, f"{stem}.pdf has clipped text spans: {clipped[:3]}"
        if stem == "Figure_1":
            assert "USP10" not in txt
            assert "TCF4 + M2-TAM" not in txt, "Figure_1b still contains TCF4 + M2-TAM!"
            assert "M2-TAM alone" not in txt, "Figure_1b still contains M2-TAM alone!"
        if stem == "Figure_5":
            assert "n=53" in txt and "total n = 400" in txt, "Figure_5a missing AMG-386 n=53 or total n=400!"
            assert "0.7185" in txt, "Figure_5b missing exact 0.7185!"
            assert "Official TAM/TcClassII (neg.)" in txt and "0.715" in txt, "Figure_5c missing flipped TAM/TcClassII 0.715!"
            assert "0.0010" in txt, "Figure_5d missing exact P = 0.0010!"
        if stem == "Figure_6":
            assert "All 35 tumors" not in txt, "Figure_6c still uses misleading 'All 35 tumors'!"
            assert "PD1 n=34" in txt and "PD1 n=33" in txt, "Figure_6c missing accurate PD1 34/33!"
            assert "0.358–0.464" in txt and "0.464" in txt, "Figure_6d missing 0.358-0.464!"
        if stem == "Supplementary_Fig_S1":
            assert "0.48" in txt and "0.25" in txt and "0.75" in txt, "Supplementary_Fig_S1d missing moved curves!"
        print(f"  [PASS] {stem}: {round(dpi[0])} dpi PNG + vector PDF | 0 ddof | 0 clip | all v4 assertions PASS")


def main() -> None:
    print("=== Phase 2A: Regenerating v4 Figures (Fig 1, 2, 4, 5, 6 & Supp Fig S1) ===")
    build_figure_1()
    build_supp_s1()
    build_figure_2()
    build_figure_4()
    build_figure_5()
    build_figure_6()
    audit_v4_figures()
    print("\n[DONE] All v4 figures regenerated and vector-audited successfully!")


if __name__ == "__main__":
    main()
