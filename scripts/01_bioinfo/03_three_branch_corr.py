#!/usr/bin/env python3
"""
Module 2.2: Three-Branch Mechanistic Correlation Matrix & Dual-Cohort Consistency Check.

Computes Spearman r & Benjamini-Hochberg FDR in:
  - METABRIC TNBC (ER-/PR-/HER2-)
  - TCGA-BRCA Basal/TNBC (PAM50 BRCA_Basal)

Enforces Red Line 1:
  - Always distinguishes TCF4 (bHLH/E2-2, Entrez 6925) from TCF7L2 (Wnt, Entrez 6934)
    side-by-side across all Branch A2 targets.
Evaluates Module 4 Hard Gate:
  - |r| >= 0.25 AND FDR < 0.05 AND same direction in BOTH cohorts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "figures"

# Branch definitions: (branch_id, anchor_gene, anchor_label, partner_genes_with_expected_sign)
# expected_sign: +1 hypothesized positive, -1 hypothesized negative, 0 exploratory/context
A2_PARTNERS = [
    ("GPX4", "GPX4 (Ferroptosis)", +1),
    ("SLC7A11", "SLC7A11 (Ferroptosis)", +1),
    ("ACSL4", "ACSL4 (Pro-ferroptosis)", 0),
    ("CSF1", "CSF1 (M2 TAM)", +1),
    ("CSF1R", "CSF1R (TAM)", +1),
    ("CD163", "CD163 (M2 TAM)", +1),
    ("MRC1", "MRC1 / CD206 (M2)", +1),
    ("VIM", "VIM (EMT)", +1),
    ("ZEB1", "ZEB1 (EMT)", +1),
    ("SNAI2", "SNAI2 (EMT)", +1),
    ("CDH1", "CDH1 (Epithelial)", -1),
]

A2_USP10_PARTNERS = [
    ("TCF4", "TCF4 (bHLH/E2-2)", +1),
    ("TCF7L2", "TCF7L2 (Wnt ctrl)", 0),
    ("GPX4", "GPX4 (Ferroptosis)", +1),
    ("SLC7A11", "SLC7A11 (Ferroptosis)", +1),
    ("ACSL4", "ACSL4 (Pro-ferroptosis)", 0),
    ("CSF1", "CSF1 (M2 TAM)", +1),
    ("CSF1R", "CSF1R (TAM)", +1),
    ("CD163", "CD163 (M2 TAM)", +1),
    ("MRC1", "MRC1 / CD206 (M2)", +1),
    ("VIM", "VIM (EMT)", +1),
    ("ZEB1", "ZEB1 (EMT)", +1),
    ("SNAI2", "SNAI2 (EMT)", +1),
    ("CDH1", "CDH1 (Epithelial)", -1),
]

A1_PARTNERS = [
    ("AXIN1", "AXIN1 (Wnt brake)", 0),
    ("AXIN2", "AXIN2 (Wnt target)", +1),
    ("CTNNB1", "CTNNB1 (beta-cat)", 0),
    ("LEF1", "LEF1 (Wnt TF)", +1),
    ("MYC", "MYC (Wnt target)", +1),
    ("CCL4", "CCL4 (cDC1 chemok.)", -1),
    ("CCL5", "CCL5 (T-cell chemok.)", -1),
    ("CXCL9", "CXCL9 (T-cell chemok.)", -1),
    ("CXCL10", "CXCL10 (T-cell chemok.)", -1),
    ("CD8A", "CD8A (CD8+ T)", -1),
    ("CD8B", "CD8B (CD8+ T)", -1),
    ("CLEC9A", "CLEC9A (cDC1)", -1),
    ("BATF3", "BATF3 (cDC1)", -1),
    ("VTCN1", "VTCN1 (B7-H4)", +1),
]

B_PARTNERS = [
    ("LATS1", "LATS1 (Hippo kinase)", -1),
    ("YAP1", "YAP1 (Hippo effector)", +1),
    ("CCN2", "CCN2 / CTGF (YAP)", +1),
    ("CCN1", "CCN1 / CYR61 (YAP)", +1),
    ("GPX4", "GPX4 (Anti-ferropt.)", +1),
    ("SLC7A11", "SLC7A11 (Anti-ferropt.)", +1),
    ("ACSL4", "ACSL4 (Pro-ferropt.)", 0),
    ("IREB2", "IREB2 (Iron/Ferropt.)", -1),
    ("PDK4", "PDK4 (Metabolism)", 0),
    ("LDHA", "LDHA (Lactate)", +1),
    ("EP300", "EP300 (Lactylation)", 0),
    ("STING1", "STING1 (cGAS-STING)", -1),
    ("CGAS", "CGAS (Innate DNA)", -1),
    ("IFIH1", "IFIH1 / MDA5", -1),
    ("IRF3", "IRF3 (IFN axis)", -1),
]

SPEC_CORE_CHECKLIST = {
    # Exact key pairs named in TASK_SPEC.md section 3 Analysis 2.2
    ("A2_TCF4", "TCF4", g) for g in ["GPX4", "SLC7A11", "CSF1", "CD163", "MRC1", "VIM", "ZEB1"]
} | {
    ("A2_TCF7L2_ctrl", "TCF7L2", g) for g in ["GPX4", "SLC7A11", "CSF1", "CD163", "MRC1", "VIM", "ZEB1"]
} | {
    ("A2_USP10", "USP10", g) for g in ["TCF4", "GPX4", "CSF1"]
} | {
    ("A1_USP10", "USP10", g) for g in ["AXIN1", "AXIN2", "CCL4", "CCL5", "CD8A", "CLEC9A", "BATF3", "VTCN1"]
} | {
    ("B_TRIM65", "TRIM65", g) for g in ["LATS1", "YAP1", "CCN2", "GPX4", "SLC7A11", "IREB2", "LDHA", "STING1"]
}


def compute_spearman_pair(df: pd.DataFrame, g1: str, g2: str) -> Tuple[int, float, float]:
    if g1 not in df.columns or g2 not in df.columns:
        return 0, np.nan, np.nan
    sub = df[[g1, g2]].dropna()
    n = len(sub)
    if n < 10:
        return n, np.nan, np.nan
    r, p = spearmanr(sub[g1], sub[g2])
    return int(n), float(r), float(p)


def fdr_stars(fdr: float) -> str:
    if not np.isfinite(fdr):
        return ""
    if fdr < 0.001:
        return "***"
    if fdr < 0.01:
        return "**"
    if fdr < 0.05:
        return "*"
    return ""


def build_correlation_table(metabric_tnbc: pd.DataFrame, tcga_tnbc: pd.DataFrame) -> pd.DataFrame:
    pair_specs = []
    for g, gl, exp in A2_PARTNERS:
        pair_specs.append(("A2_TCF4", "TCF4", "TCF4 (bHLH/E2-2)", g, gl, exp))
    for g, gl, exp in A2_PARTNERS:
        pair_specs.append(("A2_TCF7L2_ctrl", "TCF7L2", "TCF7L2 (Wnt ctrl)", g, gl, exp))
    for g, gl, exp in A2_USP10_PARTNERS:
        pair_specs.append(("A2_USP10", "USP10", "USP10", g, gl, exp))
    for g, gl, exp in A1_PARTNERS:
        pair_specs.append(("A1_USP10", "USP10", "USP10", g, gl, exp))
    for g, gl, exp in B_PARTNERS:
        pair_specs.append(("B_TRIM65", "TRIM65", "TRIM65", g, gl, exp))

    rows = []
    for branch, anchor, anchor_lbl, partner, partner_lbl, exp_sign in pair_specs:
        nm, rm, pm = compute_spearman_pair(metabric_tnbc, anchor, partner)
        nt, rt, pt = compute_spearman_pair(tcga_tnbc, anchor, partner)
        rows.append(
            {
                "branch": branch,
                "anchor": anchor,
                "anchor_label": anchor_lbl,
                "partner": partner,
                "partner_label": partner_lbl,
                "is_spec_core_pair": (branch, anchor, partner) in SPEC_CORE_CHECKLIST,
                "expected_sign": exp_sign,
                "n_metabric": nm,
                "r_metabric": rm,
                "p_metabric": pm,
                "n_tcga": nt,
                "r_tcga": rt,
                "p_tcga": pt,
            }
        )

    res = pd.DataFrame(rows)

    # Apply Benjamini-Hochberg FDR across all tested pairs within each cohort
    for suffix in ("metabric", "tcga"):
        pvals = res[f"p_{suffix}"].to_numpy(dtype=float)
        fdr = np.full_like(pvals, np.nan)
        valid = np.isfinite(pvals)
        if valid.sum() > 0:
            _, fdr_valid, _, _ = multipletests(pvals[valid], method="fdr_bh")
            fdr[valid] = fdr_valid
        res[f"fdr_{suffix}"] = fdr

    # Evaluate dual-cohort hard gate: |r| >= 0.25, FDR < 0.05, same direction in BOTH cohorts
    same_dir = (
        np.isfinite(res["r_metabric"])
        & np.isfinite(res["r_tcga"])
        & (np.sign(res["r_metabric"]) == np.sign(res["r_tcga"]))
        & (res["r_metabric"] != 0)
    )
    res["same_direction"] = same_dir
    res["pass_metabric_gate"] = (res["r_metabric"].abs() >= 0.25) & (res["fdr_metabric"] < 0.05)
    res["pass_tcga_gate"] = (res["r_tcga"].abs() >= 0.25) & (res["fdr_tcga"] < 0.05)
    res["pass_dual_cohort_gate"] = res["pass_metabric_gate"] & res["pass_tcga_gate"] & same_dir

    # Direction vs hypothesis check
    def _dir_note(row) -> str:
        if not np.isfinite(row["r_metabric"]) or not np.isfinite(row["r_tcga"]):
            return "Missing_in_cohort"
        if row["expected_sign"] == 0:
            return "Exploratory"
        both_match = (np.sign(row["r_metabric"]) == row["expected_sign"]) and (
            np.sign(row["r_tcga"]) == row["expected_sign"]
        )
        both_opp = (np.sign(row["r_metabric"]) == -row["expected_sign"]) and (
            np.sign(row["r_tcga"]) == -row["expected_sign"]
        )
        if both_match:
            return "Matches_hypothesis"
        if both_opp:
            return "OPPOSITE_to_hypothesis"
        return "Discordant_across_cohorts"

    res["hypothesis_alignment"] = res.apply(_dir_note, axis=1)
    return res


def draw_dual_heatmap_panel(
    ax: plt.Axes,
    r_mat: np.ndarray,
    fdr_mat: np.ndarray,
    row_labels: List[str],
    col_labels: List[str],
    title: str,
    group_dividers: List[float] | None = None,
    vmin: float = -0.65,
    vmax: float = 0.65,
):
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad(color="#ececec")
    im = ax.imshow(r_mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")

    n_rows, n_cols = r_mat.shape
    for i in range(n_rows):
        for j in range(n_cols):
            r = r_mat[i, j]
            fdr = fdr_mat[i, j]
            if not np.isfinite(r):
                txt = "NA"
                col = "#777777"
                fw = "normal"
            else:
                stars = fdr_stars(fdr)
                txt = f"{r:+.2f}{stars}"
                col = "white" if abs(r) >= 0.38 else "#111111"
                fw = "bold" if (abs(r) >= 0.25 and np.isfinite(fdr) and fdr < 0.05) else "normal"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.0, color=col, fontweight=fw)

    # Cell gridlines
    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(col_labels, fontsize=7.9, fontweight="bold")
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(row_labels, fontsize=8.8)
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)

    if group_dividers:
        for xd in group_dividers:
            ax.axvline(xd, color="#222222", linewidth=1.8)

    ax.set_title(title, fontweight="bold", fontsize=10.3, pad=10)
    return im


def plot_fig2_heatmap(corr_df: pd.DataFrame, n_metabric: int, n_tcga: int) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5})

    fig = plt.figure(figsize=(18.4, 9.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.92, 0.88, 0.94], wspace=0.44)

    # --- Panel A: Branch A2 (TCF4 bHLH vs TCF7L2 Wnt ctrl vs USP10) ---
    ax_a = fig.add_subplot(gs[0, 0])
    a2_genes = [g for g, _, _ in A2_PARTNERS]
    a2_labels = [gl for _, gl, _ in A2_PARTNERS]
    # 6 columns: TCF4(M, T) | TCF7L2(M, T) | USP10(M, T)
    a2_col_specs = [
        ("A2_TCF4", "r_metabric", "fdr_metabric", "TCF4(bHLH)\nMETABRIC"),
        ("A2_TCF4", "r_tcga", "fdr_tcga", "TCF4(bHLH)\nTCGA"),
        ("A2_TCF7L2_ctrl", "r_metabric", "fdr_metabric", "TCF7L2(Wnt)\nMETABRIC"),
        ("A2_TCF7L2_ctrl", "r_tcga", "fdr_tcga", "TCF7L2(Wnt)\nTCGA"),
        ("A2_USP10", "r_metabric", "fdr_metabric", "USP10\nMETABRIC"),
        ("A2_USP10", "r_tcga", "fdr_tcga", "USP10\nTCGA"),
    ]
    r_a = np.full((len(a2_genes), len(a2_col_specs)), np.nan)
    f_a = np.full((len(a2_genes), len(a2_col_specs)), np.nan)
    for i, g in enumerate(a2_genes):
        for j, (br, rcol, fcol, _) in enumerate(a2_col_specs):
            m = corr_df[(corr_df["branch"] == br) & (corr_df["partner"] == g)]
            if not m.empty:
                r_a[i, j] = m.iloc[0][rcol]
                f_a[i, j] = m.iloc[0][fcol]

    im = draw_dual_heatmap_panel(
        ax_a,
        r_a,
        f_a,
        row_labels=a2_labels,
        col_labels=[c[3] for c in a2_col_specs],
        title="A. Route A2: TCF4 (6925) vs TCF7L2 (6934) & USP10",
        group_dividers=[1.5, 3.5],
    )

    # --- Panel B: Branch A1 (USP10 vs Axin1/Wnt & Immune Exclusion) ---
    ax_b = fig.add_subplot(gs[0, 1])
    a1_sub = corr_df[corr_df["branch"] == "A1_USP10"].reset_index(drop=True)
    r_b = a1_sub[["r_metabric", "r_tcga"]].to_numpy(dtype=float)
    f_b = a1_sub[["fdr_metabric", "fdr_tcga"]].to_numpy(dtype=float)
    draw_dual_heatmap_panel(
        ax_b,
        r_b,
        f_b,
        row_labels=a1_sub["partner_label"].tolist(),
        col_labels=["USP10\nMETABRIC", "USP10\nTCGA"],
        title="B. Route A1: USP10 vs Wnt / Immune",
    )

    # --- Panel C: Branch B (TRIM65 vs Hippo / Ferroptosis / Lactate / STING) ---
    ax_c = fig.add_subplot(gs[0, 2])
    b_sub = corr_df[corr_df["branch"] == "B_TRIM65"].reset_index(drop=True)
    r_c = b_sub[["r_metabric", "r_tcga"]].to_numpy(dtype=float)
    f_c = b_sub[["fdr_metabric", "fdr_tcga"]].to_numpy(dtype=float)
    draw_dual_heatmap_panel(
        ax_c,
        r_c,
        f_c,
        row_labels=b_sub["partner_label"].tolist(),
        col_labels=["TRIM65\nMETABRIC", "TRIM65\nTCGA"],
        title="C. Route B: TRIM65 vs Hippo / Ferropt.",
    )

    # Shared colorbar at bottom
    cbar_ax = fig.add_axes([0.28, 0.025, 0.44, 0.022])
    cbar = fig.colorbar(im, cax=cbar_ax, orientation="horizontal")
    cbar.set_label(
        "Spearman r  (Bold = |r| >= 0.25 & BH-FDR < 0.05;  * FDR<0.05, ** FDR<0.01, *** FDR<0.001)",
        fontsize=9.5,
        fontweight="bold",
    )

    fig.suptitle(
        f"Fig 2. Dual-Cohort TNBC Mechanistic Correlation Audit  "
        f"[METABRIC TNBC n={n_metabric} vs. TCGA-BRCA Basal/TNBC n={n_tcga}]",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(top=0.89, bottom=0.12, left=0.10, right=0.98)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "Fig2_ThreeBranch_DualCohort_Heatmap.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "Fig2_ThreeBranch_DualCohort_Heatmap.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    metabric = pd.read_parquet(PROC_DIR / "brca_metabric.parquet")
    tcga = pd.read_parquet(PROC_DIR / "brca_tcga_pan_can_atlas_2018.parquet")

    m_tnbc = metabric[metabric["is_TNBC"] == True].copy()
    t_tnbc = tcga[tcga["is_TNBC"] == True].copy()

    corr_df = build_correlation_table(m_tnbc, t_tnbc)
    corr_df.to_csv(PROC_DIR / "three_branch_correlations.csv", index=False)

    print(f"\n=== Dual-Cohort Correlation Summary (METABRIC TNBC n={len(m_tnbc)}, TCGA Basal n={len(t_tnbc)}) ===")
    disp_cols = [
        "branch",
        "anchor_label",
        "partner",
        "r_metabric",
        "fdr_metabric",
        "r_tcga",
        "fdr_tcga",
        "pass_dual_cohort_gate",
        "hypothesis_alignment",
    ]
    core_view = corr_df[corr_df["is_spec_core_pair"]][disp_cols].copy()
    for c in ("r_metabric", "r_tcga"):
        core_view[c] = core_view[c].round(3)
    for c in ("fdr_metabric", "fdr_tcga"):
        core_view[c] = core_view[c].map(lambda x: f"{x:.2e}" if np.isfinite(x) else "NA")
    print(core_view.to_string(index=False))

    print("\n=== ALL Pairs Passing Dual-Cohort Hard Gate (|r|>=0.25, FDR<0.05, Same Dir) ===")
    passed = corr_df[corr_df["pass_dual_cohort_gate"]][disp_cols].copy()
    if passed.empty:
        print("  NONE of the tested pairs passed the dual-cohort hard gate!")
    else:
        for c in ("r_metabric", "r_tcga"):
            passed[c] = passed[c].round(3)
        print(passed.to_string(index=False))

    plot_fig2_heatmap(corr_df, n_metabric=len(m_tnbc), n_tcga=len(t_tnbc))
    print(f"\nSaved Fig2_ThreeBranch_DualCohort_Heatmap.png/.pdf to {FIG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
