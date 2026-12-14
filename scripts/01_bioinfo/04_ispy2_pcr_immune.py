#!/usr/bin/env python3
"""
Module 2.3: I-SPY2 (GSE194040) Baseline Immune Correlates & pCR Verification.

Strictly adheres to Scientific Red Lines:
  - Red Line 1: Separates TCF4 (bHLH/E2-2, 6925) and TCF7L2 (Wnt, 6934).
  - Red Line 3: Explicitly notes I-SPY2 (GSE194040) is a NEOADJUVANT CHEMOTHERAPY +/-
    TARGETED/IMMUNOTHERAPY (incl. pembrolizumab) cohort with NO radiotherapy arm.
    Used exclusively to test baseline immune-cold phenotype and pCR associations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import mannwhitneyu, spearmanr
from statsmodels.stats.multitest import multipletests

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "figures"

PCR_GENES = [
    ("USP10", "USP10"),
    ("TCF4", "TCF4 (bHLH/E2-2)"),
    ("TRIM65", "TRIM65"),
    ("TCF7L2", "TCF7L2 (Wnt ctrl)"),
]

IMMUNE_CORE = ["CD8A", "CCL4", "CCL5", "CSF1", "GPX4"]
IMMUNE_EXTENDED = [
    "CD8A",
    "CCL4",
    "CCL5",
    "CSF1",
    "GPX4",
    "SLC7A11",
    "CD163",
    "MRC1",
    "VIM",
    "ZEB1",
    "AXIN1",
    "AXIN2",
    "CLEC9A",
    "BATF3",
    "VTCN1",
    "LATS1",
    "YAP1",
    "CCN2",
    "LDHA",
    "STING1",
]


def fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "NA"
    if p < 1e-4:
        return f"{p:.2e}"
    if p < 0.001:
        return f"{p:.4f}"
    return f"{p:.3f}"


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


def evaluate_pcr_group(df: pd.DataFrame, subset_name: str) -> List[Dict]:
    rows = []
    for gene, glabel in PCR_GENES:
        if gene not in df.columns:
            continue
        sub = df[[gene, "pCR_bin"]].dropna().copy()
        n_total = len(sub)
        g0 = sub.loc[sub["pCR_bin"] == 0, gene].to_numpy(dtype=float)
        g1 = sub.loc[sub["pCR_bin"] == 1, gene].to_numpy(dtype=float)
        if len(g0) < 3 or len(g1) < 3:
            rows.append(
                {
                    "subset": subset_name,
                    "gene": gene,
                    "gene_label": glabel,
                    "n_total": n_total,
                    "n_non_pCR": len(g0),
                    "n_pCR": len(g1),
                    "med_non_pCR": np.nan,
                    "med_pCR": np.nan,
                    "delta_median": np.nan,
                    "mwu_P": np.nan,
                    "OR_per_SD": np.nan,
                    "OR_CI95_lo": np.nan,
                    "OR_CI95_hi": np.nan,
                    "logit_P": np.nan,
                }
            )
            continue

        _, mwu_p = mannwhitneyu(g1, g0, alternative="two-sided")

        # Univariate Logistic Regression (pCR ~ standardized Gene_z)
        sd = float(sub[gene].std(ddof=0))
        z = (sub[gene] - sub[gene].mean()) / (sd if sd > 1e-9 else 1.0)
        X = sm.add_constant(z)
        y = sub["pCR_bin"].astype(float)
        or_val, or_lo, or_hi, logit_p = np.nan, np.nan, np.nan, np.nan
        try:
            model = sm.Logit(y, X).fit(disp=False, maxiter=200)
            beta = float(model.params.iloc[1])
            ci = model.conf_int().iloc[1]
            or_val = float(np.exp(beta))
            or_lo = float(np.exp(ci.iloc[0]))
            or_hi = float(np.exp(ci.iloc[1]))
            logit_p = float(model.pvalues.iloc[1])
        except Exception:
            pass

        rows.append(
            {
                "subset": subset_name,
                "gene": gene,
                "gene_label": glabel,
                "n_total": int(n_total),
                "n_non_pCR": int(len(g0)),
                "n_pCR": int(len(g1)),
                "med_non_pCR": round(float(np.median(g0)), 4),
                "med_pCR": round(float(np.median(g1)), 4),
                "delta_median": round(float(np.median(g1) - np.median(g0)), 4),
                "mwu_P": float(mwu_p),
                "OR_per_SD": or_val,
                "OR_CI95_lo": or_lo,
                "OR_CI95_hi": or_hi,
                "logit_P": logit_p,
            }
        )
    return rows


def evaluate_immune_correlations(df: pd.DataFrame, subset_name: str) -> pd.DataFrame:
    rows = []
    for anchor, anchor_lbl in PCR_GENES:
        if anchor not in df.columns:
            continue
        for partner in IMMUNE_EXTENDED:
            if partner not in df.columns:
                continue
            sub = df[[anchor, partner]].dropna()
            if len(sub) < 10:
                continue
            r, p = spearmanr(sub[anchor], sub[partner])
            rows.append(
                {
                    "subset": subset_name,
                    "anchor": anchor,
                    "anchor_label": anchor_lbl,
                    "partner": partner,
                    "is_core_5": partner in IMMUNE_CORE,
                    "n": int(len(sub)),
                    "spearman_r": float(r),
                    "p_value": float(p),
                }
            )
    out = pd.DataFrame(rows)
    if not out.empty:
        _, fdr, _, _ = multipletests(out["p_value"].to_numpy(), method="fdr_bh")
        out["fdr"] = fdr
    return out


def plot_fig3_ispy2(
    tnbc_df: pd.DataFrame,
    pembro_tnbc_df: pd.DataFrame,
    pcr_df: pd.DataFrame,
    corr_tnbc_df: pd.DataFrame,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig = plt.figure(figsize=(16.8, 9.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.05], hspace=0.45, wspace=0.30)

    primary_3 = [("USP10", "USP10"), ("TCF4", "TCF4 (bHLH/E2-2)"), ("TRIM65", "TRIM65")]
    rng = np.random.default_rng(42)

    # Row 1: Box+strip plots in I-SPY2 TNBC All Arms (3 genes)
    # Row 2 cols 0-1: Box+strip plots in I-SPY2 TNBC Pembrolizumab Arm (combined 3 genes side-by-side)
    # Row 2 col 2: Spearman correlation heatmap (Core 5 immune/ferroptosis genes)
    # Actually cleaner layout:
    # Row 1 (cols 0,1,2): TNBC All Arms (n=...) for USP10, TCF4(bHLH), TRIM65
    # Row 2 (cols 0,1):   TNBC Pembro Arm (n=...) for USP10, TCF4(bHLH), TRIM65 in a 3-group grouped panel
    # Row 2 (col 2):      Heatmap of 4 anchors vs 5 core markers in TNBC All Arms
    # Wait: even cleaner: 3 columns x 2 rows where Row 1 = TNBC All Arms (3 panels),
    # Row 2 cols 0-1 = TNBC Pembro Arm (3 mini subplots via subgridspec), Row 2 col 2 = Heatmap!
    for idx, (gene, glabel) in enumerate(primary_3):
        ax = fig.add_subplot(gs[0, idx])
        sub = tnbc_df[[gene, "pCR_bin"]].dropna()
        v0 = sub.loc[sub["pCR_bin"] == 0, gene].to_numpy()
        v1 = sub.loc[sub["pCR_bin"] == 1, gene].to_numpy()
        stat = pcr_df[(pcr_df["subset"] == "TNBC_All_Arms") & (pcr_df["gene"] == gene)].iloc[0]

        bp = ax.boxplot(
            [v0, v1],
            positions=[0, 1],
            widths=0.46,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color="#111111", linewidth=1.8),
        )
        bp["boxes"][0].set_facecolor("#5dade2")
        bp["boxes"][0].set_alpha(0.55)
        bp["boxes"][1].set_facecolor("#e74c3c")
        bp["boxes"][1].set_alpha(0.55)

        for x0, vals, col in [(0, v0, "#2471a3"), (1, v1, "#b03a2e")]:
            jit = rng.normal(x0, 0.065, size=len(vals))
            ax.scatter(jit, vals, s=11, alpha=0.45, color=col, edgecolors="none", zorder=3)

        y_min, y_max = float(sub[gene].min()), float(sub[gene].max())
        yr = max(y_max - y_min, 1.0)
        ax.set_ylim(y_min - 0.08 * yr, y_max + 0.30 * yr)

        ann = (
            f"MWU P = {fmt_p(stat['mwu_P'])}\n"
            f"OR/SD = {stat['OR_per_SD']:.2f} ({stat['OR_CI95_lo']:.2f}-{stat['OR_CI95_hi']:.2f})"
        )
        ax.text(
            0.5,
            0.97,
            ann,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=8.3,
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#cccccc", alpha=0.92),
        )
        ax.set_xticks([0, 1])
        ax.set_xticklabels([f"non-pCR\n(n={len(v0)})", f"pCR\n(n={len(v1)})"], fontweight="bold")
        ax.set_ylabel(f"{glabel} Expression" if idx == 0 else f"{glabel} Expr.", fontweight="bold")
        letter = ["A", "B", "C"][idx]
        ax.set_title(f"{letter}. TNBC All Arms: {glabel}", fontweight="bold", pad=8)
        ax.grid(axis="y", linestyle=":", alpha=0.4)

    # Row 2 left (cols 0-1): TNBC Pembrolizumab Arm (3 subpanels)
    gs_pembro = gs[1, 0:2].subgridspec(1, 3, wspace=0.32)
    for idx, (gene, glabel) in enumerate(primary_3):
        ax = fig.add_subplot(gs_pembro[0, idx])
        sub = pembro_tnbc_df[[gene, "pCR_bin"]].dropna()
        v0 = sub.loc[sub["pCR_bin"] == 0, gene].to_numpy()
        v1 = sub.loc[sub["pCR_bin"] == 1, gene].to_numpy()
        stat = pcr_df[(pcr_df["subset"] == "TNBC_Pembro_Arm") & (pcr_df["gene"] == gene)].iloc[0]

        bp = ax.boxplot(
            [v0, v1],
            positions=[0, 1],
            widths=0.46,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color="#111111", linewidth=1.8),
        )
        bp["boxes"][0].set_facecolor("#85929e")
        bp["boxes"][0].set_alpha(0.55)
        bp["boxes"][1].set_facecolor("#27ae60")
        bp["boxes"][1].set_alpha(0.55)

        for x0, vals, col in [(0, v0, "#34495e"), (1, v1, "#1e8449")]:
            jit = rng.normal(x0, 0.065, size=len(vals))
            ax.scatter(jit, vals, s=22, alpha=0.72, color=col, edgecolors="white", linewidths=0.3, zorder=3)

        y_min, y_max = float(sub[gene].min()), float(sub[gene].max())
        yr = max(y_max - y_min, 1.0)
        ax.set_ylim(y_min - 0.10 * yr, y_max + 0.36 * yr)

        or_str = (
            f"OR={stat['OR_per_SD']:.2f} ({stat['OR_CI95_lo']:.2f}-{stat['OR_CI95_hi']:.2f})"
            if np.isfinite(stat["OR_per_SD"])
            else "OR=NA"
        )
        ann = f"MWU P = {fmt_p(stat['mwu_P'])}\n{or_str}"
        ax.text(
            0.5,
            0.97,
            ann,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="#cccccc", alpha=0.92),
        )
        ax.set_xticks([0, 1])
        ax.set_xticklabels([f"non-pCR\n(n={len(v0)})", f"pCR\n(n={len(v1)})"], fontsize=8.4, fontweight="bold")
        ax.set_ylabel(f"{glabel} Expr." if idx == 0 else "", fontweight="bold")
        letter = ["D", "E", "F"][idx]
        ax.set_title(f"{letter}. TNBC Pembro Arm: {glabel}", fontweight="bold", fontsize=9.4, pad=8)
        ax.grid(axis="y", linestyle=":", alpha=0.4)

    # Row 2 right (col 2): Spearman Correlation Heatmap in I-SPY2 TNBC
    ax_hm = fig.add_subplot(gs[1, 2])
    anchors = [g for g, _ in PCR_GENES]
    anchor_labels = ["USP10", "TCF4\n(bHLH)", "TRIM65", "TCF7L2\n(Wnt)"]
    r_mat = np.full((len(IMMUNE_CORE), len(anchors)), np.nan)
    f_mat = np.full((len(IMMUNE_CORE), len(anchors)), np.nan)
    for i, partner in enumerate(IMMUNE_CORE):
        for j, anchor in enumerate(anchors):
            m = corr_tnbc_df[(corr_tnbc_df["anchor"] == anchor) & (corr_tnbc_df["partner"] == partner)]
            if not m.empty:
                r_mat[i, j] = m.iloc[0]["spearman_r"]
                f_mat[i, j] = m.iloc[0]["fdr"]

    im = ax_hm.imshow(r_mat, cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto")
    for i in range(len(IMMUNE_CORE)):
        for j in range(len(anchors)):
            r = r_mat[i, j]
            fdr = f_mat[i, j]
            if np.isfinite(r):
                txt = f"{r:+.2f}{fdr_stars(fdr)}"
                col = "white" if abs(r) >= 0.35 else "#111111"
                fw = "bold" if (abs(r) >= 0.25 and fdr < 0.05) else "normal"
            else:
                txt, col, fw = "NA", "#777777", "normal"
            ax_hm.text(j, i, txt, ha="center", va="center", fontsize=8.4, color=col, fontweight=fw)

    ax_hm.set_xticks(np.arange(len(anchors)))
    ax_hm.set_xticklabels(anchor_labels, fontsize=8.4, fontweight="bold")
    ax_hm.set_yticks(np.arange(len(IMMUNE_CORE)))
    ax_hm.set_yticklabels(IMMUNE_CORE, fontsize=9.0, fontweight="bold")
    ax_hm.set_xticks(np.arange(-0.5, len(anchors), 1), minor=True)
    ax_hm.set_yticks(np.arange(-0.5, len(IMMUNE_CORE), 1), minor=True)
    ax_hm.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
    ax_hm.tick_params(which="minor", bottom=False, left=False)
    ax_hm.set_title(
        f"G. I-SPY2 TNBC Immune/Ferropt. Corr (n={len(tnbc_df)})", fontweight="bold", fontsize=9.5, pad=8
    )
    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04)
    cbar.set_label("Spearman r (* FDR<0.05)", fontsize=8.2)

    fig.suptitle(
        "Fig 3. I-SPY2 (GSE194040) Neoadjuvant pCR & Baseline Immune Correlates  "
        "[Neoadjuvant Chemo +/- Targeted/Pembrolizumab; NO Radiotherapy Arm]",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "Fig3_ISPY2_pCR_Immune.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "Fig3_ISPY2_pCR_Immune.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    df = pd.read_parquet(PROC_DIR / "ispy2_gse194040.parquet")

    tnbc_all = df[df["is_TNBC"] == True].copy()
    tnbc_pembro = df[(df["is_TNBC"] == True) & (df["is_Pembro"] == True)].copy()
    pembro_all = df[df["is_Pembro"] == True].copy()

    pcr_rows = (
        evaluate_pcr_group(tnbc_all, "TNBC_All_Arms")
        + evaluate_pcr_group(tnbc_pembro, "TNBC_Pembro_Arm")
        + evaluate_pcr_group(pembro_all, "All_Subtypes_Pembro_Arm")
    )
    pcr_df = pd.DataFrame(pcr_rows)
    pcr_df.to_csv(PROC_DIR / "ispy2_pcr_stats.csv", index=False)

    corr_tnbc = evaluate_immune_correlations(tnbc_all, "TNBC_All_Arms")
    corr_pembro = evaluate_immune_correlations(tnbc_pembro, "TNBC_Pembro_Arm")
    corr_all = pd.concat([corr_tnbc, corr_pembro], ignore_index=True)
    corr_all.to_csv(PROC_DIR / "ispy2_immune_corr.csv", index=False)

    print("\n=== I-SPY2 (GSE194040 — NO RT Arm) pCR Association Stats ===")
    print(
        pcr_df[
            ["subset", "gene_label", "n_non_pCR", "n_pCR", "delta_median", "mwu_P", "OR_per_SD", "OR_CI95_lo", "OR_CI95_hi", "logit_P"]
        ].to_string(index=False)
    )

    print("\n=== I-SPY2 TNBC Core-5 Immune/Ferroptosis Spearman Correlations ===")
    core5 = corr_tnbc[corr_tnbc["is_core_5"]].copy()
    core5["spearman_r"] = core5["spearman_r"].round(3)
    print(core5[["anchor_label", "partner", "n", "spearman_r", "p_value", "fdr"]].to_string(index=False))

    plot_fig3_ispy2(tnbc_all, tnbc_pembro, pcr_df, corr_tnbc)
    print(f"\nSaved Fig3_ISPY2_pCR_Immune.png/.pdf to {FIG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
