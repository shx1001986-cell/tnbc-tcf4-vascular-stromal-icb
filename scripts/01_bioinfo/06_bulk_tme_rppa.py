#!/usr/bin/env python3
"""
Module W2-2: Tri-Cohort Bulk TME Immune/EMT/Ferroptosis Scoring (ssGSEA + Z-score)
             + I-SPY2 Pembrolizumab ROC + I-SPY2 Paired RPPA Proteomics (GSE196093).

Strictly adheres to Scientific Red Lines:
  - Red Line 1: Separates TCF4 (bHLH/E2-2, 6925) and TCF7L2 (Wnt, 6934) side-by-side.
  - Red Line 2: 100% real public cohorts (METABRIC, TCGA-BRCA, I-SPY2 GSE194040 + GSE196093 RPPA).
  - Red Line 3: Explicitly notes I-SPY2 is neoadjuvant chemo +/- targeted/pembro (NO RT arm).
"""

from __future__ import annotations

import gzip
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gseapy as gp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, roc_curve
from statsmodels.stats.multitest import multipletests

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "figures"

CBIO_API = "https://www.cbioportal.org/api"
GSE196093_MATRIX_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE196nnn/GSE196093/matrix/"
    "GSE196093_series_matrix.txt.gz"
)
GSE194040_EXPR_PATH = (
    RAW_DIR
    / "gse194040"
    / "GSE194040_ISPY2ResID_AgilentGeneExp_990_FrshFrzn_meanCol_geneLevel_n988.txt.gz"
)

# Canonical curated signatures (Hallmark EMT core + exact TASK_SPEC_Week2 gene lists)
SIGNATURES: Dict[str, List[str]] = {
    "EMT_Score": [
        # Core MSigDB HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION canonical mesenchymal markers
        "VIM", "ZEB1", "ZEB2", "SNAI1", "SNAI2", "TWIST1", "CDH2", "FN1",
        "COL1A1", "COL1A2", "COL3A1", "COL5A1", "COL5A2", "COL6A1", "COL6A2",
        "LOX", "LOXL1", "LOXL2", "MMP2", "MMP14", "FAP", "POSTN", "SPARC",
        "THY1", "ACTA2", "TAGLN", "SERPINE1", "TGFBI", "TNC", "VCAN",
        "LUM", "DCN", "PDGFRB", "ITGB1", "ITGA5", "CTHRC1", "TIMP1", "FBN1",
    ],
    "M2_TAM_Score": [
        "CSF1R", "CD163", "MRC1", "MSR1", "VSIG4", "CD68", "TGFB1",
    ],
    "CD8_T_Score": [
        "CD8A", "CD8B", "GZMA", "GZMB", "GZMK", "PRF1", "NKG7", "IFNG", "CCL5",
    ],
    "IFN_Gamma_Score": [
        "IFNG", "STAT1", "CXCL9", "CXCL10", "IDO1", "HLA-DRA", "CCR5",
        "GBP1", "IRF1", "TAP1", "PSMB9", "CIITA",
    ],
    "Ferropt_Pro": ["ACSL4", "LPCAT3", "TFRC"],
    "Ferropt_Anti": ["GPX4", "SLC7A11", "FTH1"],
}

ALL_SIG_GENES = sorted({g for gl in SIGNATURES.values() for g in gl})
ANCHOR_GENES = ["TCF4", "TCF7L2", "USP10"]


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": "project_tnbc_rt/2.0 (academic-research; python-requests)"})
    return s


def http_req(session: requests.Session, method: str, url: str, retries: int = 5, timeout: int = 90, **kw):
    last_exc = None
    for att in range(1, retries + 1):
        try:
            r = session.request(method, url, timeout=timeout, **kw)
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(2 ** att, 20))
                continue
            r.raise_for_status()
            return r
        except Exception as e:
            last_exc = e
            if "NameResolutionError" in str(e) or "getaddrinfo failed" in str(e):
                raise RuntimeError(f"DNS unavailable for {url}: {e}") from e
            time.sleep(min(2 ** att, 15))
    raise RuntimeError(f"HTTP {method} {url} failed: {last_exc}")


def download_cached(session: requests.Session, url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024:
        print(f"  [Cache] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
        return dest
    print(f"  [Download] {url} -> {dest.name} ...")
    with http_req(session, "GET", url, stream=True, timeout=180) as r:
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
    print(f"  [Saved] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
    return dest


def fetch_cbioportal_sig_genes(
    session: requests.Session,
    study_id: str,
    mrna_profile_id: str,
    sample_list_id: str,
    genes: List[str],
    cache_path: Path,
) -> pd.DataFrame:
    """Fetch all signature genes from cBioPortal API (cached to parquet for fast reruns)."""
    if cache_path.exists():
        print(f"  [Cache] Loading {cache_path.name}")
        return pd.read_parquet(cache_path)

    print(f"  [cBioPortal] Resolving {len(genes)} signature genes for {study_id}...")
    ginfo = http_req(
        session,
        "POST",
        f"{CBIO_API}/genes/fetch",
        params={"geneIdType": "HUGO_GENE_SYMBOL"},
        json=genes,
    ).json()
    eid_to_sym = {int(x["entrezGeneId"]): str(x["hugoGeneSymbol"]) for x in ginfo}
    eids = sorted(eid_to_sym.keys())

    # Fetch in batches of 20
    recs = []
    for i in range(0, len(eids), 20):
        batch = eids[i : i + 20]
        r = http_req(
            session,
            "POST",
            f"{CBIO_API}/molecular-profiles/{mrna_profile_id}/molecular-data/fetch",
            params={"projection": "SUMMARY"},
            json={"sampleListId": sample_list_id, "entrezGeneIds": batch},
        )
        recs.extend(r.json())

    df = pd.DataFrame(recs)
    df["gene"] = df["entrezGeneId"].map(eid_to_sym)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    wide = df.pivot_table(index="sampleId", columns="gene", values="value", aggfunc="mean")
    mx = float(np.nanmax(wide.to_numpy()))
    mn = float(np.nanmin(wide.to_numpy()))
    if mx > 100.0 and mn >= -1e-6:
        wide = np.log2(np.clip(wide, 0.0, None) + 1.0)
    wide.to_parquet(cache_path)
    print(f"  [Saved] {cache_path.name}: shape={wide.shape}")
    return wide


def extract_ispy2_sig_genes(genes: List[str], cache_path: Path) -> pd.DataFrame:
    """Extract signature genes from already-cached GSE194040 Agilent gene-level matrix."""
    if cache_path.exists():
        print(f"  [Cache] Loading {cache_path.name}")
        return pd.read_parquet(cache_path)

    print(f"  [I-SPY2] Extracting {len(genes)} signature genes from cached GSE194040 matrix...")
    raw = pd.read_csv(GSE194040_EXPR_PATH, sep="\t", index_col=0, low_memory=False)
    lookup = {str(g).strip().upper(): g for g in raw.index}
    out = {}
    for g in genes:
        gu = g.upper()
        if gu in lookup:
            row = raw.loc[lookup[gu]]
            if isinstance(row, pd.DataFrame):
                row = row.mean(axis=0)
            out[g] = pd.to_numeric(row, errors="coerce")
    wide = pd.DataFrame(out)
    wide.index = wide.index.astype(str).str.strip()
    wide.index.name = "expr_sample_id"
    wide.to_parquet(cache_path)
    print(f"  [Saved] {cache_path.name}: shape={wide.shape}")
    return wide


def compute_tme_scores(expr_df: pd.DataFrame, cohort_label: str) -> pd.DataFrame:
    """
    Compute the 5 required TME / Ferroptosis scores on a TNBC sample x gene matrix:
      1. EMT_Score (Z-score + ssGSEA cross-check)
      2. M2_TAM_Score (Z-score + ssGSEA cross-check)
      3. CD8_T_Score (Z-score + ssGSEA cross-check)
      4. IFN_Gamma_Score (Z-score + ssGSEA cross-check)
      5. Ferroptosis_Sensitivity_Score = mean(Z(ACSL4, LPCAT3, TFRC)) - mean(Z(GPX4, SLC7A11, FTH1))
    """
    # Standardize each gene across samples in the TNBC cohort
    z_df = (expr_df - expr_df.mean(axis=0)) / expr_df.std(axis=0, ddof=0).replace(0, np.nan)

    scores = pd.DataFrame(index=expr_df.index)
    for sname in ["EMT_Score", "M2_TAM_Score", "CD8_T_Score", "IFN_Gamma_Score"]:
        present = [g for g in SIGNATURES[sname] if g in z_df.columns and z_df[g].notna().sum() > 10]
        scores[sname] = z_df[present].mean(axis=1)
        print(f"    [{cohort_label}] {sname}: {len(present)}/{len(SIGNATURES[sname])} genes present")

    pro_g = [g for g in SIGNATURES["Ferropt_Pro"] if g in z_df.columns]
    anti_g = [g for g in SIGNATURES["Ferropt_Anti"] if g in z_df.columns]
    scores["Ferroptosis_Sensitivity_Score"] = z_df[pro_g].mean(axis=1) - z_df[anti_g].mean(axis=1)
    print(f"    [{cohort_label}] Ferroptosis_Sensitivity_Score: Pro={pro_g}, Anti={anti_g}")

    # Cross-check with gseapy.ssgsea on positive-arm signatures
    try:
        gene_sets_ss = {
            k: [g for g in SIGNATURES[k] if g in expr_df.columns]
            for k in ["EMT_Score", "M2_TAM_Score", "CD8_T_Score", "IFN_Gamma_Score"]
        }
        ss_in = expr_df.dropna(axis=1, how="all").T.fillna(0.0)
        ss_res = gp.ssgsea(
            data=ss_in,
            gene_sets=gene_sets_ss,
            outdir=None,
            min_size=3,
            max_size=500,
            sample_norm_method="rank",
            no_plot=True,
            verbose=False,
        )
        ss_wide = ss_res.res2d.pivot(index="Name", columns="Term", values="NES").astype(float)
        ss_wide = ss_wide.reindex(expr_df.index)
        for k in gene_sets_ss:
            if k in ss_wide.columns:
                scores[f"{k}_ssGSEA"] = ss_wide[k]
                rc = float(scores[k].corr(ss_wide[k], method="spearman"))
                print(f"    [{cohort_label}] Z-score vs ssGSEA concordance ({k}): r={rc:.3f}")
    except Exception as e:
        print(f"    [{cohort_label}] Note: gseapy ssGSEA check skipped ({e}); using Z-score signatures.")

    return scores


def bootstrap_auc_ci(y_true: np.ndarray, y_score: np.ndarray, n_boot: int = 1000, seed: int = 42) -> Tuple[float, float, float]:
    auc = float(roc_auc_score(y_true, y_score))
    rng = np.random.default_rng(seed)
    boots = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        boots.append(roc_auc_score(yt, y_score[idx]))
    lo, hi = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))) if len(boots) >= 20 else (np.nan, np.nan)
    return auc, lo, hi


def parse_gse196093_rppa(session: requests.Session) -> pd.DataFrame:
    """
    Download and parse I-SPY2 RPPA dataset GSE196093 (736 patients x 139 protein/phosphoprotein endpoints)
    from NCBI GEO series_matrix.txt.gz.
    """
    print("\n[Step 3] Downloading & parsing I-SPY2 RPPA Proteomics (GSE196093)...")
    rppa_gz = download_cached(
        session, GSE196093_MATRIX_URL, RAW_DIR / "gse196093" / "GSE196093_series_matrix.txt.gz"
    )

    sample_acc: List[str] = []
    sample_titles: List[str] = []
    char_rows: List[List[str]] = []
    table_lines: List[str] = []
    in_table = False

    with gzip.open(rppa_gz, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            raw_line = line.rstrip("\r\n")
            if raw_line.startswith("!series_matrix_table_begin"):
                in_table = True
                continue
            if raw_line.startswith("!series_matrix_table_end"):
                in_table = False
                continue
            if in_table:
                table_lines.append(raw_line)
            else:
                if raw_line.startswith("!Sample_geo_accession"):
                    sample_acc = [x.strip('"') for x in raw_line.split("\t")[1:]]
                elif raw_line.startswith("!Sample_title"):
                    sample_titles = [x.strip('"') for x in raw_line.split("\t")[1:]]
                elif raw_line.startswith("!Sample_characteristics_ch1"):
                    char_rows.append([x.strip('"') for x in raw_line.split("\t")[1:]])

    n_s = len(sample_acc)
    meta_recs = [
        {"rppa_gsm": sample_acc[i], "rppa_title": sample_titles[i] if i < len(sample_titles) else ""}
        for i in range(n_s)
    ]
    for row in char_rows:
        for i in range(min(n_s, len(row))):
            cell = row[i].strip()
            if ":" in cell:
                k, v = cell.split(":", 1)
                meta_recs[i][k.strip().lower()] = v.strip()
    meta_df = pd.DataFrame(meta_recs)

    import io
    mat_df = pd.read_csv(io.StringIO("\n".join(table_lines)), sep="\t", index_col=0)
    mat_df.columns = [str(c).strip('"') for c in mat_df.columns]
    mat_df.index = [str(x).strip('"') for x in mat_df.index]
    print(f"  GSE196093 RPPA matrix parsed: endpoints={mat_df.shape[0]}, samples={mat_df.shape[1]}")
    print(f"  GSE196093 metadata columns: {list(meta_df.columns)}")
    print(f"  Example RPPA titles: {meta_df['rppa_title'].head(4).tolist()}")
    print(f"  Example RPPA endpoints: {list(mat_df.index[:8])}")

    # Transpose to samples x endpoints and attach patient ID
    rppa_t = mat_df.T.apply(pd.to_numeric, errors="coerce")
    rppa_t.index.name = "rppa_gsm"
    full = meta_df.merge(rppa_t.reset_index(), on="rppa_gsm", how="inner")

    # Extract numeric I-SPY2 patient ID (matches GSE194040 expr_sample_id / patient id)
    def _extract_pid(row) -> Optional[str]:
        for col in ["patient id", "rppa_title", "patient_id", "ispy2 id"]:
            if col in row and pd.notna(row[col]):
                m = re.search(r"(\d{4,})", str(row[col]))
                if m:
                    return m.group(1)
        return None

    full["ispy2_pid"] = full.apply(_extract_pid, axis=1)
    return full


def fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "NA"
    if p < 1e-4:
        return f"{p:.2e}"
    if p < 0.001:
        return f"{p:.4f}"
    return f"{p:.3f}"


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


def plot_fig5(
    tme_corr_df: pd.DataFrame,
    pembro_roc_curves: Dict[str, Tuple[np.ndarray, np.ndarray, float, float, float]],
    roc_subtitle: str,
    rppa_tcf4_top: pd.DataFrame,
    rppa_usp10_top: pd.DataFrame,
    n_rppa_tnbc: int,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig = plt.figure(figsize=(16.8, 12.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], hspace=0.40, wspace=0.42)

    # --- Panel A: Tri-Cohort TME & Ferroptosis Correlation Heatmap (TCF4 vs TCF7L2 vs USP10) ---
    ax_a = fig.add_subplot(gs[0, 0])
    score_order = [
        ("EMT_Score", "EMT Score\n(Hallmark)"),
        ("M2_TAM_Score", "M2-TAM Score\n(CSF1R/CD163/MRC1)"),
        ("CD8_T_Score", "CD8+ T Score"),
        ("IFN_Gamma_Score", "IFN-gamma Score"),
        ("Ferroptosis_Sensitivity_Score", "Ferroptosis\nSensitivity"),
    ]
    col_defs = [
        ("TCF4", "METABRIC_TNBC", "TCF4\nMETABRIC"),
        ("TCF4", "TCGA_Basal", "TCF4\nTCGA"),
        ("TCF4", "ISPY2_TNBC", "TCF4\nI-SPY2"),
        ("TCF7L2", "METABRIC_TNBC", "TCF7L2\nMETABRIC"),
        ("TCF7L2", "TCGA_Basal", "TCF7L2\nTCGA"),
        ("TCF7L2", "ISPY2_TNBC", "TCF7L2\nI-SPY2"),
        ("USP10", "METABRIC_TNBC", "USP10\nMETABRIC"),
        ("USP10", "TCGA_Basal", "USP10\nTCGA"),
        ("USP10", "ISPY2_TNBC", "USP10\nI-SPY2"),
    ]
    r_mat = np.full((len(score_order), len(col_defs)), np.nan)
    q_mat = np.full((len(score_order), len(col_defs)), np.nan)
    for i, (sc_key, _) in enumerate(score_order):
        for j, (anc, coh, _) in enumerate(col_defs):
            m = tme_corr_df[
                (tme_corr_df["anchor"] == anc)
                & (tme_corr_df["cohort"] == coh)
                & (tme_corr_df["score"] == sc_key)
            ]
            if not m.empty:
                r_mat[i, j] = m.iloc[0]["spearman_r"]
                q_mat[i, j] = m.iloc[0]["fdr"]

    im = ax_a.imshow(r_mat, cmap="RdBu_r", vmin=-0.65, vmax=0.65, aspect="auto")
    for i in range(len(score_order)):
        for j in range(len(col_defs)):
            r = r_mat[i, j]
            q = q_mat[i, j]
            if np.isfinite(r):
                txt = f"{r:+.2f}{fdr_stars(q)}"
                col = "white" if abs(r) >= 0.36 else "#111111"
                fw = "bold" if (abs(r) >= 0.25 and q < 0.05) else "normal"
            else:
                txt, col, fw = "NA", "#777777", "normal"
            ax_a.text(j, i, txt, ha="center", va="center", fontsize=7.6, color=col, fontweight=fw)

    ax_a.set_xticks(np.arange(len(col_defs)))
    ax_a.set_xticklabels([c[2] for c in col_defs], fontsize=7.5, fontweight="bold")
    ax_a.set_yticks(np.arange(len(score_order)))
    ax_a.set_yticklabels([s[1] for s in score_order], fontsize=8.3, fontweight="bold")
    ax_a.set_xticks(np.arange(-0.5, len(col_defs), 1), minor=True)
    ax_a.set_yticks(np.arange(-0.5, len(score_order), 1), minor=True)
    ax_a.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
    ax_a.tick_params(which="minor", bottom=False, left=False)
    ax_a.axvline(2.5, color="#111111", lw=1.7)
    ax_a.axvline(5.5, color="#111111", lw=1.7)
    ax_a.set_title("A. Tri-Cohort TNBC TME & Ferroptosis Scores: TCF4 (6925) vs TCF7L2 & USP10", fontweight="bold", fontsize=9.8, pad=10)
    cbar = fig.colorbar(im, ax=ax_a, fraction=0.042, pad=0.025)
    cbar.set_label("Spearman r (* FDR<0.05)", fontsize=8.0)

    # --- Panel B: I-SPY2 Pembrolizumab Arm ROC predicting non-pCR ---
    ax_b = fig.add_subplot(gs[0, 1])
    roc_styles = [
        ("TCF4_plus_M2TAM", "TCF4 (6925) + M2-TAM", "#c0392b", "-", 2.3),
        ("TCF4_only", "TCF4 (6925) alone", "#e67e22", "--", 1.9),
        ("M2_TAM_only", "M2-TAM Score alone", "#8e44ad", "-.", 1.7),
        ("TCF7L2_ctrl", "TCF7L2 (6934, Wnt ctrl)", "#7f8c8d", ":", 1.6),
    ]
    for key, label, col, ls, lw in roc_styles:
        if key in pembro_roc_curves:
            fpr, tpr, auc_v, lo, hi = pembro_roc_curves[key]
            ax_b.plot(
                fpr, tpr, color=col, linestyle=ls, linewidth=lw,
                label=f"{label}: AUC={auc_v:.2f} [{lo:.2f}-{hi:.2f}]",
            )
    ax_b.plot([0, 1], [0, 1], color="#bbbbbb", linestyle="--", lw=1.1)
    ax_b.set_xlim(-0.02, 1.02)
    ax_b.set_ylim(-0.02, 1.04)
    ax_b.set_xlabel("False Positive Rate (1 - Specificity)", fontweight="bold")
    ax_b.set_ylabel("True Positive Rate (Sensitivity for non-pCR)", fontweight="bold")
    ax_b.set_title(f"B. I-SPY2 Pembro Arm (NO RT): ROC for non-pCR ({roc_subtitle})", fontweight="bold", fontsize=9.8, pad=10)
    ax_b.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)
    ax_b.grid(True, linestyle=":", alpha=0.4)

    # --- Panels C & D: Top 15 RPPA Proteins correlated with TCF4 (6925) & USP10 in I-SPY2 TNBC ---
    for ax_p, top_df, title_p in [
        (fig.add_subplot(gs[1, 0]), rppa_tcf4_top, f"C. Top 15 I-SPY2 RPPA Proteins vs. TCF4 (6925) in TNBC (n={n_rppa_tnbc})"),
        (fig.add_subplot(gs[1, 1]), rppa_usp10_top, f"D. Top 15 I-SPY2 RPPA Proteins vs. USP10 in TNBC (n={n_rppa_tnbc})"),
    ]:
        df_plot = top_df.sort_values("spearman_r", ascending=True).reset_index(drop=True)
        y = np.arange(len(df_plot))
        vals = df_plot["spearman_r"].to_numpy()
        fdrs = df_plot["fdr"].to_numpy()
        colors = ["#c0392b" if v > 0 else "#2980b9" for v in vals]

        ax_p.barh(y, vals, color=colors, alpha=0.84, edgecolor="#333333", lw=0.6, height=0.68)
        ax_p.axvline(0.0, color="#222222", lw=1.0)
        for yi, v, q in zip(y, vals, fdrs):
            stars = fdr_stars(q)
            offset = 0.015 if v >= 0 else -0.015
            ha = "left" if v >= 0 else "right"
            ax_p.text(
                v + offset, yi, f"{v:+.2f}{stars}", va="center", ha=ha,
                fontsize=7.9, fontweight="bold" if q < 0.05 else "normal", color="#111111",
            )
        lim = max(0.45, float(np.max(np.abs(vals))) + 0.14)
        ax_p.set_xlim(-lim, lim)
        ax_p.set_yticks(y)
        # Clean overly long RPPA names gracefully
        short_names = [str(nm)[:32] for nm in df_plot["rppa_endpoint"]]
        ax_p.set_yticklabels(short_names, fontsize=8.0)
        ax_p.set_xlabel("Spearman r with mRNA Expression (* FDR<0.05, ** FDR<0.01, *** FDR<0.001)", fontweight="bold")
        ax_p.set_title(title_p, fontweight="bold", fontsize=9.8, pad=10)
        ax_p.grid(axis="x", linestyle=":", alpha=0.4)

    fig.suptitle(
        "Fig 5. Bulk Tri-Cohort TME/Ferroptosis Signatures, I-SPY2 Pembrolizumab ROC & Paired RPPA Proteomics (GSE196093)",
        fontsize=12.4, fontweight="bold", y=0.988,
    )
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "Fig5_Bulk_TME_M2TAM_RPPA.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "Fig5_Bulk_TME_M2TAM_RPPA.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    session = make_session()

    # 1. Load Week 1 cleaned cohorts
    metabric = pd.read_parquet(PROC_DIR / "brca_metabric.parquet")
    tcga = pd.read_parquet(PROC_DIR / "brca_tcga_pan_can_atlas_2018.parquet")
    ispy2 = pd.read_parquet(PROC_DIR / "ispy2_gse194040.parquet")

    # 2. Fetch expanded signature genes for METABRIC, TCGA, and cached I-SPY2
    print("\n[Step 1] Fetching expanded TME / EMT / Ferroptosis signature genes across 3 cohorts...")
    m_sig_all = fetch_cbioportal_sig_genes(
        session, "brca_metabric", "brca_metabric_mrna", "brca_metabric_mrna",
        ALL_SIG_GENES, PROC_DIR / "w2_sig_expr_metabric.parquet",
    )
    t_sig_all = fetch_cbioportal_sig_genes(
        session, "brca_tcga_pan_can_atlas_2018",
        "brca_tcga_pan_can_atlas_2018_rna_seq_v2_mrna",
        "brca_tcga_pan_can_atlas_2018_rna_seq_v2_mrna",
        ALL_SIG_GENES, PROC_DIR / "w2_sig_expr_tcga.parquet",
    )
    i_sig_all = extract_ispy2_sig_genes(ALL_SIG_GENES, PROC_DIR / "w2_sig_expr_ispy2.parquet")

    # 3. Compute 5 TME / Ferroptosis scores strictly within TNBC/Basal subsets of each cohort
    print("\n[Step 2] Computing 5 TME & Ferroptosis scores within TNBC/Basal cohorts...")
    m_tnbc = metabric[metabric["is_TNBC"] == True].copy().set_index("sampleId")
    t_tnbc = tcga[tcga["is_TNBC"] == True].copy().set_index("sampleId")
    i_tnbc = ispy2[ispy2["is_TNBC"] == True].copy().set_index("expr_sample_id")

    m_scores = compute_tme_scores(m_sig_all.reindex(m_tnbc.index), "METABRIC_TNBC")
    t_scores = compute_tme_scores(t_sig_all.reindex(t_tnbc.index), "TCGA_Basal")
    i_scores = compute_tme_scores(i_sig_all.reindex(i_tnbc.index), "ISPY2_TNBC")
    # Also compute scores on all I-SPY2 Pembro patients (n=69) for ROC context
    i_pembro_all = ispy2[ispy2["is_Pembro"] == True].copy().set_index("expr_sample_id")
    i_pembro_all_scores = compute_tme_scores(i_sig_all.reindex(i_pembro_all.index), "ISPY2_Pembro_All")

    # Correlate TCF4 (6925), TCF7L2 (6934), USP10 with the 5 primary scores
    primary_scores = [
        "EMT_Score", "M2_TAM_Score", "CD8_T_Score",
        "IFN_Gamma_Score", "Ferroptosis_Sensitivity_Score",
    ]
    corr_rows = []
    for coh_name, base_df, sc_df in [
        ("METABRIC_TNBC", m_tnbc, m_scores),
        ("TCGA_Basal", t_tnbc, t_scores),
        ("ISPY2_TNBC", i_tnbc, i_scores),
    ]:
        comb = base_df[ANCHOR_GENES].join(sc_df, how="inner")
        for anc in ANCHOR_GENES:
            for sc in primary_scores:
                sub = comb[[anc, sc]].dropna()
                r, p = spearmanr(sub[anc], sub[sc])
                corr_rows.append(
                    {
                        "cohort": coh_name,
                        "anchor": anc,
                        "anchor_label": (
                            "TCF4 (bHLH/E2-2, 6925)" if anc == "TCF4"
                            else "TCF7L2 (Wnt, 6934)" if anc == "TCF7L2"
                            else "USP10"
                        ),
                        "score": sc,
                        "n": int(len(sub)),
                        "spearman_r": float(r),
                        "p_value": float(p),
                    }
                )
    tme_corr_df = pd.DataFrame(corr_rows)
    tme_corr_df["fdr"] = np.nan
    for coh, grp in tme_corr_df.groupby("cohort"):
        _, qv, _, _ = multipletests(grp["p_value"], method="fdr_bh")
        tme_corr_df.loc[grp.index, "fdr"] = qv
    tme_corr_df.to_csv(PROC_DIR / "w2_bulk_tme_corr.csv", index=False)

    print("\n=== Tri-Cohort TNBC TME & Ferroptosis Signature Correlations ===")
    disp = tme_corr_df.copy()
    disp["spearman_r"] = disp["spearman_r"].round(3)
    disp["fdr"] = disp["fdr"].map(fmt_p)
    print(disp[["cohort", "anchor_label", "score", "n", "spearman_r", "fdr"]].to_string(index=False))

    # 4. I-SPY2 Pembrolizumab Arm ROC predicting non-pCR
    roc_rows = []
    pembro_roc_curves: Dict[str, Tuple[np.ndarray, np.ndarray, float, float, float]] = {}

    def _eval_pembro_roc(sub_base: pd.DataFrame, sub_scores: pd.DataFrame, subset_label: str, store_curves: bool):
        comb = sub_base[["TCF4", "TCF7L2", "USP10", "pCR_bin"]].join(sub_scores, how="inner").dropna(
            subset=["pCR_bin", "TCF4", "M2_TAM_Score"]
        )
        y_non_pcr = (1.0 - comb["pCR_bin"]).to_numpy(dtype=int)
        z_tcf4 = (comb["TCF4"] - comb["TCF4"].mean()) / comb["TCF4"].std(ddof=0)
        z_m2 = (comb["M2_TAM_Score"] - comb["M2_TAM_Score"].mean()) / comb["M2_TAM_Score"].std(ddof=0)
        z_tcf7l2 = (comb["TCF7L2"] - comb["TCF7L2"].mean()) / comb["TCF7L2"].std(ddof=0)
        z_comb = 0.5 * (z_tcf4 + z_m2)

        predictors = [
            ("TCF4_only", "TCF4 (6925)", z_tcf4.to_numpy()),
            ("M2_TAM_only", "M2-TAM Score", z_m2.to_numpy()),
            ("TCF4_plus_M2TAM", "TCF4 + M2-TAM", z_comb.to_numpy()),
            ("TCF7L2_ctrl", "TCF7L2 (6934 ctrl)", z_tcf7l2.to_numpy()),
            ("Neg_CD8_T", "-CD8_T_Score (bench)", -comb["CD8_T_Score"].to_numpy()),
        ]
        for key, label, sc_vec in predictors:
            auc_v, lo, hi = bootstrap_auc_ci(y_non_pcr, sc_vec)
            roc_rows.append(
                {
                    "subset": subset_label,
                    "predictor": label,
                    "n": int(len(y_non_pcr)),
                    "n_non_pCR": int(y_non_pcr.sum()),
                    "n_pCR": int((1 - y_non_pcr).sum()),
                    "ROC_AUC_non_pCR": round(auc_v, 4),
                    "CI95_lo": round(lo, 4),
                    "CI95_hi": round(hi, 4),
                }
            )
            if store_curves:
                fpr, tpr, _ = roc_curve(y_non_pcr, sc_vec)
                pembro_roc_curves[key] = (fpr, tpr, auc_v, lo, hi)

    i_tnbc_pembro = i_tnbc[i_tnbc["is_Pembro"] == True]
    _eval_pembro_roc(i_tnbc_pembro, i_scores.reindex(i_tnbc_pembro.index), "TNBC_Pembro_Arm", store_curves=True)
    _eval_pembro_roc(i_pembro_all, i_pembro_all_scores, "All_Subtypes_Pembro_Arm", store_curves=False)
    roc_df = pd.DataFrame(roc_rows)
    roc_df.to_csv(PROC_DIR / "w2_ispy2_pembro_roc.csv", index=False)
    print("\n=== I-SPY2 Pembrolizumab Arm ROC (Predicting non-pCR; NO RT Arm) ===")
    print(roc_df.to_string(index=False))

    # 5. I-SPY2 RPPA Proteomics (GSE196093) matched to GSE194040 TNBC
    rppa_df = parse_gse196093_rppa(session)
    # Identify RPPA protein columns (exclude metadata columns)
    meta_cols = {"rppa_gsm", "rppa_title", "ispy2_pid", "patient id", "tissue", "hr", "her2", "mp", "pcr", "arm", "batch", "rppa batch"}
    rppa_endpoints = [c for c in rppa_df.columns if c.lower() not in meta_cols and pd.api.types.is_numeric_dtype(rppa_df[c])]
    print(f"  Numeric RPPA endpoints detected: {len(rppa_endpoints)}")

    # Extract numeric patient id in GSE194040
    ispy2_pid = ispy2.copy()
    ispy2_pid["ispy2_pid"] = ispy2_pid["expr_sample_id"].astype(str).map(
        lambda s: re.search(r"(\d{4,})", s).group(1) if re.search(r"(\d{4,})", s) else None
    )
    matched_all = ispy2_pid.merge(rppa_df[["ispy2_pid"] + rppa_endpoints].drop_duplicates("ispy2_pid"), on="ispy2_pid", how="inner")
    matched_tnbc = matched_all[matched_all["is_TNBC"] == True].copy()
    print(f"  Matched GSE194040 x GSE196093 RPPA: All={len(matched_all)}, TNBC={len(matched_tnbc)}")

    rppa_rows = []
    for anc in ANCHOR_GENES:
        for ep in rppa_endpoints:
            sub = matched_tnbc[[anc, ep]].dropna()
            if len(sub) < 15:
                continue
            r, p = spearmanr(sub[anc], sub[ep])
            rppa_rows.append(
                {
                    "anchor": anc,
                    "rppa_endpoint": ep,
                    "n_tnbc": int(len(sub)),
                    "spearman_r": float(r),
                    "p_value": float(p),
                }
            )
    rppa_corr = pd.DataFrame(rppa_rows)
    rppa_corr["fdr"] = np.nan
    for anc, grp in rppa_corr.groupby("anchor"):
        _, qv, _, _ = multipletests(grp["p_value"], method="fdr_bh")
        rppa_corr.loc[grp.index, "fdr"] = qv
    rppa_corr["abs_r"] = rppa_corr["spearman_r"].abs()
    rppa_corr = rppa_corr.sort_values(["anchor", "abs_r"], ascending=[True, False]).reset_index(drop=True)
    rppa_corr.to_csv(PROC_DIR / "w2_ispy2_rppa_corr.csv", index=False)

    top15_tcf4 = rppa_corr[rppa_corr["anchor"] == "TCF4"].head(15).copy()
    top15_usp10 = rppa_corr[rppa_corr["anchor"] == "USP10"].head(15).copy()

    print(f"\n=== Top 15 I-SPY2 RPPA Proteins/Phosphoproteins vs. TCF4 (6925) in TNBC (n={len(matched_tnbc)}) ===")
    print(top15_tcf4[["rppa_endpoint", "n_tnbc", "spearman_r", "p_value", "fdr"]].to_string(index=False))
    print(f"\n=== Top 15 I-SPY2 RPPA Proteins/Phosphoproteins vs. USP10 in TNBC (n={len(matched_tnbc)}) ===")
    print(top15_usp10[["rppa_endpoint", "n_tnbc", "spearman_r", "p_value", "fdr"]].to_string(index=False))

    plot_fig5(
        tme_corr_df=tme_corr_df,
        pembro_roc_curves=pembro_roc_curves,
        roc_subtitle=f"TNBC n={len(i_tnbc_pembro)}",
        rppa_tcf4_top=top15_tcf4,
        rppa_usp10_top=top15_usp10,
        n_rppa_tnbc=len(matched_tnbc),
    )
    print(f"\nSaved Fig5_Bulk_TME_M2TAM_RPPA.png/.pdf to {FIG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
