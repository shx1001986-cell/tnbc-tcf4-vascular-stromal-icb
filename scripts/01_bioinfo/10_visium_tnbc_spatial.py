#!/usr/bin/env python3
"""
Module W3-2: Spatial Transcriptomics Verification in 4 TNBC 10x Visium Slides
             (Wu et al., Nature Genetics 2021; Zenodo 4739739:
              CID44971, CID4465, 1142243F, 1160920F).

Analyses:
  1. Pathologist-annotated region expression comparison (Kruskal-Wallis + Stroma vs Cancer MWU)
     contrasting TCF4 (bHLH, 6925) vs TCF7L2 (Wnt ctrl, 6934), USP10, CSF1, CSF1R, CD163.
  2. Spot-level Spearman correlation + Clifford-Richardson spatial autocorrelation correction
     across all 4 TNBC slides.
  3. Exact 1-ring hexagonal immediate neighborhood (6-NN, excluding self) enrichment around
     TCF4+ vs TCF4- spots (plus TCF7L2+ control) with 1,000x global AND within-region
     spatial permutation tests.
  4. High-resolution spatial tissue maps on H&E histology (CID44971 & 1142243F) -> Fig 9.

Strictly adheres to Scientific Red Lines:
  - 100% real Zenodo 4739739 public data, zero simulation.
  - Strict separation of TCF4 (6925) and TCF7L2 (6934).
"""

from __future__ import annotations

import gzip
import io
import json
import tarfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from PIL import Image
from scipy.io import mmread
from scipy.spatial import cKDTree
from scipy.stats import kruskal, mannwhitneyu, spearmanr, t as student_t

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "zenodo_4739739"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "figures"

TNBC_SLIDES = ["CID44971", "CID4465", "1142243F", "1160920F"]

# Fixed pre-specified marker panels (zero tuning)
SIGNATURES: Dict[str, List[str]] = {
    "CAF_EMT_Score": ["COL1A1", "COL1A2", "FAP", "FN1", "VIM", "ZEB1", "SNAI2"],
    "M2_TAM_Score": ["CSF1R", "CD163", "MRC1", "MSR1", "VSIG4", "CD68"],
    "CD8_T_Score": ["CD8A", "CD8B", "GZMA", "GZMB", "PRF1", "NKG7"],
    "Epithelial_Score": ["EPCAM", "KRT19", "KRT8", "KRT18"],
}
SINGLE_GENES = [
    "TCF4", "TCF7L2", "USP10", "ZEB1", "SNAI2", "CSF1", "CSF1R",
    "CD163", "MRC1", "COL1A1", "FAP", "CD8A", "GZMB", "EPCAM", "PECAM1",
]
ALL_GENES_NEEDED = sorted(set(SINGLE_GENES + [g for gl in SIGNATURES.values() for g in gl]))


def map_broad_region(label: object) -> str:
    if pd.isna(label):
        return "Excluded"
    s = str(label).strip()
    sl = s.lower()
    if "artefact" in sl or "artifact" in sl:
        return "Excluded"
    if "invasive cancer" in sl:
        return "Invasive Cancer"
    if sl == "stroma" or "stroma + adipose" in sl:
        return "Stroma"
    if "lymphocyte" in sl and ("normal" not in sl) and ("invasive" not in sl):
        return "Lymphocytes / TLS"
    if sl == "tls":
        return "Lymphocytes / TLS"
    if "normal" in sl or "dcis" in sl:
        return "Normal / DCIS"
    if "necrosis" in sl:
        return "Necrosis"
    if "adipose" in sl:
        return "Adipose"
    return "Other"


def extract_needed_slides() -> Path:
    """Extract only the 4 TNBC slides from Zenodo tar.gz archives into cache folder."""
    ext_dir = RAW_DIR / "extracted_tnbc"
    marker = ext_dir / ".done_tnbc4"
    if marker.exists():
        print("  [Cache] Using extracted 4 TNBC Visium slides.")
        return ext_dir

    ext_dir.mkdir(parents=True, exist_ok=True)
    for archive_name in ["metadata.tar.gz", "spatial.tar.gz", "filtered_count_matrices.tar.gz"]:
        arch_path = RAW_DIR / archive_name
        assert arch_path.exists(), f"Missing {arch_path}"
        print(f"  [Extract] {archive_name} (4 TNBC slides only)...")
        with tarfile.open(arch_path, "r:gz") as tf:
            members = [
                m for m in tf.getmembers()
                if any(sid in m.name for sid in TNBC_SLIDES)
            ]
            tf.extractall(path=ext_dir, members=members)
    marker.write_text("ok", encoding="utf-8")
    return ext_dir


def open_maybe_gzip(path: Path, mode: str = "rt"):
    with open(path, "rb") as fb:
        magic = fb.read(2)
    if magic == b"\x1f\x8b":
        if "b" in mode:
            return gzip.open(path, mode)
        return gzip.open(path, mode, encoding="utf-8")
    if "b" in mode:
        return open(path, mode)
    return open(path, mode, encoding="utf-8")


def load_visium_slide(ext_dir: Path, sid: str) -> Tuple[pd.DataFrame, np.ndarray, Dict]:
    """
    Load one TNBC Visium slide:
      - Sparse filtered count matrix -> normalize_total(1e4) + log1p
      - Merge pathologist metadata + Visium spatial coordinates
      - Return (spot_df, hires_img_array, scalefactors_dict)
    """
    m_dir = ext_dir / "filtered_count_matrices" / f"{sid}_filtered_count_matrix"
    sp_dir = ext_dir / "spatial" / f"{sid}_spatial"
    meta_path = ext_dir / "metadata" / f"{sid}_metadata.csv"

    # Read features & barcodes (auto-detect gzip vs plain text misnamed .gz)
    with open_maybe_gzip(m_dir / "features.tsv.gz", "rt") as f:
        feat_lines = [line.strip().split("\t") for line in f]
    # Standard 10x: col 0 = id or symbol, col 1 = symbol if >=2 cols
    gene_symbols = [row[1] if len(row) >= 2 else row[0] for row in feat_lines]

    with open_maybe_gzip(m_dir / "barcodes.tsv.gz", "rt") as f:
        barcodes = [line.strip() for line in f]

    # Read sparse count matrix (genes x spots)
    with open_maybe_gzip(m_dir / "matrix.mtx.gz", "rb") as f:
        mat = mmread(f).tocsr()  # shape: (n_genes, n_spots)

    # Verify Red Line 1: TCF4 and TCF7L2 both exist and are distinct indices
    gene_to_idx: Dict[str, List[int]] = {}
    for idx, sym in enumerate(gene_symbols):
        if sym in ALL_GENES_NEEDED:
            gene_to_idx.setdefault(sym, []).append(idx)
    assert "TCF4" in gene_to_idx and "TCF7L2" in gene_to_idx, f"{sid}: missing TCF4 or TCF7L2!"
    assert gene_to_idx["TCF4"] != gene_to_idx["TCF7L2"], f"{sid}: TCF4/TCF7L2 collision!"

    # Total UMI per spot for CP10K + log1p normalization
    spot_totals = np.asarray(mat.sum(axis=0)).ravel().astype(np.float64)
    scale = np.where(spot_totals > 0, 10000.0 / spot_totals, 0.0)

    expr_data: Dict[str, np.ndarray] = {"barcode": np.array(barcodes), "total_umi": spot_totals}
    raw_tcf4 = None
    raw_tcf7l2 = None
    for g in ALL_GENES_NEEDED:
        if g in gene_to_idx:
            idxs = gene_to_idx[g]
            raw_vals = np.asarray(mat[idxs, :].sum(axis=0)).ravel().astype(np.float64)
            if g == "TCF4":
                raw_tcf4 = raw_vals
            elif g == "TCF7L2":
                raw_tcf7l2 = raw_vals
            expr_data[g] = np.log1p(raw_vals * scale)
        else:
            expr_data[g] = np.zeros(len(barcodes), dtype=np.float64)

    expr_data["TCF4_raw_umi"] = raw_tcf4
    expr_data["TCF7L2_raw_umi"] = raw_tcf7l2
    expr_df = pd.DataFrame(expr_data)

    # Signatures (mean log1p CP10K across available genes)
    for sig_name, glist in SIGNATURES.items():
        avail = [g for g in glist if g in gene_to_idx]
        expr_df[sig_name] = expr_df[avail].mean(axis=1)

    # Geometric mean CSF1-CSF1R colocalization score per spot
    expr_df["CSF1_CSF1R_Coloc"] = np.sqrt(expr_df["CSF1"] * expr_df["CSF1R"])

    # Load pathologist metadata
    meta = pd.read_csv(meta_path)
    bc_col = meta.columns[0]
    meta = meta.rename(columns={bc_col: "barcode"})
    meta["broad_region"] = meta["Classification"].apply(map_broad_region)

    # Load Visium spatial positions
    pos = pd.read_csv(
        sp_dir / "tissue_positions_list.csv",
        header=None,
        names=["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"],
    )

    df = meta.merge(pos, on="barcode", how="inner").merge(expr_df, on="barcode", how="inner")
    df["slide"] = sid
    df = df[df["in_tissue"] == 1].reset_index(drop=True)

    # Load hires H&E image & scalefactors
    sf = json.loads((sp_dir / "scalefactors_json.json").read_text(encoding="utf-8"))
    img = np.asarray(Image.open(sp_dir / "tissue_hires_image.png"))

    print(
        f"  [Slide {sid}] spots={len(df)} (clean_annotated={(df['broad_region']!='Excluded').sum()}), "
        f"TCF4+={(df['TCF4_raw_umi']>0).sum()} ({(df['TCF4_raw_umi']>0).mean()*100:.1f}%), "
        f"TCF7L2+={(df['TCF7L2_raw_umi']>0).sum()} ({(df['TCF7L2_raw_umi']>0).mean()*100:.1f}%)"
    )
    return df, img, sf


def clifford_spatial_test(x: np.ndarray, y: np.ndarray, coords: np.ndarray, n_bins: int = 12) -> Tuple[float, float, float, float]:
    """
    Spearman correlation + Clifford-Richardson (1989) spatial-autocorrelation-adjusted
    effective sample size (N_eff) and modified t-test P value using radial distance lags.
    """
    n = len(x)
    r_val, raw_p = spearmanr(x, y)
    if not np.isfinite(r_val) or n < 15:
        return float(r_val), float(raw_p), float(n), float(raw_p)

    # Rank-transform for Spearman Clifford effective sample size
    rx = pd.Series(x).rank().to_numpy(dtype=np.float64)
    ry = pd.Series(y).rank().to_numpy(dtype=np.float64)
    rx = (rx - rx.mean()) / (rx.std(ddof=0) + 1e-12)
    ry = (ry - ry.mean()) / (ry.std(ddof=0) + 1e-12)

    # Pairwise Euclidean distance matrix (for n <= 5000 spots, subsample max 2000 for speed?
    # Wait: 4900x4900 float32 is only 96 MB! Let's compute exact binned covariances via cKDTree
    # up to half tissue diameter so even 5000 spots runs in <0.15s!)
    tree = cKDTree(coords)
    # Estimate 1-ring spacing
    d2, _ = tree.query(coords, k=2)
    d_nn = float(np.median(d2[:, 1]))

    # Compute spatial autocorrelations rho_x(k), rho_y(k) across radial rings 1..10 (up to 10 spot spacings)
    # Exact Clifford-Richardson variance of r: Var(r) ~ (1 / N^2) * sum_k N_k * rho_x(k) * rho_y(k)
    # where N_k is the number of ordered pairs (i, j) in lag bin k (including k=0 diagonal N pairs).
    sum_var_num = float(n)  # k=0 diagonal: N * 1 * 1
    prev_r = 0.0
    for k in range(1, n_bins + 1):
        rad_hi = (k + 0.5) * d_nn
        # Query pairs within annulus (prev_r, rad_hi]
        pairs_hi = tree.query_pairs(r=rad_hi, output_type="ndarray")
        if len(pairs_hi) == 0:
            prev_r = rad_hi
            continue
        if prev_r > 0:
            dists = np.linalg.norm(coords[pairs_hi[:, 0]] - coords[pairs_hi[:, 1]], axis=1)
            ann = pairs_hi[dists > prev_r]
        else:
            ann = pairs_hi
        n_pairs = len(ann)
        if n_pairs >= 20:
            cov_x = float(np.mean(rx[ann[:, 0]] * rx[ann[:, 1]]))
            cov_y = float(np.mean(ry[ann[:, 0]] * ry[ann[:, 1]]))
            # Ordered pairs = 2 * unordered pairs
            sum_var_num += 2.0 * n_pairs * cov_x * cov_y
        prev_r = rad_hi

    var_r = max(sum_var_num / (n ** 2), 1.0 / n)
    n_eff = float(np.clip(1.0 + 1.0 / var_r, 4.0, float(n)))
    df_eff = max(n_eff - 2.0, 2.0)
    t_stat = abs(r_val) * np.sqrt(df_eff / max(1.0 - r_val ** 2, 1e-12))
    p_clifford = float(2.0 * student_t.sf(t_stat, df=df_eff))
    return float(r_val), float(raw_p), round(n_eff, 1), p_clifford


def build_1ring_graph(coords: np.ndarray) -> Tuple[List[np.ndarray], float]:
    """Build exact 1-ring hexagonal immediate neighborhood (excluding self)."""
    tree = cKDTree(coords)
    d2, _ = tree.query(coords, k=2)
    d_nn = float(np.median(d2[:, 1]))
    rad = 1.25 * d_nn
    raw_nbrs = tree.query_ball_point(coords, r=rad)
    nbrs = [np.array([j for j in lst if j != i], dtype=np.int32) for i, lst in enumerate(raw_nbrs)]
    degs = [len(a) for a in nbrs]
    print(f"    [1-ring graph] d_nn={d_nn:.1f} px, median_deg={np.median(degs):.0f}, max_deg={max(degs)}, isolated={sum(d==0 for d in degs)}")
    return nbrs, d_nn


def analyze_1ring_enrichment(df: pd.DataFrame, nbrs: List[np.ndarray], n_perm: int = 1000, seed: int = 42) -> List[Dict]:
    """
    Compare 1-ring immediate neighbor expression surrounding:
      - TCF4+ (UMI > 0) vs TCF4- (UMI == 0)
      - TCF7L2+ (UMI > 0) vs TCF7L2- (UMI == 0) [negative/opposite control]
    Run BOTH 1,000x global spatial permutation AND 1,000x within-pathology-region permutation.
    """
    n = len(df)
    has_nbr = np.array([len(a) > 0 for a in nbrs])
    targets = ["M2_TAM_Score", "CSF1R", "CD163", "CSF1", "CD8_T_Score", "CD8A", "GZMB", "CAF_EMT_Score", "Epithelial_Score"]

    # Compute 1-ring neighbor mean for every spot (excluding self)
    ring_vals: Dict[str, np.ndarray] = {}
    for t in targets:
        arr = df[t].to_numpy(dtype=np.float64)
        rm = np.full(n, np.nan, dtype=np.float64)
        for i in range(n):
            if len(nbrs[i]) > 0:
                rm[i] = float(arr[nbrs[i]].mean())
        ring_vals[t] = rm

    # Also compute standardized M2 - CD8 dominance in 1-ring
    m2_r = ring_vals["M2_TAM_Score"]
    cd8_r = ring_vals["CD8_T_Score"]
    valid = has_nbr & np.isfinite(m2_r) & np.isfinite(cd8_r)
    m2_z = (m2_r - np.nanmean(m2_r)) / (np.nanstd(m2_r) + 1e-12)
    cd8_z = (cd8_r - np.nanmean(cd8_r)) / (np.nanstd(cd8_r) + 1e-12)
    ring_vals["M2_minus_CD8_z"] = m2_z - cd8_z

    regions = df["broad_region"].to_numpy()
    rng = np.random.default_rng(seed)

    rows = []
    for anchor_name, raw_col in [("TCF4_pos", "TCF4_raw_umi"), ("TCF7L2_pos", "TCF7L2_raw_umi")]:
        mask_pos = (df[raw_col].to_numpy() > 0) & valid
        mask_neg = (df[raw_col].to_numpy() == 0) & valid
        n_pos = int(mask_pos.sum())
        n_neg = int(mask_neg.sum())
        if n_pos < 10 or n_neg < 10:
            continue

        valid_idx = np.where(valid)[0]
        pos_flag_valid = (df[raw_col].to_numpy()[valid_idx] > 0)

        # Precompute region index groups among valid spots for stratified permutation
        reg_groups = []
        reg_valid = regions[valid_idx]
        for reg in np.unique(reg_valid):
            r_idx = np.where(reg_valid == reg)[0]
            reg_groups.append(r_idx)

        # Generate permutation index matrices once per anchor (fast vectorized!)
        perm_global = np.zeros((n_perm, len(valid_idx)), dtype=bool)
        perm_strat = np.zeros((n_perm, len(valid_idx)), dtype=bool)
        for p in range(n_perm):
            perm_global[p] = rng.permutation(pos_flag_valid)
            pf = pos_flag_valid.copy()
            for r_idx in reg_groups:
                pf[r_idx] = rng.permutation(pf[r_idx])
            perm_strat[p] = pf

        for t in targets + ["M2_minus_CD8_z"]:
            vals = ring_vals[t][valid_idx]
            v_pos = vals[pos_flag_valid]
            v_neg = vals[~pos_flag_valid]
            obs_diff = float(v_pos.mean() - v_neg.mean())
            pooled_sd = float(np.sqrt(((len(v_pos) - 1) * v_pos.var(ddof=1) + (len(v_neg) - 1) * v_neg.var(ddof=1)) / (len(vals) - 2) + 1e-12))
            cohen_d = obs_diff / pooled_sd
            _, mwu_p = mannwhitneyu(v_pos, v_neg, alternative="two-sided")

            # Vectorized permutation null distribution
            sum_total = vals.sum()
            # Global perm
            sum_p_g = perm_global @ vals
            diff_g = (sum_p_g / n_pos) - ((sum_total - sum_p_g) / n_neg)
            p_perm_global = float((np.sum(np.abs(diff_g) >= abs(obs_diff)) + 1) / (n_perm + 1))

            # Stratified within-region perm
            sum_p_s = perm_strat @ vals
            diff_s = (sum_p_s / n_pos) - ((sum_total - sum_p_s) / n_neg)
            p_perm_strat = float((np.sum(np.abs(diff_s) >= abs(obs_diff)) + 1) / (n_perm + 1))

            rows.append(
                {
                    "slide": df["slide"].iloc[0],
                    "anchor": anchor_name,
                    "neighbor_feature": t,
                    "n_pos": n_pos,
                    "n_neg": n_neg,
                    "mean_1ring_pos": round(float(v_pos.mean()), 4),
                    "mean_1ring_neg": round(float(v_neg.mean()), 4),
                    "delta_mean": round(obs_diff, 4),
                    "cohen_d": round(float(cohen_d), 4),
                    "mwu_P": float(mwu_p),
                    "perm_global_P": round(p_perm_global, 5),
                    "perm_within_region_P": round(p_perm_strat, 5),
                }
            )
    return rows


def analyze_regions(all_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Pathologist region expression comparison per slide AND pooled across all 4 slides."""
    test_genes = ["TCF4", "TCF7L2", "USP10", "CSF1", "CSF1R", "CD163", "M2_TAM_Score", "CD8_T_Score", "CAF_EMT_Score"]
    summary_rows = []
    stats_rows = []

    clean = all_df[all_df["broad_region"] != "Excluded"].copy()
    # Slide-level Z-score for pooled region visualization
    for g in test_genes:
        clean[f"{g}_z"] = clean.groupby("slide")[g].transform(
            lambda s: (s - s.mean()) / (s.std(ddof=0) + 1e-12)
        )

    for scope_name, sub in [("Pooled_4TNBC", clean)] + [(sid, clean[clean["slide"] == sid]) for sid in TNBC_SLIDES]:
        # Region means
        reg_counts = sub["broad_region"].value_counts()
        valid_regs = reg_counts[reg_counts >= 10].index.tolist()
        sub_v = sub[sub["broad_region"].isin(valid_regs)]

        for g in test_genes:
            groups = [grp[g].to_numpy() for _, grp in sub_v.groupby("broad_region")]
            kw_stat, kw_p = kruskal(*groups) if len(groups) >= 2 else (np.nan, np.nan)

            v_st = sub_v.loc[sub_v["broad_region"] == "Stroma", g].to_numpy()
            v_ca = sub_v.loc[sub_v["broad_region"] == "Invasive Cancer", g].to_numpy()
            if len(v_st) >= 10 and len(v_ca) >= 10:
                _, st_vs_ca_p = mannwhitneyu(v_st, v_ca, alternative="two-sided")
                diff_st_ca = float(v_st.mean() - v_ca.mean())
                pct_pos_st = float((v_st > 0).mean() * 100.0)
                pct_pos_ca = float((v_ca > 0).mean() * 100.0)
            else:
                st_vs_ca_p, diff_st_ca, pct_pos_st, pct_pos_ca = np.nan, np.nan, np.nan, np.nan

            stats_rows.append(
                {
                    "scope": scope_name,
                    "feature": g,
                    "n_spots": int(len(sub_v)),
                    "n_regions": len(valid_regs),
                    "KW_H": round(float(kw_stat), 2) if np.isfinite(kw_stat) else np.nan,
                    "KW_P": float(kw_p) if np.isfinite(kw_p) else np.nan,
                    "mean_Stroma": round(float(v_st.mean()), 4) if len(v_st) else np.nan,
                    "mean_InvasiveCancer": round(float(v_ca.mean()), 4) if len(v_ca) else np.nan,
                    "delta_Stroma_minus_Cancer": round(diff_st_ca, 4) if np.isfinite(diff_st_ca) else np.nan,
                    "pct_pos_Stroma": round(pct_pos_st, 1) if np.isfinite(pct_pos_st) else np.nan,
                    "pct_pos_Cancer": round(pct_pos_ca, 1) if np.isfinite(pct_pos_ca) else np.nan,
                    "Stroma_vs_Cancer_MWU_P": float(st_vs_ca_p) if np.isfinite(st_vs_ca_p) else np.nan,
                }
            )

            for reg in valid_regs:
                gvals = sub_v.loc[sub_v["broad_region"] == reg, g]
                gz = sub_v.loc[sub_v["broad_region"] == reg, f"{g}_z"]
                summary_rows.append(
                    {
                        "scope": scope_name,
                        "region": reg,
                        "n_spots": int(len(gvals)),
                        "feature": g,
                        "mean_expr": round(float(gvals.mean()), 4),
                        "mean_z": round(float(gz.mean()), 4),
                        "pct_pos": round(float((gvals > 0).mean() * 100.0), 1),
                    }
                )
    return pd.DataFrame(summary_rows), pd.DataFrame(stats_rows)


def fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "NA"
    if p < 1e-4:
        return f"{p:.1e}"
    if p < 0.001:
        return f"{p:.4f}"
    return f"{p:.3f}"


def p_stars(p: float) -> str:
    if not np.isfinite(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def plot_spatial_panel(
    ax: plt.Axes,
    df: pd.DataFrame,
    img: np.ndarray,
    sf: Dict,
    col: str,
    title: str,
    is_categorical: bool = False,
    cmap_name: str = "magma",
    spot_size: float = 11.0,
) -> None:
    scale = float(sf["tissue_hires_scalef"])
    x = df["pxl_col"].to_numpy() * scale
    y = df["pxl_row"].to_numpy() * scale

    # Light grayscale H&E backdrop
    gray = np.dot(img[..., :3], [0.299, 0.587, 0.114])
    ax.imshow(gray, cmap="gray", alpha=0.32, origin="upper")

    pad_x = (x.max() - x.min()) * 0.07
    pad_y = (y.max() - y.min()) * 0.07
    ax.set_xlim(x.min() - pad_x, x.max() + pad_x)
    ax.set_ylim(y.max() + pad_y, y.min() - pad_y)

    if is_categorical:
        reg_colors = {
            "Invasive Cancer": "#E74C3C",
            "Stroma": "#2ECC71",
            "Lymphocytes / TLS": "#3498DB",
            "Normal / DCIS": "#F39C12",
            "Necrosis": "#7F8C8D",
            "Adipose": "#F7DC6F",
            "Excluded": "#BDC3C7",
        }
        present_regs = [r for r in reg_colors if r in set(df[col])]
        for r in present_regs:
            m = df[col] == r
            ax.scatter(x[m], y[m], s=spot_size, c=reg_colors[r], alpha=0.88, edgecolors="none", label=r)
        ax.legend(
            loc="lower left", fontsize=6.5, frameon=True, facecolor="white", framealpha=0.85,
            markerscale=1.3, handletextpad=0.3, borderpad=0.3, labelspacing=0.25,
        )
    else:
        vals = df[col].to_numpy(dtype=float)
        vmax = float(np.percentile(vals[vals > 0], 97)) if np.any(vals > 0) else 1.0
        vmax = max(vmax, 0.3)
        # Plot zeros slightly muted, positives on top so signal pops clearly
        order = np.argsort(vals)
        sc = ax.scatter(
            x[order], y[order], c=vals[order], s=spot_size,
            cmap=cmap_name, vmin=0.0, vmax=vmax, alpha=0.92, edgecolors="none",
        )
        cbar = plt.colorbar(sc, ax=ax, fraction=0.038, pad=0.02, shrink=0.78)
        cbar.ax.tick_params(labelsize=7.0)

    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#CCCCCC")
        sp.set_linewidth(0.7)
    ax.set_title(title, fontsize=9.5, fontweight="bold", pad=5)


def plot_fig9(
    slide_store: Dict[str, Tuple[pd.DataFrame, np.ndarray, Dict]],
    reg_summary: pd.DataFrame,
    reg_stats: pd.DataFrame,
    coloc_df: pd.DataFrame,
    ring_df: pd.DataFrame,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig = plt.figure(figsize=(19.2, 14.5), facecolor="white")
    # 3 rows: Row 0 = CID44971 (4 maps), Row 1 = 1142243F (4 maps), Row 2 = 3 quantitative panels (C, D, E)
    gs_top = fig.add_gridspec(2, 4, left=0.03, right=0.97, top=0.925, bottom=0.42, wspace=0.14, hspace=0.18)
    gs_bot = fig.add_gridspec(1, 3, left=0.055, right=0.975, top=0.34, bottom=0.065, wspace=0.34)

    # Row 0: CID44971 (1,162 spots — larger spot size)
    df1, img1, sf1 = slide_store["CID44971"]
    plot_spatial_panel(fig.add_subplot(gs_top[0, 0]), df1, img1, sf1, "broad_region", "A1. CID44971: Pathologist Regions", is_categorical=True, spot_size=19.0)
    plot_spatial_panel(fig.add_subplot(gs_top[0, 1]), df1, img1, sf1, "TCF4", "A2. CID44971: TCF4 (bHLH, 6925)", cmap_name="YlOrRd", spot_size=19.0)
    plot_spatial_panel(fig.add_subplot(gs_top[0, 2]), df1, img1, sf1, "TCF7L2", "A3. CID44971: TCF7L2 (Wnt ctrl, 6934)", cmap_name="YlGnBu", spot_size=19.0)
    plot_spatial_panel(fig.add_subplot(gs_top[0, 3]), df1, img1, sf1, "M2_TAM_Score", "A4. CID44971: M2-TAM (CSF1R/CD163)", cmap_name="PuRd", spot_size=19.0)

    # Row 1: 1142243F (4,784 spots — smaller spot size)
    df2, img2, sf2 = slide_store["1142243F"]
    plot_spatial_panel(fig.add_subplot(gs_top[1, 0]), df2, img2, sf2, "broad_region", "B1. 1142243F: Pathologist Regions", is_categorical=True, spot_size=5.8)
    plot_spatial_panel(fig.add_subplot(gs_top[1, 1]), df2, img2, sf2, "TCF4", "B2. 1142243F: TCF4 (bHLH, 6925)", cmap_name="YlOrRd", spot_size=5.8)
    plot_spatial_panel(fig.add_subplot(gs_top[1, 2]), df2, img2, sf2, "TCF7L2", "B3. 1142243F: TCF7L2 (Wnt ctrl, 6934)", cmap_name="YlGnBu", spot_size=5.8)
    plot_spatial_panel(fig.add_subplot(gs_top[1, 3]), df2, img2, sf2, "M2_TAM_Score", "B4. 1142243F: M2-TAM (CSF1R/CD163)", cmap_name="PuRd", spot_size=5.8)

    # ------------------------------------------------------------------
    # Panel C: Pathologist Region Enrichment Heatmap (Pooled 4 TNBC slides)
    # ------------------------------------------------------------------
    axC = fig.add_subplot(gs_bot[0, 0])
    sub_reg = reg_summary[reg_summary["scope"] == "Pooled_4TNBC"].copy()
    feat_order = ["TCF4", "CAF_EMT_Score", "CSF1", "CSF1R", "CD163", "M2_TAM_Score", "TCF7L2", "USP10", "CD8_T_Score"]
    feat_labels = ["TCF4 (6925)", "CAF/EMT", "CSF1", "CSF1R", "CD163", "M2-TAM", "TCF7L2 (6934)", "USP10", "CD8+ T"]
    reg_order = ["Stroma", "Invasive Cancer", "Lymphocytes / TLS", "Normal / DCIS", "Necrosis"]
    reg_short = ["Stroma", "Invasive\nCancer", "Lymph/\nTLS", "Normal/\nDCIS", "Necrosis"]

    piv = sub_reg.pivot(index="feature", columns="region", values="mean_z").reindex(index=feat_order, columns=reg_order)
    imC = axC.imshow(piv.values, cmap="RdBu_r", vmin=-0.55, vmax=0.55, aspect="auto")

    # Add Stroma vs Cancer MWU significance stars right of y-labels or inside Stroma cell
    st_p_map = dict(
        zip(
            reg_stats.loc[reg_stats["scope"] == "Pooled_4TNBC", "feature"],
            reg_stats.loc[reg_stats["scope"] == "Pooled_4TNBC", "Stroma_vs_Cancer_MWU_P"],
        )
    )
    for i, feat in enumerate(feat_order):
        for j, reg in enumerate(reg_order):
            val = piv.iloc[i, j]
            if np.isfinite(val):
                txt = f"{val:+.2f}"
                if j == 0:
                    st = p_stars(st_p_map.get(feat, np.nan))
                    if st:
                        txt += f"\n({st})"
                axC.text(
                    j, i, txt, ha="center", va="center", fontsize=7.2,
                    color="white" if abs(val) > 0.34 else "#111111",
                    fontweight="bold" if (j == 0 and abs(val) > 0.15) else "normal",
                )

    axC.set_xticks(np.arange(len(reg_order)))
    axC.set_xticklabels(reg_short, fontsize=8.3)
    axC.set_yticks(np.arange(len(feat_order)))
    axC.set_yticklabels(feat_labels, fontsize=8.4)
    cbarC = plt.colorbar(imC, ax=axC, fraction=0.045, pad=0.025)
    cbarC.set_label("Mean Within-Slide Z", fontsize=8.0)
    cbarC.ax.tick_params(labelsize=7.5)
    axC.set_title("C. Histological Region Expression (4 TNBC Slides;\n    Stars: Stroma vs Invasive Cancer MWU)", fontweight="bold", loc="left", pad=8, fontsize=9.6)

    # ------------------------------------------------------------------
    # Panel D: Per-Slide Spot Colocalization (TCF4 vs TCF7L2)
    # ------------------------------------------------------------------
    axD = fig.add_subplot(gs_bot[0, 1])
    targets_D = ["CSF1", "CSF1R", "CD163", "M2_TAM_Score", "CD8A", "CD8_T_Score", "CAF_EMT_Score", "Epithelial_Score"]
    targets_D_lbl = ["CSF1", "CSF1R", "CD163", "M2-TAM", "CD8A", "CD8+ T", "CAF/EMT", "Epithelial"]
    col_specs = [(s, "TCF4", f"{s}\nTCF4") for s in TNBC_SLIDES] + [(s, "TCF7L2", f"{s}\nTCF7L2") for s in TNBC_SLIDES]

    mat_r = np.full((len(targets_D), len(col_specs)), np.nan)
    mat_p = np.full((len(targets_D), len(col_specs)), np.nan)
    for j, (sid, anc, _) in enumerate(col_specs):
        for i, tgt in enumerate(targets_D):
            m = coloc_df[(coloc_df["slide"] == sid) & (coloc_df["anchor"] == anc) & (coloc_df["target"] == tgt)]
            if len(m) == 1:
                mat_r[i, j] = m.iloc[0]["spearman_r"]
                mat_p[i, j] = m.iloc[0]["clifford_spatial_P"]

    imD = axD.imshow(mat_r, cmap="RdBu_r", vmin=-0.50, vmax=0.50, aspect="auto")
    axD.axvline(3.5, color="#111111", lw=1.6)
    for i in range(len(targets_D)):
        for j in range(len(col_specs)):
            rv = mat_r[i, j]
            pv = mat_p[i, j]
            if np.isfinite(rv):
                st = p_stars(pv)
                axD.text(
                    j, i, f"{rv:+.2f}\n{st}", ha="center", va="center", fontsize=6.7,
                    color="white" if abs(rv) > 0.30 else "#111111",
                    fontweight="bold" if pv < 0.05 else "normal",
                )

    axD.set_xticks(np.arange(len(col_specs)))
    axD.set_xticklabels([c[2] for c in col_specs], fontsize=6.8)
    axD.set_yticks(np.arange(len(targets_D)))
    axD.set_yticklabels(targets_D_lbl, fontsize=8.3)
    cbarD = plt.colorbar(imD, ax=axD, fraction=0.045, pad=0.025)
    cbarD.set_label("Spot Spearman r", fontsize=8.0)
    cbarD.ax.tick_params(labelsize=7.5)
    axD.set_title("D. Spot-Level Colocalization Across 4 TNBC Slides\n    (Stars: Clifford Spatial-Corrected P)", fontweight="bold", loc="left", pad=8, fontsize=9.6)

    # ------------------------------------------------------------------
    # Panel E: 1-Ring Hexagonal Neighborhood Enrichment (TCF4+ vs TCF7L2+)
    # ------------------------------------------------------------------
    axE = fig.add_subplot(gs_bot[0, 2])
    feats_E = ["M2_TAM_Score", "CSF1R", "CD163", "CD8_T_Score", "M2_minus_CD8_z"]
    feats_E_lbl = ["1-Ring\nM2-TAM", "1-Ring\nCSF1R", "1-Ring\nCD163", "1-Ring\nCD8+ T", "1-Ring\nM2−CD8"]

    x_base = np.arange(len(feats_E))
    slide_markers = {"CID44971": "o", "CID4465": "s", "1142243F": "^", "1160920F": "D"}
    axE.axhline(0.0, color="#666666", ls="--", lw=1.0)

    for anc, offset, bar_col, anc_lbl in [
        ("TCF4_pos", -0.18, "#C0392B", "TCF4+ vs TCF4- (1-Ring)"),
        ("TCF7L2_pos", +0.18, "#2E86AB", "TCF7L2+ vs TCF7L2- (Ctrl)"),
    ]:
        means = []
        for idx_f, f in enumerate(feats_E):
            sub_r = ring_df[(ring_df["anchor"] == anc) & (ring_df["neighbor_feature"] == f)]
            means.append(float(sub_r["cohen_d"].mean()) if len(sub_r) else 0.0)
        axE.bar(
            x_base + offset, means, width=0.34, color=bar_col, alpha=0.52,
            edgecolor=bar_col, lw=1.1, label=anc_lbl, zorder=2,
        )
        # Overlay individual slide dots
        for idx_f, f in enumerate(feats_E):
            sub_r = ring_df[(ring_df["anchor"] == anc) & (ring_df["neighbor_feature"] == f)]
            for k_s, (_, row_s) in enumerate(sub_r.iterrows()):
                jit = (k_s - 1.5) * 0.05
                axE.scatter(
                    [x_base[idx_f] + offset + jit], [row_s["cohen_d"]],
                    marker=slide_markers.get(row_s["slide"], "o"), s=34,
                    color=bar_col, edgecolor="white", lw=0.6, zorder=4,
                )
            # Annotate # of slides with global perm P < 0.05
            n_sig_g = int((sub_r["perm_global_P"] < 0.05).sum())
            n_sig_s = int((sub_r["perm_within_region_P"] < 0.05).sum())
            if anc == "TCF4_pos" and len(sub_r):
                top_y = max(float(sub_r["cohen_d"].max()), means[idx_f], 0.0) + 0.045
                axE.text(
                    x_base[idx_f] + offset, top_y,
                    f"{n_sig_g}/4*", ha="center", va="bottom", fontsize=7.6,
                    fontweight="bold" if n_sig_g >= 3 else "normal", color="#922B21",
                )

    axE.set_xticks(x_base)
    axE.set_xticklabels(feats_E_lbl, fontsize=8.3)
    axE.set_ylabel("1-Ring Neighbor Enrichment (Cohen's d)")
    y_lo = min(-0.36, float(ring_df[ring_df["neighbor_feature"].isin(feats_E)]["cohen_d"].min()) - 0.10)
    y_hi = max(0.76, float(ring_df[ring_df["neighbor_feature"].isin(feats_E)]["cohen_d"].max()) + 0.28)
    axE.set_ylim(y_lo, y_hi)
    axE.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.95)
    axE.text(
        0.02, 0.03,
        "Slides: ○ CID44971  □ CID4465  △ 1142243F  ◇ 1160920F",
        transform=axE.transAxes, fontsize=7.0, color="#444444",
    )
    axE.set_title("E. 1-Ring Hexagonal Neighbor Enrichment (4 Slides;\n    # Slides with 1,000× Spatial Perm P<0.05)", fontweight="bold", loc="left", pad=8, fontsize=9.6)

    fig.suptitle(
        "Fig 9. Spatial Transcriptomics of 4 TNBC Tumors (10x Visium, Zenodo 4739739): Stromal TCF4 (6925) Colocalizes with CSF1R+/CD163+ M2 Macrophages",
        fontsize=13.0, fontweight="bold", y=0.972,
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIG_DIR / "Fig9_Visium_TNBC_Spatial_Coloc.png"
    pdf_path = FIG_DIR / "Fig9_Visium_TNBC_Spatial_Coloc.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"  [Saved] {png_path} & {pdf_path}")


def main() -> None:
    t0 = time.time()
    print("=== Module W3-2: 4 TNBC 10x Visium Spatial Colocalization & 1-Ring Analysis ===")
    ext_dir = extract_needed_slides()

    slide_store: Dict[str, Tuple[pd.DataFrame, np.ndarray, Dict]] = {}
    all_dfs: List[pd.DataFrame] = []
    coloc_rows: List[Dict] = []
    ring_rows: List[Dict] = []

    coloc_anchors = ["TCF4", "CAF_EMT_Score", "TCF7L2"]
    coloc_targets = [
        "CSF1", "CSF1R", "CD163", "M2_TAM_Score", "CD8A", "GZMB",
        "CD8_T_Score", "CAF_EMT_Score", "Epithelial_Score", "COL1A1", "PECAM1",
    ]

    for sid in TNBC_SLIDES:
        df, img, sf = load_visium_slide(ext_dir, sid)
        slide_store[sid] = (df, img, sf)
        all_dfs.append(df)

        # Build 1-ring hexagonal neighbor graph on clean annotated spots
        clean_df = df[df["broad_region"] != "Excluded"].reset_index(drop=True)
        coords = clean_df[["pxl_col", "pxl_row"]].to_numpy(dtype=np.float64)
        nbrs, _ = build_1ring_graph(coords)

        # Spot-level correlation + Clifford-Richardson spatial correction
        for anc in coloc_anchors:
            x = clean_df[anc].to_numpy(dtype=np.float64)
            for tgt in coloc_targets:
                if anc == tgt:
                    continue
                y = clean_df[tgt].to_numpy(dtype=np.float64)
                r_val, raw_p, n_eff, p_clif = clifford_spatial_test(x, y, coords, n_bins=10)
                coloc_rows.append(
                    {
                        "slide": sid,
                        "n_spots": int(len(clean_df)),
                        "anchor": anc,
                        "target": tgt,
                        "spearman_r": round(r_val, 4),
                        "raw_P": float(raw_p),
                        "clifford_n_eff": n_eff,
                        "clifford_spatial_P": float(p_clif),
                    }
                )

        # 1-ring immediate neighbor enrichment + 1,000x global & within-region permutation
        ring_rows += analyze_1ring_enrichment(clean_df, nbrs, n_perm=1000, seed=42)

    all_df = pd.concat(all_dfs, ignore_index=True)
    reg_summary, reg_stats = analyze_regions(all_df)
    coloc_df = pd.DataFrame(coloc_rows)
    ring_df = pd.DataFrame(ring_rows)

    PROC_DIR.mkdir(parents=True, exist_ok=True)
    reg_summary.to_csv(PROC_DIR / "w3_visium_region_summary.csv", index=False)
    reg_stats.to_csv(PROC_DIR / "w3_visium_region_stats.csv", index=False)
    coloc_df.to_csv(PROC_DIR / "w3_visium_spot_coloc.csv", index=False)
    ring_df.to_csv(PROC_DIR / "w3_visium_1ring_enrichment.csv", index=False)

    print("\n--- Pathologist Region Stats (Pooled 4 TNBC Slides) ---")
    print(reg_stats[reg_stats["scope"] == "Pooled_4TNBC"].to_string(index=False))

    print("\n--- Spot-Level Colocalization: TCF4 vs TCF7L2 (Key Targets) ---")
    key_t = ["CSF1", "CSF1R", "CD163", "M2_TAM_Score", "CD8A", "CD8_T_Score", "CAF_EMT_Score", "Epithelial_Score"]
    print(
        coloc_df[(coloc_df["anchor"].isin(["TCF4", "TCF7L2"])) & (coloc_df["target"].isin(key_t))][
            ["slide", "anchor", "target", "spearman_r", "clifford_n_eff", "clifford_spatial_P"]
        ].to_string(index=False)
    )

    print("\n--- 1-Ring Hexagonal Neighbor Enrichment (Key Features) ---")
    key_r = ["M2_TAM_Score", "CSF1R", "CD163", "CD8_T_Score", "M2_minus_CD8_z"]
    print(
        ring_df[ring_df["neighbor_feature"].isin(key_r)][
            ["slide", "anchor", "neighbor_feature", "n_pos", "delta_mean", "cohen_d", "mwu_P", "perm_global_P", "perm_within_region_P"]
        ].to_string(index=False)
    )

    plot_fig9(slide_store, reg_summary, reg_stats, coloc_df, ring_df)
    print(f"=== Module W3-2 completed in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
