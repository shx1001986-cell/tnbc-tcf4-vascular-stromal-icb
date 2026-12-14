#!/usr/bin/env python3
"""
Module W2-4: GSE176078 (Wu et al., Nature Genetics 2021) TNBC Single-Cell RNA-seq
             Cell-of-Origin Deconfounding, Pure Tumor-Intrinsic Validation & CSF1-CSF1R Signaling.

Memory-safe design:
  - Streams count_matrix_sparse.mtx while filtering to ONLY TNBC cells (subtype == 'TNBC',
    ~42k cells across 10 TNBC tumors) into a float32 scipy.sparse matrix (< 1.5 GB RAM).
  - Enforces Red Line 1: Strictly keeps TCF4 (bHLH/E2-2) and TCF7L2 (Wnt) distinct.
  - Enforces Red Line 2: 100% real NCBI GEO GSE176078 single-cell data.
"""

from __future__ import annotations

import gc
import json
import tarfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import scanpy as sc
from scipy import sparse
from scipy.stats import mannwhitneyu, spearmanr
from statsmodels.stats.multitest import multipletests

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "gse176078"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "figures"

GSE176078_TAR_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE176nnn/GSE176078/suppl/"
    "GSE176078_Wu_etal_2021_BRCA_scRNASeq.tar.gz"
)

PANEL_GENES = [
    "TCF4", "TCF7L2", "USP10", "ZEB1", "SNAI2", "VIM", "CDH1",
    "CSF1", "CSF1R", "CD163", "MRC1", "GPX4", "ACSL4", "SLC7A11",
]
DE_GENES = ["ZEB1", "SNAI2", "VIM", "CDH1", "CSF1", "ACSL4", "GPX4", "SLC7A11", "USP10", "TCF7L2"]
ATTRIB_GENES = ["TCF4", "TCF7L2", "USP10", "ZEB1", "SNAI2", "CSF1", "CSF1R", "GPX4", "ACSL4"]


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": "project_tnbc_rt/2.0 (academic-research; python-requests)"})
    return s


def download_and_extract_gse176078(session: requests.Session) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ext_dir = RAW_DIR / "extracted"
    ext_dir.mkdir(parents=True, exist_ok=True)

    # Check if already extracted
    existing_mtx = list(ext_dir.rglob("count_matrix_sparse.mtx"))
    if existing_mtx:
        print(f"  [Cache] Using extracted GSE176078 directory: {existing_mtx[0].parent}")
        return existing_mtx[0].parent

    tar_path = RAW_DIR / "GSE176078_Wu_etal_2021_BRCA_scRNASeq.tar.gz"
    if not (tar_path.exists() and tar_path.stat().st_size > 100_000_000):
        print(f"  [Download] Fetching {GSE176078_TAR_URL} ...")
        try:
            with session.get(GSE176078_TAR_URL, stream=True, timeout=300) as r:
                r.raise_for_status()
                total = int(r.headers.get("Content-Length", 0))
                written = 0
                with open(tar_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 512):
                        if chunk:
                            f.write(chunk)
                            written += len(chunk)
                print(f"  [Saved] {tar_path.name} ({written / 1e6:.1f} MB / expected {total / 1e6:.1f} MB)")
        except Exception as e:
            if "NameResolutionError" in str(e) or "getaddrinfo failed" in str(e):
                raise RuntimeError(f"DNS unavailable for {GSE176078_TAR_URL}: {e}") from e
            raise

    print(f"  [Extract] Extracting {tar_path.name} ...")
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(path=ext_dir)
    found = list(ext_dir.rglob("count_matrix_sparse.mtx"))
    assert found, f"count_matrix_sparse.mtx not found after extracting {tar_path}"
    print(f"  [Extracted] Matrix dir: {found[0].parent}")
    return found[0].parent


def load_tnbc_sparse_anndata(mat_dir: Path) -> ad.AnnData:
    """
    Stream count_matrix_sparse.mtx keeping ONLY TNBC cells (subtype == 'TNBC')
    to keep peak RAM < 1.5 GB and avoid OOM.
    """
    cache_h5ad = PROC_DIR / "w2_gse176078_tnbc_subset.h5ad"
    if cache_h5ad.exists():
        print(f"  [Cache] Loading pre-filtered TNBC AnnData: {cache_h5ad.name}")
        return sc.read_h5ad(cache_h5ad)

    meta = pd.read_csv(mat_dir / "metadata.csv", index_col=0)
    barcodes = pd.read_csv(mat_dir / "count_matrix_barcodes.tsv", header=None, sep="\t")[0].astype(str).tolist()
    genes_df = pd.read_csv(mat_dir / "count_matrix_genes.tsv", header=None, sep="\t")
    gene_names = genes_df[0].astype(str).tolist()

    print(f"  Full GSE176078 atlas: genes={len(gene_names)}, barcodes={len(barcodes)}, meta={meta.shape}")
    print(f"  Metadata columns: {list(meta.columns)}")
    if "subtype" in meta.columns:
        print(f"  Subtypes: {meta['subtype'].value_counts().to_dict()}")

    # Align metadata to barcode order and select TNBC cells ONLY
    meta = meta.reindex(barcodes)
    sub_col = next((c for c in meta.columns if c.lower() == "subtype"), None)
    assert sub_col is not None, f"No 'subtype' column in metadata.csv: {list(meta.columns)}"
    tnbc_mask = meta[sub_col].astype(str).str.strip().str.upper() == "TNBC"
    tnbc_old_cols = np.where(tnbc_mask.to_numpy())[0]  # 0-based column indices in full matrix
    n_tnbc = len(tnbc_old_cols)
    print(f"  Filtering strictly to TNBC cells: n={n_tnbc} / {len(barcodes)} ({100*n_tnbc/len(barcodes):.1f}%)")

    # Build fast array lookup: 1-based MTX col -> 0-based TNBC col (-1 if not TNBC)
    col_remap = np.full(len(barcodes) + 1, -1, dtype=np.int32)
    col_remap[tnbc_old_cols + 1] = np.arange(n_tnbc, dtype=np.int32)

    # Stream MatrixMarket triplets in chunks to avoid loading full 100k-cell matrix
    mtx_path = mat_dir / "count_matrix_sparse.mtx"
    print(f"  Streaming {mtx_path.name} for TNBC columns only...")
    rows_chunks: List[np.ndarray] = []
    cols_chunks: List[np.ndarray] = []
    vals_chunks: List[np.ndarray] = []

    with open(mtx_path, "r", encoding="utf-8") as f:
        # Skip MatrixMarket header & comments
        line = f.readline()
        while line.startswith("%"):
            line = f.readline()
        dims = line.strip().split()
        n_rows_mtx, n_cols_mtx, nnz_total = int(dims[0]), int(dims[1]), int(dims[2])
        print(f"  MTX header: rows={n_rows_mtx}, cols={n_cols_mtx}, nnz={nnz_total:,}")

        # Read in batches of 2,000,000 lines using pandas C engine for speed + tiny RAM
        reader = pd.read_csv(
            f,
            sep=r"\s+",
            header=None,
            names=["r", "c", "v"],
            dtype={"r": np.int32, "c": np.int32, "v": np.float32},
            chunksize=2_000_000,
        )
        for chunk in reader:
            new_c = col_remap[chunk["c"].to_numpy()]
            keep = new_c >= 0
            if np.any(keep):
                rows_chunks.append(chunk["r"].to_numpy()[keep] - 1)
                cols_chunks.append(new_c[keep])
                vals_chunks.append(chunk["v"].to_numpy()[keep])

    all_r = np.concatenate(rows_chunks)
    all_c = np.concatenate(cols_chunks)
    all_v = np.concatenate(vals_chunks)
    del rows_chunks, cols_chunks, vals_chunks
    gc.collect()

    print(f"  Retained TNBC non-zero entries: {len(all_v):,} ({100*len(all_v)/nnz_total:.1f}% of atlas)")
    # Build cells x genes CSR matrix (standard AnnData orientation)
    mat_csr = sparse.coo_matrix(
        (all_v, (all_c, all_r)), shape=(n_tnbc, n_rows_mtx), dtype=np.float32
    ).tocsr()
    del all_r, all_c, all_v
    gc.collect()

    obs_tnbc = meta.iloc[tnbc_old_cols].copy()
    obs_tnbc.index = [barcodes[i] for i in tnbc_old_cols]
    var_df = pd.DataFrame(index=pd.Index(gene_names, name="gene_symbol"))
    # Deduplicate gene names if any
    adata = ad.AnnData(X=mat_csr, obs=obs_tnbc, var=var_df)
    adata.var_names_make_unique()

    # Keep raw UMI counts in layer, normalize X to log1p(CP10K)
    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    # RED LINE 1 verification
    assert "TCF4" in adata.var_names and "TCF7L2" in adata.var_names, "TCF4 or TCF7L2 missing in GSE176078!"
    v_tcf4 = np.asarray(adata[:, "TCF4"].X.todense()).ravel()
    v_tcf7l2 = np.asarray(adata[:, "TCF7L2"].X.todense()).ravel()
    assert float(np.max(np.abs(v_tcf4 - v_tcf7l2))) > 0.1, "RED LINE 1 VIOLATION in GSE176078!"
    print(
        f"  [RED LINE 1 PASS] TNBC scRNA TCF4 (%pos={100*(v_tcf4>0).mean():.1f}%) vs "
        f"TCF7L2 (%pos={100*(v_tcf7l2>0).mean():.1f}%) distinct."
    )

    adata.write_h5ad(cache_h5ad, compression="gzip")
    print(f"  [Saved] {cache_h5ad.name}: shape={adata.shape}")
    return adata


def fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "NA"
    if p < 1e-4:
        return f"{p:.2e}"
    if p < 0.001:
        return f"{p:.4f}"
    return f"{p:.3f}"


def main() -> int:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    session = make_session()

    print("\n[Step 1] Acquiring & loading GSE176078 TNBC single-cell sparse matrix...")
    mat_dir = download_and_extract_gse176078(session)
    adata = load_tnbc_sparse_anndata(mat_dir)

    # Inspect metadata columns for patient, celltype_major, celltype_minor
    pat_col = next((c for c in ["orig.ident", "patient", "Patient", "sample"] if c in adata.obs.columns), adata.obs.columns[0])
    maj_col = next((c for c in ["celltype_major", "Celltype_major"] if c in adata.obs.columns), None)
    min_col = next((c for c in ["celltype_minor", "Celltype_minor"] if c in adata.obs.columns), None)
    assert maj_col is not None and min_col is not None, f"Missing celltype columns: {list(adata.obs.columns)}"

    patients = sorted(adata.obs[pat_col].astype(str).unique().tolist())
    print(f"  TNBC cells={adata.n_obs:,}, TNBC patients={len(patients)}: {patients}")
    print(f"  celltype_major counts:\n{adata.obs[maj_col].value_counts().to_string()}")
    print(f"  celltype_minor (Myeloid/pDC/Macrophage check):")
    myel_minors = adata.obs.loc[adata.obs[maj_col] == "Myeloid", min_col].value_counts()
    print(myel_minors.to_string())

    # Build refined cell-type label splitting Myeloid -> pDC (from celltype_subset), Macrophage, Monocyte/cDC
    sub_col = next((c for c in ["celltype_subset", "Celltype_subset"] if c in adata.obs.columns), None)

    def _refine_ct(row) -> str:
        maj = str(row[maj_col]).strip()
        mn = str(row[min_col]).strip()
        sb = str(row[sub_col]).strip() if sub_col else ""
        if maj == "Myeloid":
            if "pdc" in sb.lower() or "pdc" in mn.lower() or "plasmacytoid" in sb.lower():
                return "Myeloid: pDC"
            if "macrophage" in mn.lower():
                return "Myeloid: Macrophage"
            return "Myeloid: Monocyte/cDC"
        return maj

    adata.obs["ct_refined"] = adata.obs.apply(_refine_ct, axis=1)

    # Extract dense submatrix ONLY for our 14 panel genes (42k x 14 = 2.3 MB!)
    present_genes = [g for g in PANEL_GENES if g in adata.var_names]
    expr_log = pd.DataFrame(
        np.asarray(adata[:, present_genes].X.todense()),
        index=adata.obs_names,
        columns=present_genes,
    )
    expr_umi = pd.DataFrame(
        np.asarray(adata[:, present_genes].layers["counts"].todense()),
        index=adata.obs_names,
        columns=present_genes,
    )
    obs = adata.obs[[pat_col, maj_col, min_col, "ct_refined"]].copy()

    # =========================================================================
    # Analysis 1: Cell-Type Expression Atlas (celltype_major + refined Myeloid)
    # =========================================================================
    print("\n[Step 2] Computing cell-type expression atlas (% expressed & mean log1p CP10K)...")
    ct_order = [
        "Cancer Epithelial",
        "Normal Epithelial",
        "CAFs",
        "Endothelial",
        "PVL",
        "Myeloid: pDC",
        "Myeloid: Macrophage",
        "Myeloid: Monocyte/cDC",
        "T-cells",
        "B-cells",
        "Plasmablasts",
    ]
    ct_order = [c for c in ct_order if c in obs["ct_refined"].unique()]
    # Add any remaining categories if present
    for c in obs["ct_refined"].unique():
        if c not in ct_order:
            ct_order.append(c)

    atlas_rows = []
    for ct in ct_order:
        mask = (obs["ct_refined"] == ct).to_numpy()
        n_c = int(mask.sum())
        for g in present_genes:
            v_log = expr_log[g].to_numpy()[mask]
            v_umi = expr_umi[g].to_numpy()[mask]
            atlas_rows.append(
                {
                    "celltype": ct,
                    "n_cells": n_c,
                    "gene": g,
                    "pct_expressed": round(100.0 * float((v_umi > 0).mean()), 2),
                    "mean_log1p_cp10k": round(float(v_log.mean()), 4),
                    "mean_umi": round(float(v_umi.mean()), 4),
                    "total_umi": float(v_umi.sum()),
                }
            )
    atlas_df = pd.DataFrame(atlas_rows)
    atlas_df.to_csv(PROC_DIR / "w2_scrna_celltype_expr.csv", index=False)

    print("  TCF4 (6925) vs TCF7L2 (6934) expression across TNBC cell types:")
    tcf_view = atlas_df[atlas_df["gene"].isin(["TCF4", "TCF7L2", "USP10", "ZEB1", "CSF1", "CSF1R"])].pivot(
        index="celltype", columns="gene", values="pct_expressed"
    ).reindex(ct_order)
    print("  [% Expressed]:")
    print(tcf_view.to_string())

    # =========================================================================
    # Analysis 2: Pseudo-Bulk UMI Signal Attribution (The Deconfounding Test!)
    # =========================================================================
    print("\n[Step 3] Quantifying Bulk UMI Signal Attribution across TNBC compartments...")
    # Group compartments cleanly for attribution summary
    def _attrib_bucket(ct: str) -> str:
        if ct == "Cancer Epithelial":
            return "Cancer Epithelial"
        if ct == "CAFs":
            return "CAFs"
        if ct == "Endothelial":
            return "Endothelial"
        if ct == "PVL":
            return "PVL"
        if ct == "Myeloid: pDC":
            return "pDC"
        if ct.startswith("Myeloid:"):
            return "Macrophage/Other Myeloid"
        if ct in ("T-cells", "B-cells", "Plasmablasts"):
            return "Lymphocytes (T/B/Plasma)"
        return "Normal Epithelial"

    obs["attrib_bucket"] = obs["ct_refined"].map(_attrib_bucket)
    bucket_order = [
        "Cancer Epithelial",
        "CAFs",
        "Endothelial",
        "PVL",
        "pDC",
        "Macrophage/Other Myeloid",
        "Lymphocytes (T/B/Plasma)",
        "Normal Epithelial",
    ]
    bucket_order = [b for b in bucket_order if b in obs["attrib_bucket"].unique()]

    attrib_rows = []
    for g in ATTRIB_GENES:
        if g not in expr_umi.columns:
            continue
        tot_umi = float(expr_umi[g].sum())
        for b in bucket_order:
            m = (obs["attrib_bucket"] == b).to_numpy()
            b_umi = float(expr_umi[g].to_numpy()[m].sum())
            pooled_pct = 100.0 * b_umi / tot_umi if tot_umi > 0 else 0.0
            # Patient-level mean & median share across the 10 TNBC patients
            pat_pcts = []
            for p in patients:
                pm = (obs[pat_col].astype(str) == p).to_numpy()
                ptot = float(expr_umi[g].to_numpy()[pm].sum())
                if ptot > 0:
                    pb = float(expr_umi[g].to_numpy()[pm & m].sum())
                    pat_pcts.append(100.0 * pb / ptot)
            attrib_rows.append(
                {
                    "gene": g,
                    "compartment": b,
                    "n_cells": int(m.sum()),
                    "cell_fraction_pct": round(100.0 * float(m.mean()), 2),
                    "total_umi": round(b_umi, 1),
                    "pooled_umi_share_pct": round(pooled_pct, 2),
                    "patient_median_share_pct": round(float(np.median(pat_pcts)), 2) if pat_pcts else 0.0,
                    "patient_mean_share_pct": round(float(np.mean(pat_pcts)), 2) if pat_pcts else 0.0,
                }
            )
    attrib_df = pd.DataFrame(attrib_rows)
    attrib_df.to_csv(PROC_DIR / "w2_scrna_pseudobulk_attribution.csv", index=False)

    print("\n  === CRITICAL: TNBC Total TCF4 (6925) UMI Signal Attribution ===")
    print(
        attrib_df[attrib_df["gene"] == "TCF4"][
            ["compartment", "n_cells", "cell_fraction_pct", "pooled_umi_share_pct", "patient_median_share_pct"]
        ].to_string(index=False)
    )

    # =========================================================================
    # Analysis 3: Pure Tumor-Intrinsic Validation (Cancer Epithelial ONLY!)
    # =========================================================================
    print("\n[Step 4] Pure Tumor-Intrinsic Analysis (Cancer Epithelial ONLY: TCF4+ vs TCF4-)...")
    ce_mask = (obs[maj_col] == "Cancer Epithelial").to_numpy()
    ce_log = expr_log.iloc[ce_mask].copy()
    ce_umi = expr_umi.iloc[ce_mask].copy()
    ce_obs = obs.iloc[ce_mask].copy()

    # Convert log1p(CP10K) back to linear CP10K for exact log2FC
    ce_cp10k = np.expm1(ce_log)
    tcf4_pos = (ce_umi["TCF4"] > 0).to_numpy()
    n_ce = len(ce_log)
    n_pos = int(tcf4_pos.sum())
    n_neg = int((~tcf4_pos).sum())
    print(f"  Pure Cancer Epithelial cells: total={n_ce:,}, TCF4+={n_pos:,} ({100*n_pos/n_ce:.2f}%), TCF4-={n_neg:,}")

    # Patient-level pure-tumor pseudo-bulk (CPM normalized within Cancer Epithelial per patient)
    pat_pb_rows = []
    for p in patients:
        pm = (ce_obs[pat_col].astype(str) == p).to_numpy()
        if pm.sum() < 20:
            continue
        # Total library UMI of this patient's Cancer Epithelial cells from full adata
        ce_idx = np.where(ce_mask)[0][pm]
        lib_umi = float(adata.layers["counts"][ce_idx].sum())
        row_d = {"patient": p, "n_cancer_cells": int(pm.sum()), "cancer_tcf4_pos_pct": round(100.0 * float((ce_umi["TCF4"].to_numpy()[pm] > 0).mean()), 2)}
        for g in present_genes:
            g_umi = float(ce_umi[g].to_numpy()[pm].sum())
            row_d[f"PB_{g}"] = float(np.log2((g_umi / max(lib_umi, 1.0)) * 1e6 + 1.0))
        pat_pb_rows.append(row_d)
    pat_pb = pd.DataFrame(pat_pb_rows)

    de_rows = []
    for g in DE_GENES:
        if g not in ce_log.columns:
            continue
        v_pos = ce_log[g].to_numpy()[tcf4_pos]
        v_neg = ce_log[g].to_numpy()[~tcf4_pos]
        cp_pos = float(ce_cp10k[g].to_numpy()[tcf4_pos].mean())
        cp_neg = float(ce_cp10k[g].to_numpy()[~tcf4_pos].mean())
        log2fc = float(np.log2((cp_pos + 0.01) / (cp_neg + 0.01)))
        pct_pos = 100.0 * float((ce_umi[g].to_numpy()[tcf4_pos] > 0).mean())
        pct_neg = 100.0 * float((ce_umi[g].to_numpy()[~tcf4_pos] > 0).mean())
        _, p_wilc = mannwhitneyu(v_pos, v_neg, alternative="two-sided")

        # Also patient-level pure-tumor Spearman r (n=10 TNBC patients)
        r_pb, p_pb = spearmanr(pat_pb["PB_TCF4"], pat_pb[f"PB_{g}"]) if len(pat_pb) >= 5 else (np.nan, np.nan)
        de_rows.append(
            {
                "gene": g,
                "n_cancer_TCF4pos": n_pos,
                "n_cancer_TCF4neg": n_neg,
                "pct_expr_in_TCF4pos": round(pct_pos, 2),
                "pct_expr_in_TCF4neg": round(pct_neg, 2),
                "mean_log1p_TCF4pos": round(float(v_pos.mean()), 4),
                "mean_log1p_TCF4neg": round(float(v_neg.mean()), 4),
                "log2FC_TCF4pos_vs_neg": round(log2fc, 4),
                "wilcoxon_P": float(p_wilc),
                "patient_pseudobulk_n": int(len(pat_pb)),
                "patient_pseudobulk_r": round(float(r_pb), 3) if np.isfinite(r_pb) else np.nan,
                "patient_pseudobulk_P": float(p_pb) if np.isfinite(p_pb) else np.nan,
            }
        )
    de_df = pd.DataFrame(de_rows)
    _, de_df["wilcoxon_FDR"], _, _ = multipletests(de_df["wilcoxon_P"], method="fdr_bh")
    de_df.to_csv(PROC_DIR / "w2_scrna_cancer_intrinsic_de.csv", index=False)

    print("\n  === Pure Cancer Epithelial DE (TCF4+ vs TCF4-) & Patient Pseudo-Bulk Corr ===")
    disp_de = de_df.copy()
    disp_de["wilcoxon_FDR"] = disp_de["wilcoxon_FDR"].map(fmt_p)
    disp_de["patient_pseudobulk_P"] = disp_de["patient_pseudobulk_P"].map(fmt_p)
    print(
        disp_de[
            ["gene", "pct_expr_in_TCF4pos", "pct_expr_in_TCF4neg", "log2FC_TCF4pos_vs_neg", "wilcoxon_FDR", "patient_pseudobulk_r", "patient_pseudobulk_P"]
        ].to_string(index=False)
    )

    # =========================================================================
    # Analysis 4: CSF1 -> CSF1R Ligand-Receptor Communication (1000x Permutation)
    #             + Patient-Level Tumor TCF4 vs Macrophage Infiltration
    # =========================================================================
    print("\n[Step 5] Testing CSF1 -> CSF1R Communication (1000x permutation) & Patient Macrophage Link...")
    mac_mask = (obs["ct_refined"] == "Myeloid: Macrophage").to_numpy()
    if mac_mask.sum() < 20:
        mac_mask = (obs[maj_col] == "Myeloid").to_numpy()
    # Also isolate CD163+/CSF1R+ M2-like macrophages specifically
    m2_mac_mask = mac_mask & ((expr_umi["CD163"] > 0) | (expr_umi["CSF1R"] > 0)).to_numpy()
    caf_mask = (obs[maj_col] == "CAFs").to_numpy()

    mean_csf1r_mac = float(expr_log["CSF1R"].to_numpy()[mac_mask].mean())
    mean_csf1r_m2 = float(expr_log["CSF1R"].to_numpy()[m2_mac_mask].mean())

    ce_csf1_all = ce_log["CSF1"].to_numpy()
    mean_csf1_tcf4pos = float(ce_csf1_all[tcf4_pos].mean())
    mean_csf1_tcf4neg = float(ce_csf1_all[~tcf4_pos].mean())
    mean_csf1_caf = float(expr_log["CSF1"].to_numpy()[caf_mask].mean())

    score_pos_mac = mean_csf1_tcf4pos * mean_csf1r_mac
    score_neg_mac = mean_csf1_tcf4neg * mean_csf1r_mac
    score_caf_mac = mean_csf1_caf * mean_csf1r_mac
    score_pos_m2 = mean_csf1_tcf4pos * mean_csf1r_m2
    score_neg_m2 = mean_csf1_tcf4neg * mean_csf1r_m2
    obs_diff_mac = score_pos_mac - score_neg_mac
    obs_diff_m2 = score_pos_m2 - score_neg_m2

    # 1000-iteration label permutation test (permuting TCF4+ label within Cancer Epithelial)
    rng = np.random.default_rng(42)
    n_perm = 1000
    perm_diffs_mac = np.empty(n_perm, dtype=float)
    perm_diffs_m2 = np.empty(n_perm, dtype=float)
    for b in range(n_perm):
        perm_idx = rng.permutation(n_ce)
        p_pos = perm_idx[:n_pos]
        p_neg = perm_idx[n_pos:]
        d_csf1 = float(ce_csf1_all[p_pos].mean() - ce_csf1_all[p_neg].mean())
        perm_diffs_mac[b] = d_csf1 * mean_csf1r_mac
        perm_diffs_m2[b] = d_csf1 * mean_csf1r_m2

    perm_p_mac = float((np.sum(np.abs(perm_diffs_mac) >= abs(obs_diff_mac)) + 1) / (n_perm + 1))
    perm_p_m2 = float((np.sum(np.abs(perm_diffs_m2) >= abs(obs_diff_m2)) + 1) / (n_perm + 1))

    print(f"  Macrophage cells: all={int(mac_mask.sum())}, CD163+/CSF1R+ M2-like={int(m2_mac_mask.sum())}")
    print(f"  CSF1->CSF1R (TCF4+ Cancer -> Macrophage): {score_pos_mac:.4f} vs TCF4- Cancer: {score_neg_mac:.4f} (Delta={obs_diff_mac:+.4f}, 1000x perm P={perm_p_mac:.4f})")
    print(f"  CSF1->CSF1R (TCF4+ Cancer -> CD163+/CSF1R+ Mac): {score_pos_m2:.4f} vs TCF4- Cancer: {score_neg_m2:.4f} (Delta={obs_diff_m2:+.4f}, 1000x perm P={perm_p_m2:.4f})")
    print(f"  CSF1->CSF1R benchmark (CAFs -> Macrophage): {score_caf_mac:.4f}")

    # Patient-level Macrophage proportion vs Cancer Epithelial TCF4 & CAF proportion
    pat_extra = []
    for _, prow in pat_pb.iterrows():
        p = prow["patient"]
        pm = (obs[pat_col].astype(str) == p).to_numpy()
        n_tot_p = int(pm.sum())
        n_mac_p = int((pm & mac_mask).sum())
        n_caf_p = int((pm & caf_mask).sum())
        n_non_ep = int((pm & (~ce_mask)).sum())
        # Bulk TCF4 CPM across ALL cells in patient
        p_idx = np.where(pm)[0]
        p_lib = float(adata.layers["counts"][p_idx].sum())
        bulk_tcf4 = float(np.log2((float(expr_umi["TCF4"].to_numpy()[pm].sum()) / max(p_lib, 1.0)) * 1e6 + 1.0))
        pat_extra.append(
            {
                "patient": p,
                "n_total_cells": n_tot_p,
                "mac_pct_all_cells": round(100.0 * n_mac_p / max(n_tot_p, 1), 2),
                "mac_pct_tme_cells": round(100.0 * n_mac_p / max(n_non_ep, 1), 2),
                "caf_pct_all_cells": round(100.0 * n_caf_p / max(n_tot_p, 1), 2),
                "bulk_PB_TCF4": round(bulk_tcf4, 4),
            }
        )
    pat_merged = pat_pb.merge(pd.DataFrame(pat_extra), on="patient", how="left")
    r_tum_mac, p_tum_mac = spearmanr(pat_merged["PB_TCF4"], pat_merged["mac_pct_all_cells"])
    r_tum_mac_tme, p_tum_mac_tme = spearmanr(pat_merged["PB_TCF4"], pat_merged["mac_pct_tme_cells"])
    r_bulk_mac, p_bulk_mac = spearmanr(pat_merged["bulk_PB_TCF4"], pat_merged["mac_pct_all_cells"])
    r_bulk_caf, p_bulk_caf = spearmanr(pat_merged["bulk_PB_TCF4"], pat_merged["caf_pct_all_cells"])
    print(f"  Patient-level (n={len(pat_merged)} TNBC):")
    print(f"    Pure Tumor-Epithelial TCF4 vs Macrophage % (all cells): r={r_tum_mac:+.3f}, P={p_tum_mac:.4f}")
    print(f"    Pure Tumor-Epithelial TCF4 vs Macrophage % (TME cells): r={r_tum_mac_tme:+.3f}, P={p_tum_mac_tme:.4f}")
    print(f"    Whole-Sample Bulk TCF4     vs Macrophage % (all cells): r={r_bulk_mac:+.3f}, P={p_bulk_mac:.4f}")
    print(f"    Whole-Sample Bulk TCF4     vs CAF % (all cells):        r={r_bulk_caf:+.3f}, P={p_bulk_caf:.4f}")

    pat_merged.to_csv(PROC_DIR / "w2_scrna_csf1_comm_patient.csv", index=False)
    comm_summary = {
        "n_tnbc_cells": int(adata.n_obs),
        "n_tnbc_patients": int(len(patients)),
        "n_tnbc_patients_ge20_cancer": int(len(pat_merged)),
        "n_cancer_epithelial": int(n_ce),
        "n_cancer_tcf4_pos": int(n_pos),
        "pct_cancer_tcf4_pos": round(100.0 * n_pos / n_ce, 2),
        "n_macrophage_all": int(mac_mask.sum()),
        "n_macrophage_m2_cd163_csf1r": int(m2_mac_mask.sum()),
        "csf1_csf1r_tcf4pos_cancer_to_mac": round(score_pos_mac, 4),
        "csf1_csf1r_tcf4neg_cancer_to_mac": round(score_neg_mac, 4),
        "csf1_csf1r_caf_to_mac": round(score_caf_mac, 4),
        "perm_p_tcf4pos_vs_neg_mac": round(perm_p_mac, 4),
        "csf1_csf1r_tcf4pos_cancer_to_m2mac": round(score_pos_m2, 4),
        "csf1_csf1r_tcf4neg_cancer_to_m2mac": round(score_neg_m2, 4),
        "perm_p_tcf4pos_vs_neg_m2mac": round(perm_p_m2, 4),
        "patient_r_tumor_tcf4_vs_mac_all": round(float(r_tum_mac), 3),
        "patient_p_tumor_tcf4_vs_mac_all": round(float(p_tum_mac), 4),
        "patient_r_tumor_tcf4_vs_mac_tme": round(float(r_tum_mac_tme), 3),
        "patient_p_tumor_tcf4_vs_mac_tme": round(float(p_tum_mac_tme), 4),
        "patient_r_bulk_tcf4_vs_caf_pct": round(float(r_bulk_caf), 3),
        "patient_p_bulk_tcf4_vs_caf_pct": round(float(p_bulk_caf), 4),
    }
    (PROC_DIR / "w2_scrna_comm_summary.json").write_text(json.dumps(comm_summary, indent=2), encoding="utf-8")

    # =========================================================================
    # Plot Fig 7: 4-Panel Publication-Grade Single-Cell Figure
    # =========================================================================
    plot_fig7(
        atlas_df=atlas_df,
        ct_order=ct_order,
        attrib_df=attrib_df,
        bucket_order=bucket_order,
        de_df=de_df,
        pat_merged=pat_merged,
        comm_summary=comm_summary,
    )
    print(f"\nSaved Fig7_scRNA_TCF4_CellOrigin_CSF1.png/.pdf to {FIG_DIR}")
    return 0


def plot_fig7(
    atlas_df: pd.DataFrame,
    ct_order: List[str],
    attrib_df: pd.DataFrame,
    bucket_order: List[str],
    de_df: pd.DataFrame,
    pat_merged: pd.DataFrame,
    comm_summary: Dict,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig = plt.figure(figsize=(17.2, 12.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.05], hspace=0.42, wspace=0.38)

    # --- Panel A: scRNA-seq DotPlot (celltype_major + Myeloid pDC/Macrophage split) ---
    ax_a = fig.add_subplot(gs[0, 0])
    dot_genes = ["TCF4", "TCF7L2", "USP10", "ZEB1", "SNAI2", "CSF1", "CSF1R", "CD163", "GPX4", "ACSL4"]
    dot_labels = ["TCF4\n(6925)", "TCF7L2\n(6934)", "USP10", "ZEB1", "SNAI2", "CSF1", "CSF1R", "CD163", "GPX4", "ACSL4"]

    piv_pct = atlas_df.pivot(index="celltype", columns="gene", values="pct_expressed").reindex(index=ct_order, columns=dot_genes)
    piv_mean = atlas_df.pivot(index="celltype", columns="gene", values="mean_log1p_cp10k").reindex(index=ct_order, columns=dot_genes)
    # Scale each gene column 0..1 for clear cross-celltype comparison while preserving raw scale in legend
    col_max = piv_mean.max(axis=0).replace(0, 1.0)
    piv_norm = piv_mean.divide(col_max, axis=1)

    xs, ys, sizes, cols = [], [], [], []
    for i, ct in enumerate(ct_order):
        for j, g in enumerate(dot_genes):
            pct = float(piv_pct.loc[ct, g])
            val = float(piv_norm.loc[ct, g])
            xs.append(j)
            ys.append(i)
            sizes.append(max(pct * 3.0, 4.0))
            cols.append(val)

    sc_pts = ax_a.scatter(xs, ys, s=sizes, c=cols, cmap="Reds", vmin=0.0, vmax=1.0, edgecolors="#333333", lw=0.5)
    ax_a.set_xticks(np.arange(len(dot_genes)))
    ax_a.set_xticklabels(dot_labels, fontsize=7.9, fontweight="bold")
    ax_a.set_yticks(np.arange(len(ct_order)))
    ct_counts = atlas_df.drop_duplicates("celltype").set_index("celltype")["n_cells"]
    ax_a.set_yticklabels([f"{ct} (n={int(ct_counts[ct]):,})" for ct in ct_order], fontsize=7.8)
    ax_a.invert_yaxis()
    ax_a.set_xlim(-0.6, len(dot_genes) - 0.4)
    ax_a.set_ylim(len(ct_order) - 0.4, -0.6)
    ax_a.grid(True, linestyle=":", alpha=0.35)
    ax_a.set_title("A. GSE176078 TNBC Cell-Type Expression Atlas (Dot Size = % Expr.)", fontweight="bold", fontsize=9.8, pad=10)
    cbar = fig.colorbar(sc_pts, ax=ax_a, fraction=0.04, pad=0.02)
    cbar.set_label("Relative Mean Expr. (Gene-scaled)", fontsize=7.9)
    # Clean size legend outside top or bottom-right
    for spct in [10, 40, 80]:
        ax_a.scatter([], [], s=spct * 3.0, c="#c0392b", edgecolors="#333333", lw=0.5, label=f"{spct}%")
    ax_a.legend(title="% Pos", loc="upper right", bbox_to_anchor=(1.0, -0.14), ncol=3, fontsize=7.6, title_fontsize=7.6, frameon=True)

    # --- Panel B: Pseudo-Bulk UMI Signal Attribution (%) Stacked Bar Chart ---
    ax_b = fig.add_subplot(gs[0, 1])
    bucket_colors = {
        "Cancer Epithelial": "#c0392b",
        "CAFs": "#e67e22",
        "Endothelial": "#2980b9",
        "PVL": "#8e44ad",
        "pDC": "#f1c40f",
        "Macrophage/Other Myeloid": "#16a085",
        "Lymphocytes (T/B/Plasma)": "#95a5a6",
        "Normal Epithelial": "#bdc3c7",
    }
    piv_attr = attrib_df.pivot(index="gene", columns="compartment", values="pooled_umi_share_pct").reindex(
        index=ATTRIB_GENES, columns=bucket_order
    ).fillna(0.0)
    gene_y = np.arange(len(ATTRIB_GENES))
    left = np.zeros(len(ATTRIB_GENES))
    for b in bucket_order:
        vals = piv_attr[b].to_numpy()
        ax_b.barh(
            gene_y, vals, left=left, height=0.66,
            color=bucket_colors.get(b, "#7f8c8d"), edgecolor="white", lw=0.5, label=b,
        )
        # Annotate segments >= 11% right inside the bar
        for yi, v, lft in zip(gene_y, vals, left):
            if v >= 11.0:
                txt_col = "white" if b in ("Cancer Epithelial", "Endothelial", "PVL", "Macrophage/Other Myeloid") else "#111111"
                ax_b.text(lft + v / 2.0, yi, f"{v:.0f}%", ha="center", va="center", fontsize=7.5, color=txt_col, fontweight="bold")
        left += vals

    ax_b.set_yticks(gene_y)
    ax_b.set_yticklabels(
        ["TCF4 (6925)" if g == "TCF4" else "TCF7L2 (6934)" if g == "TCF7L2" else g for g in ATTRIB_GENES],
        fontsize=8.6, fontweight="bold",
    )
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 100)
    ax_b.set_xlabel("Share of Total TNBC Pseudo-Bulk UMI Counts (%)", fontweight="bold")
    ax_b.set_title("B. Bulk Signal Deconfounding: Compartment Share of Total TNBC UMI", fontweight="bold", fontsize=9.8, pad=10)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.48, -0.14), ncol=4, fontsize=7.3, frameon=True)
    ax_b.grid(axis="x", linestyle=":", alpha=0.4)

    # --- Panel C: Pure Cancer Epithelial DE (TCF4+ vs TCF4- Cancer Cells ONLY) ---
    ax_c = fig.add_subplot(gs[1, 0])
    de_plot = de_df.sort_values("log2FC_TCF4pos_vs_neg", ascending=True).reset_index(drop=True)
    yc = np.arange(len(de_plot))
    fcs = de_plot["log2FC_TCF4pos_vs_neg"].to_numpy()
    fdrs = de_plot["wilcoxon_FDR"].to_numpy()
    cols_c = ["#c0392b" if v > 0 else "#2980b9" for v in fcs]

    ax_c.barh(yc, fcs, color=cols_c, alpha=0.86, edgecolor="#333333", lw=0.6, height=0.66)
    ax_c.axvline(0.0, color="#111111", lw=1.0)
    max_abs_fc = max(0.8, float(np.max(np.abs(fcs))))
    for yi, row in de_plot.iterrows():
        fc = row["log2FC_TCF4pos_vs_neg"]
        q = row["wilcoxon_FDR"]
        st = "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else " (NS)"
        off = max_abs_fc * 0.03 * (1 if fc >= 0 else -1)
        ha = "left" if fc >= 0 else "right"
        ax_c.text(
            fc + off, yi,
            f"{fc:+.2f}{st} [{row['pct_expr_in_TCF4pos']:.0f}% vs {row['pct_expr_in_TCF4neg']:.0f}%]",
            va="center", ha=ha, fontsize=7.5, fontweight="bold" if q < 0.05 else "normal", color="#111111",
        )
    ax_c.set_xlim(-max_abs_fc * 1.58, max_abs_fc * 1.72)
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(de_plot["gene"], fontsize=8.6, fontweight="bold")
    ax_c.set_xlabel("log2FC in Pure Cancer Epithelial (TCF4+ vs TCF4- Cells)  [% pos shown]", fontweight="bold")
    ax_c.set_title(
        f"C. Tumor-Intrinsic DE (Cancer Epithelial ONLY: TCF4+ n={comm_summary['n_cancer_tcf4_pos']:,} vs TCF4-)",
        fontweight="bold", fontsize=9.6, pad=10,
    )
    ax_c.grid(axis="x", linestyle=":", alpha=0.4)

    # --- Panel D: Split Subpanel (D1: CSF1->CSF1R Communication Bar; D2: Patient Tumor TCF4 vs Mac%) ---
    gs_d = gs[1, 1].subgridspec(1, 2, wspace=0.42)
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    ax_d2 = fig.add_subplot(gs_d[0, 1])

    comm_labels = ["TCF4+\nCancer", "TCF4-\nCancer", "CAFs\n(Bench)"]
    comm_vals = [
        comm_summary["csf1_csf1r_tcf4pos_cancer_to_mac"],
        comm_summary["csf1_csf1r_tcf4neg_cancer_to_mac"],
        comm_summary["csf1_csf1r_caf_to_mac"],
    ]
    bars_d = ax_d1.bar(
        np.arange(3), comm_vals, color=["#c0392b", "#7f8c8d", "#e67e22"],
        alpha=0.88, edgecolor="#333333", lw=0.7, width=0.60,
    )
    for b, v in zip(bars_d, comm_vals):
        ax_d1.text(b.get_x() + b.get_width() / 2.0, v + max(comm_vals) * 0.03, f"{v:.3f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold")
    ax_d1.set_ylim(0, max(comm_vals) * 1.35)
    ax_d1.set_xticks(np.arange(3))
    ax_d1.set_xticklabels(comm_labels, fontsize=8.0, fontweight="bold")
    ax_d1.set_ylabel("CSF1 -> CSF1R Score\n(Sender CSF1 x Mac CSF1R)", fontweight="bold", fontsize=8.3)
    ax_d1.set_title("D1. CSF1->CSF1R Comm.\n(to Macrophages)", fontweight="bold", fontsize=9.0, pad=8)
    ax_d1.text(
        0.5, 0.94, f"TCF4+ vs TCF4-\n1000x Perm P={comm_summary['perm_p_tcf4pos_vs_neg_mac']:.3f}",
        transform=ax_d1.transAxes, ha="center", va="top", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#bbbbbb", alpha=0.92),
    )
    ax_d1.grid(axis="y", linestyle=":", alpha=0.4)

    # D2: Patient-level pure Cancer Epithelial TCF4 vs Macrophage %
    ax_d2.scatter(
        pat_merged["PB_TCF4"], pat_merged["mac_pct_all_cells"],
        s=58, color="#16a085", edgecolors="#111111", lw=0.6, zorder=4,
    )
    if len(pat_merged) >= 4:
        m_p, b_p = np.polyfit(pat_merged["PB_TCF4"], pat_merged["mac_pct_all_cells"], 1)
        xs = np.linspace(pat_merged["PB_TCF4"].min(), pat_merged["PB_TCF4"].max(), 50)
        ax_d2.plot(xs, m_p * xs + b_p, color="#117864", lw=1.6, ls="--")
    ax_d2.text(
        0.04, 0.95,
        f"n={len(pat_merged)} TNBC pts\nr={comm_summary['patient_r_tumor_tcf4_vs_mac_all']:+.2f}, P={comm_summary['patient_p_tumor_tcf4_vs_mac_all']:.3f}",
        transform=ax_d2.transAxes, ha="left", va="top", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#bbbbbb", alpha=0.92),
    )
    ax_d2.set_xlabel("Pure Tumor-Epithelial\nTCF4 log2(CPM+1)", fontweight="bold", fontsize=8.2)
    ax_d2.set_ylabel("Macrophage % of All Cells", fontweight="bold", fontsize=8.2)
    ax_d2.set_title("D2. Tumor TCF4 vs\nMacrophage Infiltration", fontweight="bold", fontsize=9.0, pad=8)
    ax_d2.grid(True, linestyle=":", alpha=0.4)

    fig.suptitle(
        f"Fig 7. GSE176078 TNBC scRNA-seq (n={comm_summary['n_tnbc_cells']:,} cells, {comm_summary['n_tnbc_patients']} tumors): "
        "TCF4 (6925) Cell-of-Origin, Tumor-Intrinsic DE & CSF1-CSF1R Signaling",
        fontsize=12.0, fontweight="bold", y=0.988,
    )
    fig.savefig(FIG_DIR / "Fig7_scRNA_TCF4_CellOrigin_CSF1.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "Fig7_scRNA_TCF4_CellOrigin_CSF1.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
