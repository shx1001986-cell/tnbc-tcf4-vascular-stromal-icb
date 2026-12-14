#!/usr/bin/env python3
"""
Module 1: Public Cohort Automated Fetch, Cleaning & Gene Identity Audit.

Fetches real public data (NO simulated/mock data) from:
  1. METABRIC (cBioPortal REST API: brca_metabric)
  2. TCGA-BRCA PanCanAtlas 2018 (cBioPortal REST API: brca_tcga_pan_can_atlas_2018)
  3. I-SPY2 Neoadjuvant Cohort (NCBI GEO: GSE194040; chemotherapy +/- targeted/pembro, NO RT arm)

Enforces Scientific Red Lines:
  - Red Line 1: Strictly separates bHLH TCF4 (Entrez 6925, E2-2/ITF2) from Wnt effector
    TCF7L2 (Entrez 6934) by Entrez ID and asserts expression profiles are distinct.
  - Red Line 2: Never uses Affymetrix probe 211702_s_at (which maps to USP32, not USP10).
  - Red Line 3: Explicitly tags GSE194040 as neoadjuvant chemo +/- immuno (NO radiotherapy).
  - Red Line 5: Never touches 03_clinical_local/.
"""

from __future__ import annotations

import gzip
import io
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROC_DIR = PROJECT_ROOT / "data" / "processed"

CBIO_API = "https://www.cbioportal.org/api"
GEO_BASE = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE194nnn/GSE194040"

# Canonical HGNC symbol -> (known aliases in legacy datasets, verified NCBI Entrez Gene ID)
GENE_SPEC: List[Tuple[str, List[str], int]] = [
    # Core targets (6)
    ("USP10", ["USP10"], 9100),
    ("TCF4", ["TCF4", "E2-2", "ITF2", "SEF2"], 6925),       # RED LINE 1: bHLH TCF4 (6925)
    ("TCF7L2", ["TCF7L2"], 6934),                          # RED LINE 1: Wnt effector (6934)
    ("TRIM65", ["TRIM65"], 201292),
    ("LATS1", ["LATS1"], 9113),
    ("YAP1", ["YAP1", "YAP", "YAP65"], 10413),
    # Route A2: bHLH TCF4 - Ferroptosis - TAM - EMT (11)
    ("GPX4", ["GPX4", "PHGPx"], 2879),
    ("SLC7A11", ["SLC7A11", "xCT"], 23657),
    ("ACSL4", ["ACSL4", "FACL4"], 2182),
    ("CSF1", ["CSF1", "MCSF"], 1435),
    ("CSF1R", ["CSF1R", "CSF-1R", "FMS"], 1436),
    ("CD163", ["CD163"], 9332),
    ("MRC1", ["MRC1", "CD206"], 4360),
    ("VIM", ["VIM"], 7431),
    ("ZEB1", ["ZEB1", "TCF8"], 6935),
    ("SNAI2", ["SNAI2", "SLUG"], 6591),
    ("CDH1", ["CDH1"], 999),
    # Route A1: Axin1/Wnt - Immune Exclusion (14)
    ("AXIN1", ["AXIN1"], 8312),
    ("AXIN2", ["AXIN2"], 8313),
    ("CTNNB1", ["CTNNB1"], 1499),
    ("LEF1", ["LEF1"], 51176),
    ("MYC", ["MYC"], 4609),
    ("CCL4", ["CCL4", "MIP-1B"], 6351),
    ("CCL5", ["CCL5", "RANTES"], 6352),
    ("CXCL9", ["CXCL9", "MIG"], 4283),
    ("CXCL10", ["CXCL10", "IP-10"], 3627),
    ("CD8A", ["CD8A"], 925),
    ("CD8B", ["CD8B"], 926),
    ("CLEC9A", ["CLEC9A", "DNGR1"], 283420),
    ("BATF3", ["BATF3", "SNFT"], 55509),
    ("VTCN1", ["VTCN1", "B7-H4", "B7H4", "B7S1"], 79679),
    # Route B: TRIM65 - Hippo - Ferroptosis - Lactate - Innate sensing (10)
    ("CCN2", ["CCN2", "CTGF"], 1490),
    ("CCN1", ["CCN1", "CYR61"], 3491),
    ("IREB2", ["IREB2", "IRP2"], 3658),
    ("PDK4", ["PDK4"], 5166),
    ("LDHA", ["LDHA"], 3939),
    ("EP300", ["EP300", "P300"], 2033),
    ("STING1", ["STING1", "TMEM173", "STING", "MPYS"], 340061),
    ("CGAS", ["CGAS", "MB21D1", "C6orf150"], 115004),
    ("IFIH1", ["IFIH1", "MDA5"], 64135),
    ("IRF3", ["IRF3"], 3661),
]

CANONICAL_GENES = [g[0] for g in GENE_SPEC]
ENTREZ_TO_CANONICAL = {entrez: sym for sym, _, entrez in GENE_SPEC}
CANONICAL_TO_ENTREZ = {sym: entrez for sym, _, entrez in GENE_SPEC}
CANONICAL_TO_ALIASES = {sym: aliases for sym, aliases, _ in GENE_SPEC}

FORBIDDEN_PROBES = {"211702_s_at"}  # RED LINE 2: maps to USP32, NOT USP10


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update(
        {
            "User-Agent": "project_tnbc_rt/1.0 (bioinfo-audit; python-requests)",
            "Accept": "application/json",
        }
    )
    return s


def http_request_with_retry(
    session: requests.Session,
    method: str,
    url: str,
    max_retries: int = 5,
    timeout: int = 90,
    **kwargs,
) -> requests.Response:
    last_exc = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = session.request(method, url, timeout=timeout, **kwargs)
            if resp.status_code in (429, 500, 502, 503, 504):
                wait = min(2 ** attempt, 20)
                print(f"  [Retry {attempt}/{max_retries}] HTTP {resp.status_code} on {url}, waiting {wait}s...")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp
        except Exception as exc:
            last_exc = exc
            wait = min(2 ** attempt, 20)
            print(f"  [Retry {attempt}/{max_retries}] Error on {url}: {exc}. Waiting {wait}s...")
            time.sleep(wait)
    raise RuntimeError(f"Failed HTTP {method} {url} after {max_retries} attempts: {last_exc}")


def verify_cbioportal_gene_ids(session: requests.Session) -> Dict[int, str]:
    """
    Query cBioPortal /api/genes/fetch by ENTREZ_GENE_ID to verify every single gene ID
    in GENE_SPEC resolves to the intended gene and enforce Red Line 1 (TCF4=6925 vs TCF7L2=6934).
    """
    print("\n[Step 1] Verifying 41 core gene identities via cBioPortal /api/genes/fetch...")
    entrez_ids = [str(entrez) for _, _, entrez in GENE_SPEC]
    resp = http_request_with_retry(
        session,
        "POST",
        f"{CBIO_API}/genes/fetch",
        params={"geneIdType": "ENTREZ_GENE_ID"},
        json=entrez_ids,
    )
    genes_info = resp.json()
    cbio_map: Dict[int, str] = {
        int(item["entrezGeneId"]): str(item["hugoGeneSymbol"]) for item in genes_info
    }

    # Strict Red Line 1 assertions
    assert cbio_map.get(6925) == "TCF4", f"RED LINE 1 VIOLATION: Entrez 6925 resolved to {cbio_map.get(6925)}"
    assert cbio_map.get(6934) == "TCF7L2", f"RED LINE 1 VIOLATION: Entrez 6934 resolved to {cbio_map.get(6934)}"

    for canon, aliases, eid in GENE_SPEC:
        cbio_sym = cbio_map.get(eid)
        assert cbio_sym is not None, f"Entrez ID {eid} ({canon}) not found in cBioPortal!"
        valid_upper = {a.upper() for a in aliases} | {canon.upper()}
        if cbio_sym.upper() not in valid_upper:
            raise AssertionError(
                f"Gene identity mismatch for {canon} (Entrez {eid}): cBioPortal returned '{cbio_sym}'"
            )

    print(
        f"  Verified all {len(GENE_SPEC)} Entrez IDs in cBioPortal: "
        f"TCF4 -> Entrez 6925 ({cbio_map[6925]}), TCF7L2 -> Entrez 6934 ({cbio_map[6934]})."
    )
    return cbio_map


def parse_status_binary(series: pd.Series) -> pd.Series:
    """Convert cBioPortal survival status ('1:DECEASED', '0:LIVING', '1:Recurred', etc.) to 1/0."""
    def _parse(val):
        if pd.isna(val):
            return np.nan
        s = str(val).strip()
        if s == "" or s.lower() in ("na", "nan", "[not available]", "unknown"):
            return np.nan
        if s.startswith("1:") or s == "1":
            return 1.0
        if s.startswith("0:") or s == "0":
            return 0.0
        su = s.upper()
        if any(k in su for k in ("DECEASED", "DEAD", "RECURRED", "PROGRESSED")):
            return 1.0
        if any(k in su for k in ("LIVING", "ALIVE", "DISEASEFREE", "NOT RECURRED")):
            return 0.0
        return np.nan
    return series.map(_parse)


def fetch_cbioportal_study(
    session: requests.Session,
    study_id: str,
    mrna_profile_candidates: List[str],
    cohort_label: str,
) -> Tuple[pd.DataFrame, Dict]:
    """
    Fetch mRNA expression (41 genes), TP53 mutation status (with sequenced denominator),
    and clinical data (patient + sample) from cBioPortal REST API for a given study.
    """
    print(f"\n[Fetching cBioPortal] {cohort_label} ({study_id})...")
    study_raw_dir = RAW_DIR / study_id
    study_raw_dir.mkdir(parents=True, exist_ok=True)

    # 1. Discover molecular profiles
    profiles = http_request_with_retry(
        session, "GET", f"{CBIO_API}/studies/{study_id}/molecular-profiles"
    ).json()
    (study_raw_dir / "molecular_profiles.json").write_text(
        json.dumps(profiles, indent=2), encoding="utf-8"
    )
    prof_by_id = {p["molecularProfileId"]: p for p in profiles}

    mrna_profile_id = None
    for cand in mrna_profile_candidates:
        if cand in prof_by_id:
            mrna_profile_id = cand
            break
    if mrna_profile_id is None:
        # Fallback: pick non-zscore MRNA_EXPRESSION profile
        mrna_profs = [
            p["molecularProfileId"]
            for p in profiles
            if p.get("molecularAlterationType") == "MRNA_EXPRESSION"
            and "zscore" not in p["molecularProfileId"].lower()
            and "median" not in p["molecularProfileId"].lower()
        ]
        if not mrna_profs:
            raise RuntimeError(f"No MRNA_EXPRESSION profile found in {study_id}: {list(prof_by_id)}")
        mrna_profile_id = mrna_profs[0]

    mut_profs = [
        p["molecularProfileId"]
        for p in profiles
        if p.get("molecularAlterationType") == "MUTATION_EXTENDED"
    ]
    if not mut_profs:
        raise RuntimeError(f"No MUTATION_EXTENDED profile found in {study_id}")
    mut_profile_id = mut_profs[0]
    print(f"  Using mRNA profile: {mrna_profile_id}")
    print(f"  Using mutation profile: {mut_profile_id}")

    # 2. Discover sample lists
    sample_lists = http_request_with_retry(
        session, "GET", f"{CBIO_API}/studies/{study_id}/sample-lists"
    ).json()
    (study_raw_dir / "sample_lists.json").write_text(
        json.dumps(sample_lists, indent=2), encoding="utf-8"
    )
    sl_by_id = {s["sampleListId"]: s for s in sample_lists}

    # Find mRNA sample list
    mrna_sl_id = None
    for cand in [mrna_profile_id, f"{study_id}_mrna", f"{study_id}_rna_seq_v2_mrna", f"{study_id}_all"]:
        if cand in sl_by_id:
            mrna_sl_id = cand
            break
    if mrna_sl_id is None:
        for s in sample_lists:
            if s.get("category") in ("all_cases_with_mrna_rnaseq_data", "all_cases_with_mrna_array_data"):
                mrna_sl_id = s["sampleListId"]
                break
    assert mrna_sl_id is not None, f"Could not find mRNA sample list for {study_id}"

    # Find sequenced sample list (for TP53-WT denominator)
    seq_sl_id = None
    for cand in [f"{study_id}_sequenced", f"{study_id}_mutations"]:
        if cand in sl_by_id:
            seq_sl_id = cand
            break
    if seq_sl_id is None:
        for s in sample_lists:
            if s.get("category") == "all_cases_with_mutation_data":
                seq_sl_id = s["sampleListId"]
                break
    assert seq_sl_id is not None, f"Could not find sequenced sample list for {study_id}"

    mrna_sample_ids = http_request_with_retry(
        session, "GET", f"{CBIO_API}/sample-lists/{mrna_sl_id}/sample-ids"
    ).json()
    seq_sample_ids = set(
        http_request_with_retry(
            session, "GET", f"{CBIO_API}/sample-lists/{seq_sl_id}/sample-ids"
        ).json()
    )
    print(f"  mRNA sample list ({mrna_sl_id}): n={len(mrna_sample_ids)}")
    print(f"  Sequenced sample list ({seq_sl_id}): n={len(seq_sample_ids)}")

    # 3. Fetch mRNA expression for all 41 genes in batches of 15 Entrez IDs
    all_entrez = [eid for _, _, eid in GENE_SPEC]
    mol_records = []
    batch_size = 15
    for i in range(0, len(all_entrez), batch_size):
        batch = all_entrez[i : i + batch_size]
        resp = http_request_with_retry(
            session,
            "POST",
            f"{CBIO_API}/molecular-profiles/{mrna_profile_id}/molecular-data/fetch",
            params={"projection": "SUMMARY"},
            json={"sampleListId": mrna_sl_id, "entrezGeneIds": batch},
        )
        mol_records.extend(resp.json())

    mol_df = pd.DataFrame(mol_records)
    assert not mol_df.empty, f"Empty molecular data returned for {mrna_profile_id}"
    mol_df["gene_symbol"] = mol_df["entrezGeneId"].map(ENTREZ_TO_CANONICAL)
    mol_df["value"] = pd.to_numeric(mol_df["value"], errors="coerce")

    # Map sampleId -> patientId
    sample_patient_map = (
        mol_df[["sampleId", "patientId"]].drop_duplicates().set_index("sampleId")["patientId"].to_dict()
    )

    expr_wide = mol_df.pivot_table(
        index="sampleId", columns="gene_symbol", values="value", aggfunc="mean"
    )

    # Check if raw linear RSEM (e.g., TCGA RSEM has max >> 100 and min >= 0) -> log2(x + 1)
    vals_numeric = expr_wide.to_numpy(dtype=float)
    finite_vals = vals_numeric[np.isfinite(vals_numeric)]
    max_val = float(np.max(finite_vals))
    min_val = float(np.min(finite_vals))
    p99_val = float(np.percentile(finite_vals, 99))
    transform_applied = "none (already log-scale)"
    if max_val > 100.0 and min_val >= -1e-6:
        expr_wide = np.log2(np.clip(expr_wide, 0.0, None) + 1.0)
        transform_applied = f"log2(x+1) [raw min={min_val:.2f}, p99={p99_val:.1f}, max={max_val:.1f}]"
    print(f"  Expression scale check: {transform_applied}")

    # Check missing genes
    present_genes = [g for g in CANONICAL_GENES if g in expr_wide.columns and expr_wide[g].notna().sum() > 0]
    missing_genes = [g for g in CANONICAL_GENES if g not in present_genes]
    if missing_genes:
        print(f"  [WARNING] Missing genes in {mrna_profile_id} ({len(missing_genes)}): {missing_genes}")
    else:
        print(f"  All {len(CANONICAL_GENES)}/41 core genes present in {mrna_profile_id}!")

    # RED LINE 1 CHECK: TCF4 vs TCF7L2 must both exist and be distinct
    assert "TCF4" in present_genes and "TCF7L2" in present_genes, (
        f"TCF4 or TCF7L2 missing from {study_id}!"
    )
    both = expr_wide[["TCF4", "TCF7L2"]].dropna()
    tcf_diff = float(np.max(np.abs(both["TCF4"] - both["TCF7L2"])))
    tcf_corr = float(both["TCF4"].corr(both["TCF7L2"], method="spearman"))
    assert tcf_diff > 1e-4, f"RED LINE 1 VIOLATION: TCF4 and TCF7L2 identical in {study_id}!"
    print(f"  [RED LINE 1 PASS] TCF4(6925) vs TCF7L2(6934) distinct: max|diff|={tcf_diff:.3f}, Spearman r={tcf_corr:.3f}")

    # 4. Fetch TP53 somatic mutations (Entrez 7157)
    tp53_muts = http_request_with_retry(
        session,
        "POST",
        f"{CBIO_API}/molecular-profiles/{mut_profile_id}/mutations/fetch",
        params={"projection": "DETAILED"},
        json={"sampleListId": seq_sl_id, "entrezGeneIds": [7157]},
    ).json()
    (study_raw_dir / "tp53_mutations.json").write_text(
        json.dumps(tp53_muts, indent=2), encoding="utf-8"
    )
    # Exclude Silent mutations if any
    tp53_mut_samples = {
        m["sampleId"]
        for m in tp53_muts
        if str(m.get("mutationType", "")).strip().lower() != "silent"
    }
    print(f"  TP53 non-silent mutated samples: {len(tp53_mut_samples)} / {len(seq_sample_ids)} sequenced")

    # 5. Fetch Patient & Sample Clinical Data
    clin_pat_raw = http_request_with_retry(
        session,
        "GET",
        f"{CBIO_API}/studies/{study_id}/clinical-data",
        params={"clinicalDataType": "PATIENT", "projection": "SUMMARY"},
    ).json()
    clin_smp_raw = http_request_with_retry(
        session,
        "GET",
        f"{CBIO_API}/studies/{study_id}/clinical-data",
        params={"clinicalDataType": "SAMPLE", "projection": "SUMMARY"},
    ).json()

    clin_pat = (
        pd.DataFrame(clin_pat_raw)
        .pivot_table(index="patientId", columns="clinicalAttributeId", values="value", aggfunc="first")
        .reset_index()
    )
    clin_smp = (
        pd.DataFrame(clin_smp_raw)
        .pivot_table(index="sampleId", columns="clinicalAttributeId", values="value", aggfunc="first")
        .reset_index()
    )

    # Save raw clinical tables for audit/reproducibility
    clin_pat.to_csv(study_raw_dir / "clinical_patient.csv", index=False)
    clin_smp.to_csv(study_raw_dir / "clinical_sample.csv", index=False)

    # Assemble unified sample table
    df = expr_wide.reset_index()
    df["patientId"] = df["sampleId"].map(sample_patient_map)
    df = df.merge(clin_smp, on="sampleId", how="left", suffixes=("", "_smp"))
    df = df.merge(clin_pat, on="patientId", how="left", suffixes=("", "_pat"))

    # Deduplicate to 1 primary tumor sample per patient (prefer -01 / Primary)
    if df["patientId"].duplicated().any():
        df["_prio"] = df["sampleId"].astype(str).map(lambda s: 0 if s.endswith("-01") else 1)
        df = df.sort_values(["patientId", "_prio", "sampleId"]).drop_duplicates("patientId", keep="first")
        df = df.drop(columns=["_prio"])

    # Assign TP53 status using sequenced denominator (NaN if not sequenced)
    def _tp53_status(sid: str):
        if sid not in seq_sample_ids:
            return np.nan
        return 1.0 if sid in tp53_mut_samples else 0.0

    df["TP53_mut"] = df["sampleId"].map(_tp53_status)

    # Standardize survival columns
    if "OS_MONTHS" in df.columns:
        df["OS_MONTHS"] = pd.to_numeric(df["OS_MONTHS"], errors="coerce")
    if "OS_STATUS" in df.columns:
        df["OS_EVENT"] = parse_status_binary(df["OS_STATUS"])
    if "RFS_MONTHS" in df.columns:
        df["RFS_MONTHS"] = pd.to_numeric(df["RFS_MONTHS"], errors="coerce")
    if "RFS_STATUS" in df.columns:
        df["RFS_EVENT"] = parse_status_binary(df["RFS_STATUS"])
    if "PFS_MONTHS" in df.columns:
        df["PFS_MONTHS"] = pd.to_numeric(df["PFS_MONTHS"], errors="coerce")
    if "PFS_STATUS" in df.columns:
        df["PFS_EVENT"] = parse_status_binary(df["PFS_STATUS"])
    if "DFS_MONTHS" in df.columns:
        df["DFS_MONTHS"] = pd.to_numeric(df["DFS_MONTHS"], errors="coerce")
    if "DFS_STATUS" in df.columns:
        df["DFS_EVENT"] = parse_status_binary(df["DFS_STATUS"])

    # Define TNBC / Basal flags cleanly per study
    if study_id == "brca_metabric":
        er_neg = df.get("ER_STATUS", pd.Series(index=df.index, dtype=object)).astype(str).str.strip().str.lower() == "negative"
        pr_neg = df.get("PR_STATUS", pd.Series(index=df.index, dtype=object)).astype(str).str.strip().str.lower() == "negative"
        her2_neg = df.get("HER2_STATUS", pd.Series(index=df.index, dtype=object)).astype(str).str.strip().str.lower() == "negative"
        df["is_TNBC_IHC"] = er_neg & pr_neg & her2_neg
        df["is_Basal"] = (
            df.get("CLAUDIN_SUBTYPE", pd.Series(index=df.index, dtype=object))
            .astype(str)
            .str.strip()
            .str.lower()
            == "basal"
        )
        # Primary METABRIC TNBC definition: triple-negative by ER-/PR-/HER2-
        df["is_TNBC"] = df["is_TNBC_IHC"]
        tnbc_def = "ER_STATUS=='Negative' & PR_STATUS=='Negative' & HER2_STATUS=='Negative'"
    elif study_id == "brca_tcga_pan_can_atlas_2018":
        df["is_Basal"] = (
            df.get("SUBTYPE", pd.Series(index=df.index, dtype=object))
            .astype(str)
            .str.strip()
            == "BRCA_Basal"
        )
        # Check if IHC columns exist in PanCanAtlas
        has_ihc = all(c in df.columns for c in ("ER_STATUS_BY_IHC", "PR_STATUS_BY_IHC", "IHC_HER2"))
        if has_ihc:
            df["is_TNBC_IHC"] = (
                (df["ER_STATUS_BY_IHC"].astype(str).str.lower() == "negative")
                & (df["PR_STATUS_BY_IHC"].astype(str).str.lower() == "negative")
                & (df["IHC_HER2"].astype(str).str.lower() == "negative")
            )
            df["is_TNBC"] = df["is_TNBC_IHC"]
            tnbc_def = "IHC ER-/PR-/HER2-"
        else:
            df["is_TNBC_IHC"] = np.nan
            df["is_TNBC"] = df["is_Basal"]
            tnbc_def = "PAM50 SUBTYPE == 'BRCA_Basal' (PanCanAtlas has PAM50 subtype, no IHC columns)"
    else:
        df["is_TNBC"] = False
        df["is_Basal"] = False
        tnbc_def = "unknown"

    tnbc_sub = df[df["is_TNBC"] == True]
    basal_sub = df[df["is_Basal"] == True]
    audit = {
        "study_id": study_id,
        "cohort_label": cohort_label,
        "mrna_profile_id": mrna_profile_id,
        "mut_profile_id": mut_profile_id,
        "transform_applied": transform_applied,
        "n_total_patients": int(len(df)),
        "n_tp53_known_all": int(df["TP53_mut"].notna().sum()),
        "n_tp53_mut_all": int((df["TP53_mut"] == 1).sum()),
        "n_tp53_wt_all": int((df["TP53_mut"] == 0).sum()),
        "tnbc_definition": tnbc_def,
        "n_tnbc": int(len(tnbc_sub)),
        "n_basal": int(len(basal_sub)),
        "n_tnbc_tp53_mut": int((tnbc_sub["TP53_mut"] == 1).sum()),
        "n_tnbc_tp53_wt": int((tnbc_sub["TP53_mut"] == 0).sum()),
        "n_tnbc_tp53_na": int(tnbc_sub["TP53_mut"].isna().sum()),
        "n_os_valid_all": int(df[["OS_MONTHS", "OS_EVENT"]].dropna().shape[0]) if "OS_EVENT" in df.columns else 0,
        "n_os_valid_tnbc": int(tnbc_sub[["OS_MONTHS", "OS_EVENT"]].dropna().shape[0]) if "OS_EVENT" in tnbc_sub.columns else 0,
        "present_genes_count": len(present_genes),
        "missing_genes": missing_genes,
        "tcf4_vs_tcf7l2_max_abs_diff": round(tcf_diff, 4),
        "tcf4_vs_tcf7l2_spearman_r": round(tcf_corr, 4),
    }

    # Save processed datasets (Parquet + CSV)
    df.to_parquet(PROC_DIR / f"{study_id}.parquet", index=False)
    df.to_csv(PROC_DIR / f"{study_id}.csv", index=False)
    return df, audit


def download_file(session: requests.Session, url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 1024:
        print(f"  Using cached file: {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
        return dest
    print(f"  Downloading {url} -> {dest.name} ...")
    with http_request_with_retry(session, "GET", url, stream=True, timeout=180) as r:
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
    print(f"  Downloaded {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
    return dest


def parse_geo_series_matrix_metadata(matrix_gz: Path) -> pd.DataFrame:
    """
    Parse sample-level clinical annotations from a GEO series_matrix.txt.gz header
    (handles repeated !Sample_characteristics_ch1 lines with 'key: value' pairs).
    """
    sample_acc: List[str] = []
    sample_titles: List[str] = []
    char_rows: List[List[str]] = []

    with gzip.open(matrix_gz, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Sample_geo_accession"):
                sample_acc = [x.strip('"') for x in line.split("\t")[1:]]
            elif line.startswith("!Sample_title"):
                sample_titles = [x.strip('"') for x in line.split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                char_rows.append([x.strip('"') for x in line.split("\t")[1:]])

    n_samples = len(sample_acc)
    assert n_samples > 0, f"No samples parsed from {matrix_gz}"
    records: List[Dict[str, str]] = [
        {"geo_accession": sample_acc[i], "sample_title": sample_titles[i] if i < len(sample_titles) else ""}
        for i in range(n_samples)
    ]

    for row_vals in char_rows:
        for i in range(min(n_samples, len(row_vals))):
            cell = row_vals[i].strip()
            if ":" in cell:
                k, v = cell.split(":", 1)
                k_clean = k.strip()
                v_clean = v.strip()
                if k_clean in records[i] and records[i][k_clean] != v_clean:
                    records[i][f"{k_clean}_2"] = v_clean
                else:
                    records[i][k_clean] = v_clean

    return pd.DataFrame(records)


def fetch_ispy2_gse194040(session: requests.Session) -> Tuple[pd.DataFrame, Dict]:
    """
    Fetch I-SPY2 (GSE194040) expression matrix & clinical metadata from NCBI GEO FTP.
    RED LINE 3: Neoadjuvant chemotherapy +/- targeted/immunotherapy (NO radiotherapy arm!).
    RED LINE 1 & 2: Verify TCF4 != TCF7L2 and never touch Affymetrix probe 211702_s_at.
    """
    print("\n[Fetching NCBI GEO] I-SPY2 (GSE194040 — Neoadjuvant chemo +/- immuno, NO RT arm)...")
    geo_dir = RAW_DIR / "gse194040"
    geo_dir.mkdir(parents=True, exist_ok=True)

    # 1. Discover files in /suppl/ and /matrix/
    suppl_html = http_request_with_retry(
        session, "GET", f"{GEO_BASE}/suppl/", headers={"Accept": "text/html"}
    ).text
    suppl_files = sorted(set(re.findall(r'href="(GSE194040[^"]+)"', suppl_html)))
    print(f"  Discovered GEO suppl files: {suppl_files}")

    matrix_html = http_request_with_retry(
        session, "GET", f"{GEO_BASE}/matrix/", headers={"Accept": "text/html"}
    ).text
    matrix_files = sorted(set(re.findall(r'href="(GSE194040[^"]+series_matrix\.txt\.gz)"', matrix_html)))
    print(f"  Discovered GEO matrix files: {matrix_files}")

    # Download and combine ALL series matrix files (GSE194040 spans GPL20078 [n=654] + GPL30493 [n=334] = 988)
    assert matrix_files, "No series_matrix.txt.gz found for GSE194040"
    clin_parts = []
    for mf in matrix_files:
        mpath = download_file(session, f"{GEO_BASE}/matrix/{mf}", geo_dir / mf)
        part_df = parse_geo_series_matrix_metadata(mpath)
        part_df["series_matrix_file"] = mf
        clin_parts.append(part_df)
    clin_df = pd.concat(clin_parts, ignore_index=True)
    # Deduplicate by geo_accession if any overlap
    clin_df = clin_df.drop_duplicates(subset=["geo_accession"], keep="first").reset_index(drop=True)
    matrix_path = geo_dir / matrix_files[0]
    print(
        f"  Parsed combined series matrix clinical metadata across {len(matrix_files)} platforms: "
        f"{clin_df.shape}, cols={list(clin_df.columns)}"
    )

    # Find gene-level expression supplementary file (preferred) or clinical supplementary file
    expr_suppl = [
        f for f in suppl_files
        if any(k in f.lower() for k in ("geneexp", "exp", "mrna", "agilent", "matrix"))
        and f.lower().endswith((".txt.gz", ".tsv.gz", ".csv.gz", ".txt", ".tsv"))
    ]
    clin_suppl = [
        f for f in suppl_files
        if any(k in f.lower() for k in ("clin", "meta", "patient", "annot"))
        and f.lower().endswith((".txt.gz", ".tsv.gz", ".csv.gz", ".txt", ".tsv", ".xlsx"))
    ]

    expr_df_raw = None
    expr_source_name = ""
    if expr_suppl:
        # Prefer geneLevel file if multiple exist
        expr_suppl.sort(key=lambda x: (0 if "genelevel" in x.lower() else 1, len(x)))
        chosen_expr = expr_suppl[0]
        expr_source_name = chosen_expr
        expr_path = download_file(session, f"{GEO_BASE}/suppl/{chosen_expr}", geo_dir / chosen_expr)
        sep = "," if chosen_expr.lower().endswith((".csv", ".csv.gz")) else "\t"
        expr_df_raw = pd.read_csv(expr_path, sep=sep, index_col=0, low_memory=False)
        print(f"  Loaded supplementary expression matrix '{chosen_expr}': shape={expr_df_raw.shape}")
    else:
        # Fallback: parse expression table directly from series matrix
        expr_source_name = matrix_files[0]
        expr_df_raw = pd.read_csv(
            matrix_path, sep="\t", comment="!", index_col=0, low_memory=False
        )
        print(f"  Loaded series matrix expression table: shape={expr_df_raw.shape}")

    # RED LINE 2 assertion: verify no forbidden probe 211702_s_at is used
    idx_str = expr_df_raw.index.astype(str).str.strip()
    assert not any(p in FORBIDDEN_PROBES for p in idx_str), (
        "RED LINE 2 VIOLATION: Forbidden probe 211702_s_at detected in expression index!"
    )

    # Check if supplementary clinical file exists and inspect
    if clin_suppl:
        print(f"  Note: supplementary clinical file(s) also present: {clin_suppl}")

    # Build lookup from uppercase gene symbol / alias -> canonical gene
    row_lookup = {str(g).strip().upper(): g for g in expr_df_raw.index}
    extracted: Dict[str, pd.Series] = {}
    matched_source_names: Dict[str, str] = {}
    missing_genes: List[str] = []

    for canon, aliases, _ in GENE_SPEC:
        found_row = None
        for cand in [canon] + aliases:
            cu = cand.upper()
            if cu in row_lookup:
                found_row = row_lookup[cu]
                break
        if found_row is not None:
            row_data = expr_df_raw.loc[found_row]
            if isinstance(row_data, pd.DataFrame):
                row_data = row_data.mean(axis=0)
            extracted[canon] = pd.to_numeric(row_data, errors="coerce")
            matched_source_names[canon] = str(found_row)
        else:
            missing_genes.append(canon)

    if missing_genes:
        print(f"  [WARNING] Missing genes in GSE194040 ({len(missing_genes)}): {missing_genes}")
    else:
        print(f"  All {len(CANONICAL_GENES)}/41 core genes matched in GSE194040!")

    expr_sub = pd.DataFrame(extracted)
    expr_sub.index = expr_sub.index.astype(str).str.strip()
    expr_sub.index.name = "expr_sample_id"

    # RED LINE 1 CHECK in GSE194040
    assert "TCF4" in expr_sub.columns and "TCF7L2" in expr_sub.columns, (
        "TCF4 or TCF7L2 missing from GSE194040!"
    )
    both = expr_sub[["TCF4", "TCF7L2"]].dropna()
    tcf_diff = float(np.max(np.abs(both["TCF4"] - both["TCF7L2"])))
    tcf_corr = float(both["TCF4"].corr(both["TCF7L2"], method="spearman"))
    assert tcf_diff > 1e-4, "RED LINE 1 VIOLATION: TCF4 and TCF7L2 identical in GSE194040!"
    # Cross-check biological identity: bHLH TCF4 correlates positively with EMT (ZEB1/VIM),
    # while Wnt TCF7L2 behaves differently
    tcf4_zeb1 = float(expr_sub["TCF4"].corr(expr_sub["ZEB1"], method="spearman")) if "ZEB1" in expr_sub.columns else np.nan
    tcf7l2_zeb1 = float(expr_sub["TCF7L2"].corr(expr_sub["ZEB1"], method="spearman")) if "ZEB1" in expr_sub.columns else np.nan
    print(
        f"  [RED LINE 1 PASS] GSE194040 TCF4({matched_source_names['TCF4']}) vs "
        f"TCF7L2({matched_source_names['TCF7L2']}) distinct: max|diff|={tcf_diff:.3f}, "
        f"r={tcf_corr:.3f} (TCF4-ZEB1 r={tcf4_zeb1:.3f}, TCF7L2-ZEB1 r={tcf7l2_zeb1:.3f})"
    )

    # Match expression column IDs to series matrix clinical metadata
    # Typical GSE194040 sample IDs in Agilent matrix are patient/ResID like "X100108" or "100108"
    # while sample_title in series matrix is "100108" or "ISPY2_100108" or "Patient_100108"
    expr_ids_set = set(expr_sub.index)
    expr_ids_nox = {re.sub(r"^X", "", s): s for s in expr_sub.index}

    def _match_expr_id(row) -> Optional[str]:
        candidates = [
            str(row.get("geo_accession", "")).strip(),
            str(row.get("sample_title", "")).strip(),
        ]
        # Also inspect any patient/id-like characteristic column
        for c in clin_df.columns:
            if any(k in c.lower() for k in ("patient", "id", "ispy")):
                candidates.append(str(row.get(c, "")).strip())
        for cand in candidates:
            if not cand or cand.lower() == "nan":
                continue
            if cand in expr_ids_set:
                return cand
            if f"X{cand}" in expr_ids_set:
                return f"X{cand}"
            cand_nox = re.sub(r"^X", "", cand)
            if cand_nox in expr_ids_nox:
                return expr_ids_nox[cand_nox]
            # Extract trailing/embedded digits (e.g., "Patient 100108" or "ISPY2_100108")
            m = re.search(r"(\d{4,})", cand)
            if m:
                num = m.group(1)
                if num in expr_ids_set:
                    return num
                if f"X{num}" in expr_ids_set:
                    return f"X{num}"
                if num in expr_ids_nox:
                    return expr_ids_nox[num]
        return None

    clin_df["expr_sample_id"] = clin_df.apply(_match_expr_id, axis=1)
    matched_n = int(clin_df["expr_sample_id"].notna().sum())
    print(f"  Matched clinical metadata to expression columns: {matched_n} / {len(clin_df)}")
    if matched_n == 0:
        print("  DEBUG expr sample IDs[:5]:", list(expr_sub.index[:5]))
        print("  DEBUG clin sample_title[:5]:", clin_df["sample_title"].head().tolist())
        print("  DEBUG clin columns:", list(clin_df.columns))
        raise RuntimeError("Failed to match GSE194040 clinical rows to expression columns!")

    df = clin_df.merge(expr_sub.reset_index(), on="expr_sample_id", how="inner")

    # Standardize key clinical columns: pCR, Arm, HR, HER2, is_TNBC, is_Pembro
    col_lower = {c.lower(): c for c in df.columns}

    def _find_col(patterns: List[str]) -> Optional[str]:
        for pat in patterns:
            for cl, orig in col_lower.items():
                if pat == cl:
                    return orig
        for pat in patterns:
            for cl, orig in col_lower.items():
                if pat in cl:
                    return orig
        return None

    col_pcr = _find_col(["pcr", "pathologic complete response", "pcr status"])
    col_arm = _find_col(["arm", "treatment arm", "regimen"])
    col_hr = _find_col(["hr", "hr status", "hormone receptor"])
    col_her2 = _find_col(["her2", "her2 status"])
    col_sub = _find_col(["receptor subtype", "subtype"])

    print(
        f"  Detected GSE194040 clinical columns: pCR={col_pcr}, Arm={col_arm}, "
        f"HR={col_hr}, HER2={col_her2}, Subtype={col_sub}"
    )

    if col_pcr:
        def _parse_pcr(v):
            if pd.isna(v):
                return np.nan
            s = str(v).strip().lower()
            if s in ("1", "1.0", "pcr", "yes", "true", "complete response"):
                return 1.0
            if s in ("0", "0.0", "no", "non-pcr", "rd", "false", "nonpcr"):
                return 0.0
            return np.nan
        df["pCR_bin"] = df[col_pcr].map(_parse_pcr)
    else:
        df["pCR_bin"] = np.nan

    if col_arm:
        df["Arm_std"] = df[col_arm].astype(str).str.strip()
        df["is_Pembro"] = df["Arm_std"].str.lower().str.contains("pembro")
    else:
        df["Arm_std"] = ""
        df["is_Pembro"] = False

    def _is_neg(series: pd.Series) -> pd.Series:
        s = series.astype(str).str.strip().str.lower()
        return s.isin(["0", "0.0", "neg", "negative", "-", "hr-", "her2-"])

    if col_hr and col_her2:
        df["is_TNBC"] = _is_neg(df[col_hr]) & _is_neg(df[col_her2])
        tnbc_def = f"{col_hr} negative & {col_her2} negative"
    elif col_sub:
        df["is_TNBC"] = df[col_sub].astype(str).str.lower().str.contains("tnbc|hr-her2-|triple")
        tnbc_def = f"{col_sub} contains TNBC/HR-HER2-"
    else:
        raise RuntimeError(f"Could not determine TNBC status in GSE194040. Columns: {list(df.columns)}")

    df["cohort_type_note"] = "Neoadjuvant_Chemo_Targeted_Immuno_NO_RT"

    tnbc_sub = df[df["is_TNBC"] == True]
    pembro_all = df[df["is_Pembro"] == True]
    pembro_tnbc = df[(df["is_TNBC"] == True) & (df["is_Pembro"] == True)]

    audit = {
        "study_id": "GSE194040",
        "cohort_label": "I-SPY2 (Neoadjuvant Chemo +/- Targeted/Immuno, NO RT)",
        "expr_source": expr_source_name,
        "n_total_patients": int(len(df)),
        "tnbc_definition": tnbc_def,
        "n_tnbc": int(len(tnbc_sub)),
        "n_tnbc_pcr1": int((tnbc_sub["pCR_bin"] == 1).sum()),
        "n_tnbc_pcr0": int((tnbc_sub["pCR_bin"] == 0).sum()),
        "n_pembro_all": int(len(pembro_all)),
        "n_pembro_tnbc": int(len(pembro_tnbc)),
        "n_pembro_tnbc_pcr1": int((pembro_tnbc["pCR_bin"] == 1).sum()),
        "n_pembro_tnbc_pcr0": int((pembro_tnbc["pCR_bin"] == 0).sum()),
        "present_genes_count": len(extracted),
        "missing_genes": missing_genes,
        "matched_aliases": {k: v for k, v in matched_source_names.items() if k != v},
        "tcf4_vs_tcf7l2_max_abs_diff": round(tcf_diff, 4),
        "tcf4_vs_tcf7l2_spearman_r": round(tcf_corr, 4),
        "tcf4_vs_zeb1_spearman_r": round(tcf4_zeb1, 4) if np.isfinite(tcf4_zeb1) else None,
        "tcf7l2_vs_zeb1_spearman_r": round(tcf7l2_zeb1, 4) if np.isfinite(tcf7l2_zeb1) else None,
    }

    df.to_parquet(PROC_DIR / "ispy2_gse194040.parquet", index=False)
    df.to_csv(PROC_DIR / "ispy2_gse194040.csv", index=False)
    return df, audit


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    session = make_session()

    verify_cbioportal_gene_ids(session)

    _, audit_metabric = fetch_cbioportal_study(
        session=session,
        study_id="brca_metabric",
        mrna_profile_candidates=["brca_metabric_mrna"],
        cohort_label="METABRIC (Microarray)",
    )
    _, audit_tcga = fetch_cbioportal_study(
        session=session,
        study_id="brca_tcga_pan_can_atlas_2018",
        mrna_profile_candidates=["brca_tcga_pan_can_atlas_2018_rna_seq_v2_mrna"],
        cohort_label="TCGA-BRCA PanCanAtlas 2018 (RNA-seq RSEM)",
    )
    _, audit_ispy2 = fetch_ispy2_gse194040(session=session)

    full_audit = {
        "brca_metabric": audit_metabric,
        "brca_tcga_pan_can_atlas_2018": audit_tcga,
        "GSE194040": audit_ispy2,
    }
    (PROC_DIR / "cohort_audit.json").write_text(
        json.dumps(full_audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n" + "=" * 78)
    print("COHORT SAMPLE SIZE & GENE IDENTITY AUDIT SUMMARY")
    print("=" * 78)
    summary_rows = [
        {
            "Cohort": "METABRIC (brca_metabric)",
            "Total_N": audit_metabric["n_total_patients"],
            "TNBC_or_Basal_N": audit_metabric["n_tnbc"],
            "Basal_N": audit_metabric["n_basal"],
            "TNBC_TP53_Mut": audit_metabric["n_tnbc_tp53_mut"],
            "TNBC_TP53_WT": audit_metabric["n_tnbc_tp53_wt"],
            "Genes_Found": f"{audit_metabric['present_genes_count']}/41",
            "TCF4_vs_TCF7L2_r": audit_metabric["tcf4_vs_tcf7l2_spearman_r"],
        },
        {
            "Cohort": "TCGA-BRCA (PanCanAtlas 2018)",
            "Total_N": audit_tcga["n_total_patients"],
            "TNBC_or_Basal_N": audit_tcga["n_tnbc"],
            "Basal_N": audit_tcga["n_basal"],
            "TNBC_TP53_Mut": audit_tcga["n_tnbc_tp53_mut"],
            "TNBC_TP53_WT": audit_tcga["n_tnbc_tp53_wt"],
            "Genes_Found": f"{audit_tcga['present_genes_count']}/41",
            "TCF4_vs_TCF7L2_r": audit_tcga["tcf4_vs_tcf7l2_spearman_r"],
        },
        {
            "Cohort": "I-SPY2 (GSE194040, NO RT)",
            "Total_N": audit_ispy2["n_total_patients"],
            "TNBC_or_Basal_N": audit_ispy2["n_tnbc"],
            "Basal_N": f"Pembro={audit_ispy2['n_pembro_all']} (TNBC={audit_ispy2['n_pembro_tnbc']})",
            "TNBC_TP53_Mut": "N/A",
            "TNBC_TP53_WT": "N/A",
            "Genes_Found": f"{audit_ispy2['present_genes_count']}/41",
            "TCF4_vs_TCF7L2_r": audit_ispy2["tcf4_vs_tcf7l2_spearman_r"],
        },
    ]
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print("=" * 78)
    print(f"Saved processed tables and cohort_audit.json to: {PROC_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
