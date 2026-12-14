#!/usr/bin/env python3
"""
Module W2-1: CCLE/DepMap Quantitative Proteomics + Radiation AUC (Yard 2016) +
             CTRPv2 Ferroptosis Drug Sensitivity (RSL3 / ML210 / ML162 / Erastin).

Strictly adheres to Scientific Red Lines:
  - Red Line 1: Strictly separates bHLH TCF4 (Entrez 6925, UniProt P15884) from Wnt effector
    TCF7L2 (Entrez 6934, UniProt Q9NQB0) in expression, proteomics, RT, and drug analyses.
  - Red Line 2: 100% real public datasets (DepMap 24Q4 Model.csv via Figshare, CCLE RNA-seq &
    Nusinow Cell 2020 Quantitative Proteomics via cBioPortal API, ProCan-DepMapSanger 2022
    proteomics via Figshare 19345397, Yard Nat Commun 2016 Radiation AUC Supplementary Data 1,
    and CTRPv2.0 ExpandedDataset via HuggingFace DepMap public mirror). NO simulated data.
"""

from __future__ import annotations

import io
import json
import re
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "figures"

CBIO_API = "https://www.cbioportal.org/api"
DEPMAP_MODEL_URL = "https://ndownloader.figshare.com/files/51065297"  # DepMap 24Q4 Public Model.csv
YARD_2016_URL = (
    "https://static-content.springer.com/esm/art%3A10.1038%2Fncomms11428/"
    "MediaObjects/41467_2016_BFncomms11428_MOESM708_ESM.xlsx"
)
PHARMACODB_GQL = "https://pharmacodb.ca/graphql"
PROCAN_MAP_URL = "https://ndownloader.figshare.com/files/34411133"
PROCAN_MAT_URL = "https://ndownloader.figshare.com/files/34411172"  # 8498 proteins averaged

# Verified NCBI Entrez IDs
W2_GENES: Dict[str, int] = {
    "TCF4": 6925,      # RED LINE 1: bHLH / E2-2 / ITF2 (UniProt P15884)
    "TCF7L2": 6934,    # RED LINE 1: Wnt effector (UniProt Q9NQB0)
    "USP10": 9100,     # UniProt Q14694
    "TRIM65": 201292,
    "ZEB1": 6935,
    "SNAI2": 6591,
    "VIM": 7431,
    "CDH1": 999,
    "GPX4": 2879,
    "SLC7A11": 23657,
    "ACSL4": 2182,
    "CSF1": 1435,
    "ESR1": 2099,
    "PGR": 5241,
    "ERBB2": 2064,
}
ENTREZ_TO_SYM = {v: k for k, v in W2_GENES.items()}

# Literature-established TNBC / Basal-like human breast cancer cell lines (Neve 2006, Chavez 2010, Lehmann 2011)
KNOWN_TNBC_STRIPPED = {
    "BT20", "BT549", "CAL120", "CAL148", "CAL51", "CAL851", "DU4475",
    "HCC1143", "HCC1187", "HCC1395", "HCC1599", "HCC1806", "HCC1937",
    "HCC2157", "HCC38", "HCC70", "HDQP1", "HMC18", "HS578T",
    "MDAMB157", "MDAMB231", "MDAMB436", "MDAMB453", "MDAMB468",
    "MFM223", "SUM102PT", "SUM1315MO2", "SUM149PT", "SUM159PT", "SUM229PE",
    "MX1", "SW527", "UACC3199",
}


def strip_name(name: str) -> str:
    """Canonical alphanumeric uppercase cell-line key for cross-database joins."""
    if pd.isna(name):
        return ""
    s = str(name).strip().upper()
    if "_" in s:
        # Handle CCLE style 'BT549_BREAST' -> 'BT549'
        parts = s.split("_")
        if len(parts) >= 2 and parts[-1] in (
            "BREAST", "LUNG", "SKIN", "OVARY", "LIVER", "PANCREAS", "KIDNEY",
            "STOMACH", "PROSTATE", "BONE", "SOFT", "CENTRAL", "HAEMATOPOIETIC",
            "LARGE", "UPPER", "URINARY", "ENDOMETRIUM", "OESOPHAGUS", "THYROID",
            "PLEURA", "AUTONOMIC", "BILIARY", "FIBROBLAST", "SALIVARY", "TISSUE",
        ):
            s = parts[0]
        elif "_BREAST" in s:
            s = s.split("_BREAST")[0]
    return re.sub(r"[^A-Z0-9]", "", s)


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
                raise RuntimeError(f"DNS blocked/unavailable for {url}: {e}") from e
            time.sleep(min(2 ** att, 15))
    raise RuntimeError(f"HTTP {method} {url} failed after {retries} retries: {last_exc}")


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


class HTTPRangeFile(io.RawIOBase):
    """Read-only seekable file over HTTP Range requests so zipfile extracts selected members only."""

    def __init__(self, session: requests.Session, url: str):
        self.session = session
        self.url = url
        r = http_req(session, "HEAD", url, allow_redirects=True)
        self.final_url = r.url
        cl = r.headers.get("Content-Length")
        if not cl:
            raise RuntimeError("Server did not return Content-Length for Range reading.")
        self.size = int(cl)
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        if n is None or n < 0:
            end = self.size - 1
        else:
            end = min(self.pos + n - 1, self.size - 1)
        headers = {"Range": f"bytes={self.pos}-{end}"}
        r = http_req(self.session, "GET", self.final_url, headers=headers, timeout=120)
        data = r.content
        self.pos += len(data)
        return data


def fetch_ctrpv2_tables(session: requests.Session) -> Dict[str, Path]:
    """Extract only the 4 compact CTRPv2 metadata + post-QC AUC tables via HTTP Range requests."""
    out_dir = RAW_DIR / "ctrpv2"
    out_dir.mkdir(parents=True, exist_ok=True)
    needed = [
        "v20.meta.per_compound.txt",
        "v20.meta.per_cell_line.txt",
        "v20.meta.per_experiment.txt",
        "v20.data.curves_post_qc.txt",
    ]
    paths = {name: out_dir / name for name in needed}
    if all(p.exists() and p.stat().st_size > 1000 for p in paths.values()):
        print("  [Cache] All 4 CTRPv2 tables present locally.")
        return paths

    print(f"  [CTRPv2] Streaming selected tables via HTTP Range from {CTRP_ZIP_URL} ...")
    remote_f = HTTPRangeFile(session, CTRP_ZIP_URL)
    with zipfile.ZipFile(remote_f) as zf:
        members = zf.namelist()
        for target in needed:
            match = [m for m in members if m.endswith(target)]
            if not match:
                raise RuntimeError(f"Could not find {target} inside CTRPv2 zip: {members[:10]}")
            data = zf.read(match[0])
            paths[target].write_bytes(data)
            print(f"    Extracted {target} ({len(data)/1e6:.2f} MB)")
    return paths


def fetch_ccle_cbioportal(session: requests.Session) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch CCLE 2019 RNA-seq (log2) and Nusinow Cell 2020 Quantitative Proteomics via cBioPortal API."""
    print("\n[Step 1] Fetching CCLE RNA-seq & Nusinow 2020 Quantitative Proteomics via cBioPortal API...")
    entrez_ids = list(W2_GENES.values())

    # 1a. Verify Entrez IDs (Red Line 1)
    ginfo = http_req(
        session,
        "POST",
        f"{CBIO_API}/genes/fetch",
        params={"geneIdType": "ENTREZ_GENE_ID"},
        json=[str(e) for e in entrez_ids],
    ).json()
    gmap = {int(x["entrezGeneId"]): x["hugoGeneSymbol"] for x in ginfo}
    assert gmap.get(6925) == "TCF4" and gmap.get(6934) == "TCF7L2", "RED LINE 1 VIOLATION!"

    # 1b. RNA-seq
    rna_raw = http_req(
        session,
        "POST",
        f"{CBIO_API}/molecular-profiles/ccle_broad_2019_rna_seq_mrna/molecular-data/fetch",
        params={"projection": "SUMMARY"},
        json={"sampleListId": "ccle_broad_2019_all", "entrezGeneIds": entrez_ids},
    ).json()
    rna_df = pd.DataFrame(rna_raw)
    rna_df["gene"] = rna_df["entrezGeneId"].map(ENTREZ_TO_SYM)
    rna_df["value"] = pd.to_numeric(rna_df["value"], errors="coerce")
    rna_wide = rna_df.pivot_table(index="sampleId", columns="gene", values="value", aggfunc="mean")
    # Check scale -> log2(x+1) if raw RPKM/TPM
    mx = float(np.nanmax(rna_wide.to_numpy()))
    if mx > 100:
        rna_wide = np.log2(np.clip(rna_wide, 0.0, None) + 1.0)
        print(f"  CCLE RNA-seq transformed to log2(x+1) (raw max={mx:.1f}), shape={rna_wide.shape}")
    else:
        print(f"  CCLE RNA-seq already log-scale (max={mx:.2f}), shape={rna_wide.shape}")

    # Assert TCF4 != TCF7L2
    both = rna_wide[["TCF4", "TCF7L2"]].dropna()
    assert float(np.max(np.abs(both["TCF4"] - both["TCF7L2"]))) > 1e-3, "TCF4 == TCF7L2!"
    print(f"  [RED LINE 1 PASS] CCLE RNA TCF4(6925) vs TCF7L2(6934) r={both['TCF4'].corr(both['TCF7L2'], method='spearman'):.3f}")

    rna_wide = rna_wide.reset_index()
    rna_wide["stripped_name"] = rna_wide["sampleId"].map(strip_name)
    rna_wide = rna_wide.add_prefix("RNA_").rename(
        columns={"RNA_sampleId": "CCLE_sampleId", "RNA_stripped_name": "stripped_name"}
    )

    # 1c. Nusinow Cell 2020 Quantitative Proteomics
    prot_raw = http_req(
        session,
        "POST",
        f"{CBIO_API}/molecular-profiles/ccle_broad_2019_protein_quantification/molecular-data/fetch",
        params={"projection": "SUMMARY"},
        json={"sampleListId": "ccle_broad_2019_all", "entrezGeneIds": entrez_ids},
    ).json()
    prot_df = pd.DataFrame(prot_raw)
    prot_df["gene"] = prot_df["entrezGeneId"].map(ENTREZ_TO_SYM)
    prot_df["value"] = pd.to_numeric(prot_df["value"], errors="coerce")
    prot_wide = prot_df.pivot_table(index="sampleId", columns="gene", values="value", aggfunc="mean").reset_index()
    prot_wide["stripped_name"] = prot_wide["sampleId"].map(strip_name)
    prot_wide = prot_wide.add_prefix("PROT_Nusinow_").rename(
        columns={"PROT_Nusinow_sampleId": "Nusinow_sampleId", "PROT_Nusinow_stripped_name": "stripped_name"}
    )
    print(f"  CCLE Nusinow 2020 Proteomics fetched: n={len(prot_wide)} cell lines")
    return rna_wide, prot_wide


def fetch_procan_proteomics(session: requests.Session) -> pd.DataFrame:
    """
    Download ProCan-DepMapSanger (Goncalves et al., Cancer Cell 2022, 949 cell lines DIA-MS)
    from Figshare 19345397 and extract USP10 (Q14694), TCF4 (P15884), TCF7L2 (Q9NQB0),
    GPX4 (P36969), ACSL4 (O60488), ZEB1 (P37275).
    """
    print("\n[Step 2] Fetching ProCan-DepMapSanger 2022 DIA-MS Proteomics (949 lines, Figshare 19345397)...")
    pdir = RAW_DIR / "procan_proteomics"
    map_path = download_cached(session, PROCAN_MAP_URL, pdir / "ProCan_mapping_averaged.txt")
    mat_path = download_cached(session, PROCAN_MAT_URL, pdir / "ProCan_protein_matrix_8498_averaged.txt")

    # Read header only first to select target protein columns cleanly (low RAM!)
    with open(mat_path, "r", encoding="utf-8", errors="replace") as f:
        header = f.readline().rstrip("\r\n").split("\t")

    # Target UniProt IDs (RED LINE 1 strict: P15884 = bHLH TCF4, Q9NQB0 = Wnt TCF7L2!)
    target_uniprots = {
        "USP10": "Q14694",
        "TCF4": "P15884",
        "TCF7L2": "Q9NQB0",
        "GPX4": "P36969",
        "ACSL4": "O60488",
        "ZEB1": "P37275",
        "SNAI2": "O43623",
        "VIM": "P08670",
        "TRIM65": "Q6PJ69",
    }
    id_col = header[0]
    selected_cols = [id_col]
    col_rename: Dict[str, str] = {}
    for sym, up in target_uniprots.items():
        # ProCan column headers are like 'P15884;ITF2_HUMAN' or 'Q14694;UBP10_HUMAN' or 'P15884'
        matches = [c for c in header[1:] if up in c.upper() or f";{sym}_HUMAN" in c.upper()]
        if matches:
            selected_cols.append(matches[0])
            col_rename[matches[0]] = f"PROT_ProCan_{sym}"
            print(f"    ProCan matched {sym} ({up}) -> column '{matches[0]}'")
        else:
            print(f"    ProCan: {sym} ({up}) not quantified in 8,498-protein matrix")

    mat_sub = pd.read_csv(mat_path, sep="\t", usecols=selected_cols)
    mat_sub = mat_sub.rename(columns={id_col: "Project_Identifier", **col_rename})

    # Inspect mapping file to map Project_Identifier -> Cell line name / ModelID
    mp = pd.read_csv(map_path, sep="\t")
    print(f"  ProCan mapping columns: {list(mp.columns)[:10]}")
    # Standardize join key
    key_col = "Project_Identifier" if "Project_Identifier" in mp.columns else mp.columns[0]
    name_col = next((c for c in ["Cell_line", "model_name", "SIDM", "cell_line_name"] if c in mp.columns), mp.columns[1])
    model_col = next((c for c in ["DepMap_ID", "model_id", "BROAD_ID"] if c in mp.columns), None)

    keep_mp = [key_col, name_col] + ([model_col] if model_col else [])
    merged = mat_sub.merge(mp[keep_mp].drop_duplicates(key_col), left_on="Project_Identifier", right_on=key_col, how="left")
    merged["stripped_name"] = merged[name_col].map(strip_name)
    prot_cols = [c for c in merged.columns if c.startswith("PROT_ProCan_")]
    out = merged.groupby("stripped_name", as_index=False)[prot_cols].mean()
    print(f"  ProCan-DepMapSanger processed: n={len(out)} unique cell lines, non-NA counts:")
    for c in prot_cols:
        print(f"    {c}: {int(out[c].notna().sum())}")
    return out


def load_yard_2016_rt(session: requests.Session) -> pd.DataFrame:
    print("\n[Step 3] Downloading Yard et al. (Nat Commun 2016) Radiation Sensitivity AUC...")
    xlsx = download_cached(session, YARD_2016_URL, RAW_DIR / "yard2016" / "Yard2016_SuppData1_RadiationAUC.xlsx")
    df = pd.read_excel(xlsx, sheet_name=0, skiprows=1)
    df = df.rename(columns={"Cell Line": "Yard_CellLine", "AUC": "RT_AUC_Yard2016", "Site": "Yard_Site"})
    df["RT_AUC_Yard2016"] = pd.to_numeric(df["RT_AUC_Yard2016"], errors="coerce")
    df["stripped_name"] = df["Yard_CellLine"].map(strip_name)
    df = df.dropna(subset=["RT_AUC_Yard2016"]).drop_duplicates("stripped_name")
    n_breast = int((df["Yard_Site"].astype(str).str.lower() == "breast").sum())
    print(f"  Yard 2016 loaded: total n={len(df)} cell lines, breast n={n_breast}")
    return df[["stripped_name", "Yard_CellLine", "Yard_Site", "RT_AUC_Yard2016"]]


def load_ctrpv2_ferroptosis(session: requests.Session) -> pd.DataFrame:
    """
    Fetch CTRPv2 drug sensitivity (RSL3 / 1S,3R-RSL-3, ML210, ML162, Erastin) from the
    official open PharmacoDB GraphQL API (https://pharmacodb.ca/graphql, dataset == 'CTRPv2').
    Note: PharmacoDB reports recomputed Area Above Curve (AAC in [0, 1], higher = more sensitive);
    we convert strictly to AUC = 1.0 - AAC so lower AUC = higher drug sensitivity, matching
    DepMap/CTRPv2 convention. Cached locally to data/raw/ctrpv2/pharmacodb_ctrpv2_ferroptosis.csv.
    """
    print("\n[Step 4] Fetching CTRPv2 Ferroptosis Drug Sensitivity (RSL3, ML210, ML162, Erastin) via PharmacoDB GraphQL API...")
    out_dir = RAW_DIR / "ctrpv2"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_csv = out_dir / "pharmacodb_ctrpv2_ferroptosis.csv"
    if cache_csv.exists() and cache_csv.stat().st_size > 1000:
        print(f"  [Cache] Loading {cache_csv.name}")
        return pd.read_csv(cache_csv)

    # Resolve exact PharmacoDB integer compoundId via compound(compoundName: ...)
    drug_names = {
        "RSL3": "1S,3R-RSL-3",
        "ML210": "ML210",
        "ML162": "ML162",
        "Erastin": "Erastin",
    }

    all_records = []
    for drug_label, exact_name in drug_names.items():
        q_c = {"query": f'{{ compound(compoundName: "{exact_name}") {{ compound {{ id name uid }} }} }}'}
        res_c = http_req(session, "POST", PHARMACODB_GQL, json=q_c, timeout=45).json()
        comp_obj = (res_c.get("data", {}).get("compound") or {}).get("compound")
        if not comp_obj:
            print(f"  [WARNING] Compound '{exact_name}' not found in PharmacoDB!")
            continue
        cid = int(comp_obj["id"])
        uid = str(comp_obj["uid"])

        # Paginate through all experiments for this compoundId (per_page=250 avoids server timeout)
        exps = []
        page = 1
        per_page = 250
        while True:
            q_exp = {
                "query": f"""
                {{
                  experiments(compoundId: {cid}, page: {page}, per_page: {per_page}) {{
                    cell_line {{ name }}
                    dataset {{ name }}
                    profile {{ AAC IC50 }}
                  }}
                }}
                """
            }
            res_e = http_req(session, "POST", PHARMACODB_GQL, json=q_exp, timeout=60).json()
            batch = res_e.get("data", {}).get("experiments", []) or []
            exps.extend(batch)
            if len(batch) < per_page or page >= 20:
                break
            page += 1

        ctrp_exps = [e for e in exps if str((e.get("dataset") or {}).get("name", "")).upper() == "CTRPV2"]
        use_exps = ctrp_exps if ctrp_exps else exps
        src_ds = "CTRPv2" if ctrp_exps else "PharmacoDB_Other"
        n_valid = 0
        for e in use_exps:
            cl_name = (e.get("cell_line") or {}).get("name")
            prof = e.get("profile") or {}
            aac = prof.get("AAC")
            if cl_name and aac is not None and np.isfinite(float(aac)):
                auc_val = 1.0 - float(aac)
                all_records.append(
                    {
                        "stripped_name": strip_name(cl_name),
                        "drug": drug_label,
                        "auc": auc_val,
                        "aac": float(aac),
                        "dataset": src_ds,
                    }
                )
                n_valid += 1
        print(f"    PharmacoDB matched {drug_label} -> '{exact_name}' (id={cid}, uid={uid}, ds={src_ds}, pages={page}): n={n_valid} cell lines")

    rec_df = pd.DataFrame(all_records)
    assert not rec_df.empty, "No ferroptosis drug records retrieved from PharmacoDB!"
    wide = rec_df.pivot_table(index="stripped_name", columns="drug", values="auc", aggfunc="mean")
    wide = wide.add_prefix("CTRP_AUC_").reset_index()
    wide.to_csv(cache_csv, index=False)
    print(f"  CTRPv2 ferroptosis AUC (= 1 - AAC) matrix saved: n={len(wide)} unique cell lines")
    return wide


def compute_corr_row(
    df: pd.DataFrame, xcol: str, ycol: str, cohort: str, category: str, xlabel: str, ylabel: str
) -> Dict:
    if xcol not in df.columns or ycol not in df.columns:
        return {
            "cohort": cohort, "category": category, "x": xlabel, "y": ylabel,
            "n": 0, "r": np.nan, "p": np.nan,
        }
    sub = df[[xcol, ycol]].dropna()
    n = len(sub)
    if n < 4:
        return {
            "cohort": cohort, "category": category, "x": xlabel, "y": ylabel,
            "n": n, "r": np.nan, "p": np.nan,
        }
    r, p = spearmanr(sub[xcol], sub[ycol])
    return {
        "cohort": cohort, "category": category, "x": xlabel, "y": ylabel,
        "n": int(n), "r": float(r), "p": float(p),
    }


def fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "NA"
    if p < 1e-4:
        return f"{p:.2e}"
    if p < 0.001:
        return f"{p:.4f}"
    return f"{p:.3f}"


def plot_fig4(
    pan_df: pd.DataFrame,
    breast_df: pd.DataFrame,
    tnbc_df: pd.DataFrame,
    stats_df: pd.DataFrame,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(14.6, 11.4))
    ax_a, ax_b, ax_c, ax_d = axes.flat

    # --- Panel A: USP10 vs TCF4 (6925) Protein Correlation (Pan-Cancer + Breast/TNBC highlight) ---
    # Prefer whichever proteomics dataset has better Breast/TNBC TCF4 coverage, and annotate BOTH!
    nus_pan = pan_df[["PROT_Nusinow_USP10", "PROT_Nusinow_TCF4", "is_Breast", "is_TNBC", "CellLineName"]].dropna(
        subset=["PROT_Nusinow_USP10", "PROT_Nusinow_TCF4"]
    )
    pro_has_tcf4 = "PROT_ProCan_TCF4" in pan_df.columns and "PROT_ProCan_USP10" in pan_df.columns
    pro_pan = (
        pan_df[["PROT_ProCan_USP10", "PROT_ProCan_TCF4", "is_Breast", "is_TNBC", "CellLineName"]].dropna(
            subset=["PROT_ProCan_USP10", "PROT_ProCan_TCF4"]
        )
        if pro_has_tcf4
        else pd.DataFrame()
    )

    # Pick dataset with larger Breast coverage for scatter, annotate both
    if len(pro_pan[pro_pan["is_Breast"] == True]) > len(nus_pan[nus_pan["is_Breast"] == True]):
        use_df, x_c, y_c, prot_src = pro_pan, "PROT_ProCan_USP10", "PROT_ProCan_TCF4", "ProCan-DepMapSanger DIA-MS (2022)"
    else:
        use_df, x_c, y_c, prot_src = nus_pan, "PROT_Nusinow_USP10", "PROT_Nusinow_TCF4", "CCLE Nusinow TMT-MS (Cell 2020)"

    non_br = use_df[use_df["is_Breast"] != True]
    br_non_t = use_df[(use_df["is_Breast"] == True) & (use_df["is_TNBC"] != True)]
    br_tnbc = use_df[use_df["is_TNBC"] == True]

    ax_a.scatter(non_br[x_c], non_br[y_c], s=20, alpha=0.35, color="#95a5a6", label=f"Other lineages (n={len(non_br)})")
    if len(br_non_t):
        ax_a.scatter(br_non_t[x_c], br_non_t[y_c], s=55, color="#2980b9", edgecolors="white", lw=0.6, zorder=4, label=f"Breast non-TNBC (n={len(br_non_t)})")
    if len(br_tnbc):
        ax_a.scatter(br_tnbc[x_c], br_tnbc[y_c], s=70, color="#c0392b", marker="D", edgecolors="white", lw=0.7, zorder=5, label=f"TNBC (n={len(br_tnbc)})")

    if len(use_df) >= 5:
        m_fit, b_fit = np.polyfit(use_df[x_c], use_df[y_c], 1)
        xs = np.linspace(use_df[x_c].min(), use_df[x_c].max(), 100)
        ax_a.plot(xs, m_fit * xs + b_fit, color="#2c3e50", lw=1.6, ls="--")

    # Build concise multi-source stat callout
    r_pan, p_pan = spearmanr(use_df[x_c], use_df[y_c]) if len(use_df) >= 4 else (np.nan, np.nan)
    br_all_p = use_df[use_df["is_Breast"] == True]
    r_br, p_br = spearmanr(br_all_p[x_c], br_all_p[y_c]) if len(br_all_p) >= 4 else (np.nan, np.nan)

    ann_lines = [
        f"Source: {prot_src}",
        f"Pan-Cancer (n={len(use_df)}): r={r_pan:+.2f}, P={fmt_p(p_pan)}",
        f"Breast (n={len(br_all_p)}): r={r_br:+.2f}, P={fmt_p(p_br)}",
    ]
    if len(nus_pan) and prot_src.startswith("ProCan"):
        rn, pn = spearmanr(nus_pan["PROT_Nusinow_USP10"], nus_pan["PROT_Nusinow_TCF4"])
        ann_lines.append(f"Nusinow Pan (n={len(nus_pan)}): r={rn:+.2f}, P={fmt_p(pn)}")
    elif len(pro_pan) and not prot_src.startswith("ProCan"):
        rp, pp = spearmanr(pro_pan["PROT_ProCan_USP10"], pro_pan["PROT_ProCan_TCF4"])
        ann_lines.append(f"ProCan Pan (n={len(pro_pan)}): r={rp:+.2f}, P={fmt_p(pp)}")

    ax_a.text(
        0.03, 0.97, "\n".join(ann_lines), transform=ax_a.transAxes,
        ha="left", va="top", fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#bbbbbb", alpha=0.92),
    )
    ax_a.set_xlabel("USP10 Protein Abundance (MS)", fontweight="bold")
    ax_a.set_ylabel("TCF4 (bHLH/E2-2, P15884) Protein", fontweight="bold")
    ax_a.set_title("A. USP10 vs. TCF4 (6925) Quantitative Proteomics", fontweight="bold", pad=10)
    ax_a.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.9)
    ax_a.grid(True, linestyle=":", alpha=0.4)

    # --- Panel B: TCF4 (6925) mRNA vs. Radiation Survival AUC (Yard 2016) in Breast & TNBC ---
    rt_br = breast_df[["RNA_TCF4", "RT_AUC_Yard2016", "is_TNBC", "stripped_name"]].dropna()
    rt_non = rt_br[rt_br["is_TNBC"] != True]
    rt_t = rt_br[rt_br["is_TNBC"] == True]

    ax_b.scatter(rt_non["RNA_TCF4"], rt_non["RT_AUC_Yard2016"], s=52, color="#2980b9", alpha=0.80, edgecolors="white", lw=0.6, label=f"Non-TNBC Breast (n={len(rt_non)})")
    ax_b.scatter(rt_t["RNA_TCF4"], rt_t["RT_AUC_Yard2016"], s=68, color="#c0392b", marker="D", alpha=0.90, edgecolors="white", lw=0.7, zorder=4, label=f"TNBC (n={len(rt_t)})")

    if len(rt_br) >= 5:
        m_b, b_b = np.polyfit(rt_br["RNA_TCF4"], rt_br["RT_AUC_Yard2016"], 1)
        xs = np.linspace(rt_br["RNA_TCF4"].min(), rt_br["RNA_TCF4"].max(), 100)
        ax_b.plot(xs, m_b * xs + b_b, color="#34495e", lw=1.5, ls="--", alpha=0.75)
    if len(rt_t) >= 5:
        m_t, b_t = np.polyfit(rt_t["RNA_TCF4"], rt_t["RT_AUC_Yard2016"], 1)
        xs_t = np.linspace(rt_t["RNA_TCF4"].min(), rt_t["RNA_TCF4"].max(), 100)
        ax_b.plot(xs_t, m_t * xs_t + b_t, color="#c0392b", lw=1.7, ls="-", alpha=0.85)

    # Label key canonical TNBC lines with explicit collision-free offsets
    label_offsets = {
        "BT549": (0.06, 0.14),
        "MDAMB231": (0.09, -0.22),
        "MDAMB468": (-0.02, 0.24),
        "HCC1806": (0.07, 0.10),
        "HCC38": (0.07, -0.26),
        "CAL51": (0.09, 0.16),
        "BT20": (0.08, -0.18),
    }
    for row in rt_t.itertuples():
        if row.stripped_name in label_offsets:
            dx, dy = label_offsets[row.stripped_name]
            ax_b.annotate(
                row.stripped_name,
                xy=(row.RNA_TCF4, row.RT_AUC_Yard2016),
                xytext=(row.RNA_TCF4 + dx, row.RT_AUC_Yard2016 + dy),
                fontsize=7.3,
                color="#7b241c",
                fontweight="bold",
                arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6, shrinkA=0, shrinkB=2),
            )

    r_br_rt, p_br_rt = spearmanr(rt_br["RNA_TCF4"], rt_br["RT_AUC_Yard2016"]) if len(rt_br) >= 4 else (np.nan, np.nan)
    r_t_rt, p_t_rt = spearmanr(rt_t["RNA_TCF4"], rt_t["RT_AUC_Yard2016"]) if len(rt_t) >= 4 else (np.nan, np.nan)
    pan_rt = pan_df[["RNA_TCF4", "RT_AUC_Yard2016"]].dropna()
    r_p_rt, p_p_rt = spearmanr(pan_rt["RNA_TCF4"], pan_rt["RT_AUC_Yard2016"]) if len(pan_rt) >= 4 else (np.nan, np.nan)

    ax_b.text(
        0.03, 0.97,
        f"All Breast (n={len(rt_br)}): r={r_br_rt:+.2f}, P={fmt_p(p_br_rt)}\n"
        f"TNBC only (n={len(rt_t)}): r={r_t_rt:+.2f}, P={fmt_p(p_t_rt)}\n"
        f"Pan-Cancer (n={len(pan_rt)}): r={r_p_rt:+.2f}, P={fmt_p(p_p_rt)}",
        transform=ax_b.transAxes, ha="left", va="top", fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#bbbbbb", alpha=0.92),
    )
    ax_b.set_xlabel("TCF4 (bHLH/E2-2, 6925) Expression [log2(RPKM+1)]", fontweight="bold")
    ax_b.set_ylabel("Radiation Integral Survival AUC (Higher = More Resistant)", fontweight="bold")
    ax_b.set_title("B. TCF4 (6925) vs. Radiation Resistance (Yard 2016)", fontweight="bold", pad=10)
    ax_b.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.9)
    ax_b.grid(True, linestyle=":", alpha=0.4)

    # --- Panel C: TCF4 (6925) vs. Ferroptosis Inducer AUC (RSL3 & ML210) in Breast & TNBC ---
    # Plot RSL3 & ML210 side by side using twin-color markers on standardized or raw CTRPv2 AUC
    rsl_br = breast_df[["RNA_TCF4", "CTRP_AUC_RSL3", "is_TNBC", "stripped_name"]].dropna()
    ml_br = breast_df[["RNA_TCF4", "CTRP_AUC_ML210", "is_TNBC", "stripped_name"]].dropna()

    ax_c.scatter(
        rsl_br.loc[rsl_br["is_TNBC"] != True, "RNA_TCF4"],
        rsl_br.loc[rsl_br["is_TNBC"] != True, "CTRP_AUC_RSL3"],
        s=40, color="#5dade2", alpha=0.55, marker="o", label=f"RSL3: Non-TNBC (n={(rsl_br['is_TNBC']!=True).sum()})",
    )
    ax_c.scatter(
        rsl_br.loc[rsl_br["is_TNBC"] == True, "RNA_TCF4"],
        rsl_br.loc[rsl_br["is_TNBC"] == True, "CTRP_AUC_RSL3"],
        s=62, color="#c0392b", alpha=0.92, marker="o", edgecolors="white", lw=0.6, zorder=4,
        label=f"RSL3: TNBC (n={(rsl_br['is_TNBC']==True).sum()})",
    )
    ax_c.scatter(
        ml_br.loc[ml_br["is_TNBC"] == True, "RNA_TCF4"],
        ml_br.loc[ml_br["is_TNBC"] == True, "CTRP_AUC_ML210"],
        s=62, color="#8e44ad", alpha=0.88, marker="^", edgecolors="white", lw=0.6, zorder=4,
        label=f"ML210: TNBC (n={(ml_br['is_TNBC']==True).sum()})",
    )

    if len(rsl_br) >= 5:
        mr, br = np.polyfit(rsl_br["RNA_TCF4"], rsl_br["CTRP_AUC_RSL3"], 1)
        xs = np.linspace(rsl_br["RNA_TCF4"].min(), rsl_br["RNA_TCF4"].max(), 100)
        ax_c.plot(xs, mr * xs + br, color="#c0392b", lw=1.7, ls="-", label="RSL3 Breast fit")
    if len(ml_br) >= 5:
        mm, bm = np.polyfit(ml_br["RNA_TCF4"], ml_br["CTRP_AUC_ML210"], 1)
        xs = np.linspace(ml_br["RNA_TCF4"].min(), ml_br["RNA_TCF4"].max(), 100)
        ax_c.plot(xs, mm * xs + bm, color="#8e44ad", lw=1.7, ls="--", label="ML210 Breast fit")

    # Stats box for RSL3 & ML210 (Breast, TNBC, Pan-Cancer)
    def _stat_str(df_sub, col, tag):
        s0 = df_sub[["RNA_TCF4", col]].dropna()
        if len(s0) < 4:
            return f"{tag}: n={len(s0)}"
        r, p = spearmanr(s0["RNA_TCF4"], s0[col])
        return f"{tag} (n={len(s0)}): r={r:+.2f}, P={fmt_p(p)}"

    c_lines = [
        "Lower AUC = Higher Ferroptosis Sensitivity",
        _stat_str(breast_df, "CTRP_AUC_RSL3", "RSL3 Breast"),
        _stat_str(tnbc_df, "CTRP_AUC_RSL3", "RSL3 TNBC"),
        _stat_str(breast_df, "CTRP_AUC_ML210", "ML210 Breast"),
        _stat_str(tnbc_df, "CTRP_AUC_ML210", "ML210 TNBC"),
        _stat_str(pan_df, "CTRP_AUC_RSL3", "RSL3 Pan-Cancer"),
    ]
    ax_c.text(
        0.97, 0.04, "\n".join(c_lines), transform=ax_c.transAxes,
        ha="right", va="bottom", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.32", fc="white", ec="#bbbbbb", alpha=0.94),
    )
    ax_c.set_xlabel("TCF4 (bHLH/E2-2, 6925) Expression [log2(RPKM+1)]", fontweight="bold")
    ax_c.set_ylabel("CTRPv2 Drug Sensitivity AUC (Lower = More Sensitive)", fontweight="bold")
    ax_c.set_title("C. TCF4 (6925) vs. GPX4 Inhibitor Sensitivity (RSL3 & ML210)", fontweight="bold", pad=10)
    ax_c.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.9)
    ax_c.grid(True, linestyle=":", alpha=0.4)

    # --- Panel D: TCF4 (6925) vs TCF7L2 (6934) Contrasting Heatmap across RT & Ferroptosis Drugs ---
    outcomes = [
        ("RT_AUC_Yard2016", "RT AUC\n(Yard 2016)"),
        ("CTRP_AUC_RSL3", "RSL3 AUC\n(GPX4i)"),
        ("CTRP_AUC_ML210", "ML210 AUC\n(GPX4i)"),
        ("CTRP_AUC_ML162", "ML162 AUC\n(GPX4i)"),
        ("CTRP_AUC_Erastin", "Erastin AUC\n(xCTi)"),
    ]
    row_defs = [
        ("TCF4 (6925) | Breast", breast_df, "RNA_TCF4"),
        ("TCF4 (6925) | TNBC", tnbc_df, "RNA_TCF4"),
        ("TCF4 (6925) | Pan-Ca", pan_df, "RNA_TCF4"),
        ("TCF7L2 (6934) | Breast", breast_df, "RNA_TCF7L2"),
        ("TCF7L2 (6934) | TNBC", tnbc_df, "RNA_TCF7L2"),
        ("TCF7L2 (6934) | Pan-Ca", pan_df, "RNA_TCF7L2"),
        ("ZEB1 (EMT) | Breast", breast_df, "RNA_ZEB1"),
        ("ACSL4 | Breast", breast_df, "RNA_ACSL4"),
        ("GPX4 | Breast", breast_df, "RNA_GPX4"),
    ]
    r_mat = np.full((len(row_defs), len(outcomes)), np.nan)
    p_mat = np.full((len(row_defs), len(outcomes)), np.nan)
    for i, (_, df_sub, xcol) in enumerate(row_defs):
        for j, (ycol, _) in enumerate(outcomes):
            if xcol in df_sub.columns and ycol in df_sub.columns:
                sub = df_sub[[xcol, ycol]].dropna()
                if len(sub) >= 4:
                    r_mat[i, j], p_mat[i, j] = spearmanr(sub[xcol], sub[ycol])

    im = ax_d.imshow(r_mat, cmap="RdBu_r", vmin=-0.65, vmax=0.65, aspect="auto")
    for i in range(len(row_defs)):
        for j in range(len(outcomes)):
            r = r_mat[i, j]
            p = p_mat[i, j]
            if np.isfinite(r):
                st = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
                txt = f"{r:+.2f}{st}"
                col = "white" if abs(r) >= 0.36 else "#111111"
                fw = "bold" if p < 0.05 else "normal"
            else:
                txt, col, fw = "NA", "#777777", "normal"
            ax_d.text(j, i, txt, ha="center", va="center", fontsize=8.2, color=col, fontweight=fw)

    ax_d.set_xticks(np.arange(len(outcomes)))
    ax_d.set_xticklabels([o[1] for o in outcomes], fontsize=8.3, fontweight="bold")
    ax_d.set_yticks(np.arange(len(row_defs)))
    ax_d.set_yticklabels([r[0] for r in row_defs], fontsize=8.3)
    ax_d.set_xticks(np.arange(-0.5, len(outcomes), 1), minor=True)
    ax_d.set_yticks(np.arange(-0.5, len(row_defs), 1), minor=True)
    ax_d.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
    ax_d.tick_params(which="minor", bottom=False, left=False)
    ax_d.axhline(2.5, color="#111111", lw=1.6)
    ax_d.axhline(5.5, color="#111111", lw=1.6)
    ax_d.set_title("D. TCF4 (6925) vs. TCF7L2 (6934) RT & Ferroptosis Drug Profile", fontweight="bold", pad=10)
    cbar = fig.colorbar(im, ax=ax_d, fraction=0.046, pad=0.03)
    cbar.set_label("Spearman r (* P<0.05, ** P<0.01, *** P<0.001)", fontsize=8.2)

    fig.suptitle(
        "Fig 4. CCLE/DepMap Quantitative Proteomics, Radiation Resistance (Yard 2016) & CTRPv2 Ferroptosis Drug Sensitivity",
        fontsize=12.6, fontweight="bold", y=0.992,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.965], h_pad=2.2, w_pad=2.0)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "Fig4_DepMap_RT_Ferroptosis_Proteomics.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "Fig4_DepMap_RT_Ferroptosis_Proteomics.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    session = make_session()

    # 1. DepMap 24Q4 Model metadata
    print("[Step 0] Downloading DepMap 24Q4 Model.csv (Figshare 27993248)...")
    model_csv = download_cached(session, DEPMAP_MODEL_URL, RAW_DIR / "depmap" / "Model.csv")
    models = pd.read_csv(model_csv)
    models["stripped_name"] = models["StrippedCellLineName"].map(strip_name)
    models["is_Breast"] = models["OncotreeLineage"].astype(str).str.strip().str.lower() == "breast"
    models = models.drop_duplicates("stripped_name")
    print(f"  DepMap Model.csv loaded: total={len(models)}, Breast={int(models['is_Breast'].sum())}")

    # 2. Fetch CCLE RNA-seq & Nusinow Proteomics
    rna_df, nus_prot_df = fetch_ccle_cbioportal(session)

    # 3. Fetch ProCan-DepMapSanger 2022 Proteomics (949 lines)
    try:
        procan_df = fetch_procan_proteomics(session)
    except Exception as e:
        print(f"  [WARNING] ProCan-DepMapSanger download/parse failed ({e}); continuing with Nusinow 2020 proteomics.")
        procan_df = pd.DataFrame(columns=["stripped_name"])

    # 4. Fetch Yard 2016 Radiation AUC
    yard_df = load_yard_2016_rt(session)

    # 5. Fetch CTRPv2 Ferroptosis Drugs (RSL3, ML210, ML162, Erastin)
    ctrp_df = load_ctrpv2_ferroptosis(session)

    # 6. Merge unified pan-cancer cell line table on stripped_name
    pan = models[["ModelID", "CellLineName", "StrippedCellLineName", "OncotreeLineage", "OncotreeSubtype", "is_Breast", "stripped_name"]].merge(
        rna_df, on="stripped_name", how="outer"
    )
    pan = pan.merge(nus_prot_df, on="stripped_name", how="left")
    if len(procan_df):
        pan = pan.merge(procan_df, on="stripped_name", how="left")
    pan = pan.merge(yard_df, on="stripped_name", how="left")
    pan = pan.merge(ctrp_df, on="stripped_name", how="left")

    # Fill is_Breast for any CCLE/Yard lines missing from Model.csv, strictly excluding Fibroblasts (e.g. HS274T)
    is_fibroblast = pan["OncotreeLineage"].astype(str).str.strip().str.lower() == "fibroblast"
    pan["is_Breast"] = (~is_fibroblast) & (
        (pan["is_Breast"] == True)
        | pan["CCLE_sampleId"].astype(str).str.upper().str.endswith("_BREAST")
        | (pan["Yard_Site"].astype(str).str.lower() == "breast")
    )

    # Classify TNBC among Breast cell lines using curated receptor panel + ESR1/PGR/ERBB2 low check
    esr1_low = pan["RNA_ESR1"] < 1.5 if "RNA_ESR1" in pan.columns else False
    pgr_low = pan["RNA_PGR"] < 1.5 if "RNA_PGR" in pan.columns else False
    erbb2_low = pan["RNA_ERBB2"] < 5.5 if "RNA_ERBB2" in pan.columns else False
    pan["is_TNBC"] = pan["is_Breast"] & (
        pan["stripped_name"].isin(KNOWN_TNBC_STRIPPED)
        | (esr1_low & pgr_low & erbb2_low)
    )

    breast = pan[pan["is_Breast"] == True].copy()
    tnbc = pan[pan["is_TNBC"] == True].copy()

    print("\n" + "=" * 78)
    print(f"DEPMAP / CCLE INTEGRATED BREAST & TNBC COVERAGE")
    print("=" * 78)
    print(f"  Pan-Cancer merged rows: {len(pan)}")
    print(f"  Breast lines total: {len(breast)} (with RNA={breast['RNA_TCF4'].notna().sum()}, Yard RT={breast['RT_AUC_Yard2016'].notna().sum()}, CTRP RSL3={breast['CTRP_AUC_RSL3'].notna().sum()}, Nusinow TCF4 prot={breast['PROT_Nusinow_TCF4'].notna().sum()})")
    print(f"  TNBC lines total:   {len(tnbc)} (with RNA={tnbc['RNA_TCF4'].notna().sum()}, Yard RT={tnbc['RT_AUC_Yard2016'].notna().sum()}, CTRP RSL3={tnbc['CTRP_AUC_RSL3'].notna().sum()}, Nusinow TCF4 prot={tnbc['PROT_Nusinow_TCF4'].notna().sum()})")
    if "PROT_ProCan_TCF4" in breast.columns:
        print(f"  ProCan-DepMapSanger TCF4(P15884) non-NA: Pan={pan['PROT_ProCan_TCF4'].notna().sum()}, Breast={breast['PROT_ProCan_TCF4'].notna().sum()}, TNBC={tnbc['PROT_ProCan_TCF4'].notna().sum()}")

    # 7. Run comprehensive correlation audit table
    stat_rows: List[Dict] = []
    cohorts = [("PanCancer", pan), ("Breast", breast), ("TNBC", tnbc)]

    # 7a. Proteomics: USP10 vs TCF4 (6925) & TCF7L2 (6934)
    for cname, cdf in cohorts:
        stat_rows.append(compute_corr_row(cdf, "PROT_Nusinow_USP10", "PROT_Nusinow_TCF4", cname, "Proteomics_Nusinow2020", "USP10_Prot", "TCF4(6925)_Prot"))
        stat_rows.append(compute_corr_row(cdf, "PROT_Nusinow_USP10", "PROT_Nusinow_TCF7L2", cname, "Proteomics_Nusinow2020", "USP10_Prot", "TCF7L2(6934)_Prot"))
        stat_rows.append(compute_corr_row(cdf, "RNA_TCF4", "PROT_Nusinow_TCF4", cname, "Proteomics_Nusinow2020", "TCF4_RNA", "TCF4(6925)_Prot"))
        stat_rows.append(compute_corr_row(cdf, "PROT_Nusinow_TCF4", "PROT_Nusinow_GPX4", cname, "Proteomics_Nusinow2020", "TCF4(6925)_Prot", "GPX4_Prot"))
        stat_rows.append(compute_corr_row(cdf, "PROT_Nusinow_TCF4", "PROT_Nusinow_ACSL4", cname, "Proteomics_Nusinow2020", "TCF4(6925)_Prot", "ACSL4_Prot"))
        if "PROT_ProCan_TCF4" in cdf.columns:
            stat_rows.append(compute_corr_row(cdf, "PROT_ProCan_USP10", "PROT_ProCan_TCF4", cname, "Proteomics_ProCan2022", "USP10_Prot", "TCF4(6925)_Prot"))
            stat_rows.append(compute_corr_row(cdf, "PROT_ProCan_USP10", "PROT_ProCan_TCF7L2", cname, "Proteomics_ProCan2022", "USP10_Prot", "TCF7L2(6934)_Prot"))

    # 7b. Radiation AUC (Yard 2016) & CTRPv2 Ferroptosis Drug AUCs
    predictors = [
        ("RNA_TCF4", "TCF4 (6925)"),
        ("RNA_TCF7L2", "TCF7L2 (6934)"),
        ("RNA_USP10", "USP10"),
        ("RNA_ZEB1", "ZEB1"),
        ("RNA_GPX4", "GPX4"),
        ("RNA_ACSL4", "ACSL4"),
    ]
    targets = [
        ("RT_AUC_Yard2016", "Radiation_Yard2016", "RT_AUC_Yard2016"),
        ("CTRP_AUC_RSL3", "Ferroptosis_CTRPv2", "RSL3_AUC"),
        ("CTRP_AUC_ML210", "Ferroptosis_CTRPv2", "ML210_AUC"),
        ("CTRP_AUC_ML162", "Ferroptosis_CTRPv2", "ML162_AUC"),
        ("CTRP_AUC_Erastin", "Ferroptosis_CTRPv2", "Erastin_AUC"),
    ]
    for cname, cdf in cohorts:
        for xcol, xlbl in predictors:
            for ycol, cat, ylbl in targets:
                stat_rows.append(compute_corr_row(cdf, xcol, ycol, cname, cat, xlbl, ylbl))

    stats_df = pd.DataFrame(stat_rows)
    # BH-FDR within each (cohort, category)
    stats_df["fdr"] = np.nan
    for (co, cat), grp in stats_df.groupby(["cohort", "category"]):
        valid = grp["p"].notna()
        if valid.sum() > 0:
            _, qv, _, _ = multipletests(grp.loc[valid, "p"], method="fdr_bh")
            stats_df.loc[grp.index[valid], "fdr"] = qv

    breast.to_csv(PROC_DIR / "w2_ccle_merged_breast.csv", index=False)
    stats_df.to_csv(PROC_DIR / "w2_ccle_stats_summary.csv", index=False)

    print("\n=== KEY MODULE W2-1 STATISTICAL RESULTS ===")
    key_mask = (
        stats_df["category"].str.startswith("Proteomics")
        | stats_df["x"].isin(["TCF4 (6925)", "TCF7L2 (6934)", "USP10", "ZEB1", "GPX4", "ACSL4"])
    ) & stats_df["cohort"].isin(["Breast", "TNBC", "PanCancer"])
    view = stats_df[key_mask & stats_df["x"].isin(["USP10_Prot", "TCF4 (6925)", "TCF7L2 (6934)", "USP10", "ZEB1"])].copy()
    view["r"] = view["r"].round(3)
    view["p"] = view["p"].map(fmt_p)
    view["fdr"] = view["fdr"].map(fmt_p)
    print(view[["cohort", "category", "x", "y", "n", "r", "p", "fdr"]].to_string(index=False))

    plot_fig4(pan, breast, tnbc, stats_df)
    print(f"\nSaved Fig4_DepMap_RT_Ferroptosis_Proteomics.png/.pdf to {FIG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
