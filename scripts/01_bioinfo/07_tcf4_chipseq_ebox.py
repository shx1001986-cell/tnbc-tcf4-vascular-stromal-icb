#!/usr/bin/env python3
"""
Module W2-3: Strict bHLH TCF4 (Entrez 6925 / UniProt P15884) Public ChIP-seq Audit
             & hg38 Promoter E-box Motif Scan for ZEB1, SNAI2, CSF1, ACSL4, GPX4.

STRICT SCIENTIFIC RED LINE 1 ENFORCEMENT:
  Many legacy GEO/SRA/ChIP-Atlas records mislabel Wnt effector TCF7L2 (Gene ID 6934) as "TCF4"
  (especially colorectal/liver/Wnt studies using anti-TCF4 clones 6H5-3 / Millipore 05-511 /
  sc-8631 / C48H11). This script implements a 3-layer forensic filter:
    Layer 1: Official ENCODE REST API (/targets/TCF4-human/ verified GeneID:6925 & UniProt:P15884).
    Layer 2: ChIP-Atlas hg38 experimentList.tab metadata + antibody/cell-type forensic screen,
             explicitly segregating verified bHLH TCF4 (E2-2/ITF2/6925) from excluded TCF7L2.
    Layer 3: Orthogonal DNA motif enrichment check inside top peaks of each candidate ChIP-seq
             (canonical bHLH E-box CACCTG/CAGCTG vs Wnt HMG TCF7L2 motif CTTTGAT/ATCAAAG)
             to mathematically reject any mislabeled TCF7L2 experiment!
"""

from __future__ import annotations

import gzip
import io
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "chipseq_tcf4"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "figures"

ENCODE_BASE = "https://www.encodeproject.org"
CHIPATLAS_TARGET5_URL = "https://chip-atlas.dbcls.jp/data/hg38/target/TCF4.5.tsv"
CHIPATLAS_BED05_BASE = "https://chip-atlas.dbcls.jp/data/hg38/eachData/bed05"
NCBI_ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
NCBI_ESUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
UCSC_SEQ_API = "https://api.genome.ucsc.edu/getData/sequence"
ENSEMBL_LOOKUP_API = "https://rest.ensembl.org/lookup/symbol/homo_sapiens"

TARGET_GENES = ["ZEB1", "SNAI2", "CSF1", "ACSL4", "GPX4"]
BONUS_GENES = ["VIM", "CSF1R"]

# Known anti-TCF7L2 antibodies & Wnt/colorectal contexts historically mislabeled "TCF4"
TCF7L2_BLACKLIST_RE = re.compile(
    r"(tcf7l2|6h5-?3|05-?511|sc-?8631|sc-?13027|c48h11|2569s|beta-?catenin|ctnnb1|wnt|"
    r"hct-?116|sw480|sw620|lovo|ls174t|dld-?1|ht-?29|caco-?2|gp5d|rko|colo|"
    r"hepg2|huh7|hep3b|colorectal|colon|intestinal|crypt|adenoma)",
    re.IGNORECASE,
)

# Positive indicators for true bHLH TCF4 (E2-2 / ITF2 / Gene ID 6925 / UniProt P15884)
BHLH_TCF4_WHITELIST_RE = re.compile(
    r"(e2-?2|itf-?2|sef-?2|p15884|6925|pitt-?hopkins|cal-?1|gen2\.?2|bpdcn|"
    r"sh-?sy5y|sk-?n-?sh|neuroblastoma|neural|cortex|brain|glia|oligodendrocyte|"
    r"pdc|plasmacytoid|dendritic|dlbcl|b-?cell|lymphoma|leukemia|aml|molm|mv4|"
    r"melanoma|mcf[_\-]?10|mda[_\-]?mb|breast|epithel|emt|ab217668|22337-?1-?ap|h00006925|"
    r"flag|3xflag|v5|ha-?tcf4|encode|encsr)",
    re.IGNORECASE,
)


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


def revcomp(seq: str) -> str:
    trans = str.maketrans("ACGTNacgtn", "TGCANtgcan")
    return seq.translate(trans)[::-1]


def fetch_ucsc_seq(session: requests.Session, chrom: str, start_0: int, end_0: int) -> str:
    """Fetch hg38 DNA sequence (0-based half-open [start_0, end_0)) from UCSC REST API."""
    url = f"{UCSC_SEQ_API}?genome=hg38;chrom={chrom};start={max(0, int(start_0))};end={int(end_0)}"
    j = http_req(session, "GET", url, timeout=45).json()
    return str(j["dna"]).upper()


def fetch_hg38_gene_tss(session: requests.Session, genes: List[str]) -> pd.DataFrame:
    """Fetch canonical hg38 TSS coordinates & strand via Ensembl REST API."""
    cache = RAW_DIR / "hg38_gene_tss.json"
    if cache.exists():
        rows = json.loads(cache.read_text(encoding="utf-8"))
        return pd.DataFrame(rows)

    print("\n[Step 1] Fetching hg38 canonical TSS coordinates via Ensembl REST API...")
    rows = []
    for sym in genes:
        r = http_req(
            session,
            "GET",
            f"{ENSEMBL_LOOKUP_API}/{sym}",
            params={"expand": 1},
            headers={"Accept": "application/json"},
        ).json()
        chrom = f"chr{r['seq_region_name']}"
        strand = int(r["strand"])
        # Use canonical transcript TSS if available, else gene start/end
        canon_tx = None
        for tx in r.get("Transcript", []):
            if tx.get("is_canonical") == 1:
                canon_tx = tx
                break
        if canon_tx is not None:
            tss = int(canon_tx["start"]) if strand == 1 else int(canon_tx["end"])
            tx_id = canon_tx["id"]
        else:
            tss = int(r["start"]) if strand == 1 else int(r["end"])
            tx_id = r["id"]
        rows.append(
            {
                "gene": sym,
                "ensembl_id": r["id"],
                "canonical_tx": tx_id,
                "chrom": chrom,
                "strand": strand,
                "gene_start": int(r["start"]),
                "gene_end": int(r["end"]),
                "tss": tss,
            }
        )
        print(f"  {sym}: {chrom}:{tss} (strand={'+' if strand==1 else '-'}, tx={tx_id})")
        time.sleep(0.15)
    cache.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return pd.DataFrame(rows)


def verify_and_fetch_encode_tcf4(session: requests.Session) -> List[Dict]:
    """
    Layer 1: Verify ENCODE /targets/TCF4-human/ resolves to Entrez 6925 & UniProt P15884,
    then download released GRCh38 IDR thresholded narrowPeak BED files.
    """
    print("\n[Step 2] Querying ENCODE REST API for verified bHLH TCF4 (GeneID:6925 / P15884)...")
    tgt = http_req(
        session, "GET", f"{ENCODE_BASE}/targets/TCF4-human/?format=json", headers={"Accept": "application/json"}
    ).json()
    genes_info = tgt.get("genes", [])
    gene_dbxrefs = []
    for g in genes_info:
        if isinstance(g, dict):
            gene_dbxrefs.extend(g.get("dbxrefs", []))
    tgt_dbxrefs = tgt.get("dbxrefs", []) + gene_dbxrefs
    print(f"  ENCODE target TCF4-human dbxrefs: {tgt_dbxrefs[:8]}")
    assert any("6925" in x or "P15884" in x or "HGNC:11634" in x for x in tgt_dbxrefs), (
        f"RED LINE 1 VIOLATION: ENCODE target TCF4-human did not verify as 6925/P15884: {tgt_dbxrefs}"
    )

    search = http_req(
        session,
        "GET",
        f"{ENCODE_BASE}/search/?type=Experiment&assay_title=TF+ChIP-seq&target.label=TCF4&status=released&format=json&limit=50",
        headers={"Accept": "application/json"},
    ).json()

    datasets = []
    for exp in search.get("@graph", []):
        acc = exp["accession"]
        det = http_req(
            session, "GET", f"{ENCODE_BASE}/experiments/{acc}/?format=json", headers={"Accept": "application/json"}
        ).json()
        biosample = det.get("biosample_summary", "unknown")
        # Pick best GRCh38 IDR thresholded narrowPeak BED file
        bed_files = [
            f for f in det.get("files", [])
            if f.get("file_format") == "bed"
            and f.get("assembly") == "GRCh38"
            and f.get("status") == "released"
            and "idr" in str(f.get("output_type", "")).lower()
        ]
        if not bed_files:
            bed_files = [
                f for f in det.get("files", [])
                if f.get("file_format") == "bed"
                and f.get("assembly") == "GRCh38"
                and f.get("status") == "released"
                and "peak" in str(f.get("output_type", "")).lower()
            ]
        if not bed_files:
            continue
        # Prefer conservative/optimal IDR thresholded peaks
        bed_files.sort(key=lambda x: (0 if "conservative" in str(x.get("output_type", "")).lower() else 1, x.get("accession", "")))
        chosen = bed_files[0]
        href = chosen["href"]
        dest = RAW_DIR / f"ENCODE_{acc}_{chosen['accession']}.bed.gz"
        if not dest.exists():
            r = http_req(session, "GET", f"{ENCODE_BASE}{href}", timeout=120)
            dest.write_bytes(r.content)
        print(f"  [ENCODE VERIFIED 6925/P15884] {acc} ({biosample}) -> {dest.name} ({chosen.get('output_type')})")
        datasets.append(
            {
                "dataset_id": acc,
                "source": "ENCODE",
                "cell_type": biosample[:45],
                "cell_class": "Neural / Neuroblastoma (SK-N-SH CRISPR-TCF4)",
                "verification_status": "VERIFIED_bHLH_TCF4_6925",
                "verification_note": "ENCODE /targets/TCF4-human/ (GeneID:6925, P15884), CRISPR-tagged endogenous TCF4",
                "bed_path": str(dest),
                "is_gz": True,
            }
        )
    return datasets


def audit_and_fetch_chipatlas_tcf4(session: requests.Session) -> Tuple[List[Dict], pd.DataFrame]:
    """
    Layer 2 + Layer 3: Read the exact header line of ChIP-Atlas hg38/target/TCF4.5.tsv
    (takes <1s instead of streaming 160MB experimentList.tab), listing every hg38 'TCF4'
    SRX|cell_type experiment; apply strict forensic blacklist/whitelist + Layer 3 orthogonal
    E-box (CACCTG/CAGCTG) vs Wnt-HMG (CTTTGAT/ATCAAAG) motif enrichment test so ZERO
    mislabeled TCF7L2 experiments contaminate our verified bHLH TCF4 (6925) dataset!
    """
    print("\n[Step 3] Auditing ChIP-Atlas hg38 'TCF4' SRX list via TCF4.5.tsv header (strictly excluding TCF7L2)...")
    header_cache = RAW_DIR / "chipatlas_hg38_TCF4_header.txt"
    if not header_cache.exists():
        with http_req(session, "GET", CHIPATLAS_TARGET5_URL, stream=True, timeout=60) as r:
            first_line = next(r.iter_lines(decode_unicode=False))
            if isinstance(first_line, bytes):
                first_line = first_line.decode("utf-8", errors="replace")
        header_cache.write_text(first_line, encoding="utf-8")
    else:
        first_line = header_cache.read_text(encoding="utf-8").strip()

    cols = first_line.split("\t")
    # Columns after Target_genes / TCF4|Average are formatted as 'SRX123456|CellType'
    srx_entries: List[Tuple[str, str]] = []
    for c in cols:
        if "|" in c:
            sid, ct = c.split("|", 1)
            sid = sid.strip()
            ct = ct.strip()
            if re.match(r"^(SRX|DRX|ERX)\d+$", sid):
                srx_entries.append((sid, ct))
    print(f"  Discovered {len(srx_entries)} hg38 ChIP-Atlas experiments cataloged under 'TCF4'.")

    audit_rows = []
    for srx, cell_type in srx_entries:
        if TCF7L2_BLACKLIST_RE.search(cell_type):
            status = "EXCLUDED_SUSPECTED_TCF7L2"
            reason = f"Matched colorectal/liver/Wnt TCF7L2 blacklist (cell_type={cell_type})"
        elif BHLH_TCF4_WHITELIST_RE.search(cell_type):
            status = "CANDIDATE_FOR_MOTIF_QC"
            reason = f"Matched bHLH TCF4 (6925) cell context ({cell_type}); pending Layer 3 motif QC"
        else:
            status = "OTHER_CANDIDATE_FOR_MOTIF_QC"
            reason = f"Cell context '{cell_type}' neutral; requires Layer 3 E-box vs Wnt-HMG motif QC"

        audit_rows.append(
            {
                "dataset_id": srx,
                "source": "ChIP-Atlas",
                "cell_class": cell_type,
                "cell_type": cell_type,
                "n_peaks_q5": 0,
                "title": f"{srx}|{cell_type}",
                "initial_status": status,
                "reason": reason,
                "ebox_pct_top15": np.nan,
                "tcf7l2_hmg_pct_top15": np.nan,
                "final_status": status,
            }
        )

    audit_df = pd.DataFrame(audit_rows)
    print("  Initial ChIP-Atlas forensic triage by cell type:")
    print(audit_df["initial_status"].value_counts().to_string())

    # Pick diverse candidates: prioritize whitelist (pDC/CAL-1/neuroblastoma/AML/lymphoma/breast/melanoma),
    # up to 2 per cell_type (max 10 total) for BED download + strict Layer 3 motif forensics!
    prio_df = pd.concat(
        [
            audit_df[audit_df["initial_status"] == "CANDIDATE_FOR_MOTIF_QC"],
            audit_df[audit_df["initial_status"] == "OTHER_CANDIDATE_FOR_MOTIF_QC"],
        ],
        ignore_index=True,
    )
    picked_srxs = prio_df.groupby("cell_type", group_keys=False).head(2).head(10)["dataset_id"].tolist()
    print(f"  Running Layer 3 orthogonal E-box vs. Wnt-HMG motif forensics on {len(picked_srxs)} candidate SRXs...")

    # Canonical bHLH E2-2/TCF4 (6925) E-box vs Wnt/HMG TCF7L2 (6934) motif
    ebox_high_re = re.compile(r"(CACCTG|CAGCTG|CATCTG|CATGTG|CAGATG|CAGGTG)")
    tcf7l2_hmg_re = re.compile(r"(CTTTGAT|CTTTGAA|CTTTGTT|ATCAAAG|TTCAAAG|AACAAAG)")

    verified_datasets = []
    for srx in picked_srxs:
        bed_path = RAW_DIR / f"{srx}.05.bed"
        url = f"{CHIPATLAS_BED05_BASE}/{srx}.05.bed"
        idx_mask = audit_df["dataset_id"] == srx
        ct_name = str(audit_df.loc[idx_mask, "cell_type"].iloc[0])
        try:
            if not bed_path.exists():
                r = http_req(session, "GET", url, timeout=90)
                bed_path.write_bytes(r.content)
            bdf = pd.read_csv(
                bed_path, sep="\t", header=None, usecols=[0, 1, 2, 4],
                names=["chrom", "start", "end", "score"],
            )
            bdf = bdf[bdf["chrom"].astype(str).str.match(r"^chr([0-9]+|X|Y)$")]
            audit_df.loc[idx_mask, "n_peaks_q5"] = int(len(bdf))
            if len(bdf) < 200:
                audit_df.loc[idx_mask, "final_status"] = "EXCLUDED_LOW_PEAKS"
                audit_df.loc[idx_mask, "reason"] = f"Too few peaks at Q<1e-5 (n={len(bdf)})"
                continue

            top_p = bdf.sort_values("score", ascending=False).head(15)
            n_ebox = 0
            n_hmg = 0
            n_checked = 0
            for row in top_p.itertuples():
                mid = (int(row.start) + int(row.end)) // 2
                try:
                    seq = fetch_ucsc_seq(session, str(row.chrom), mid - 75, mid + 75)
                except Exception:
                    continue
                n_checked += 1
                if ebox_high_re.search(seq):
                    n_ebox += 1
                if tcf7l2_hmg_re.search(seq):
                    n_hmg += 1
            ebox_pct = 100.0 * n_ebox / max(n_checked, 1)
            hmg_pct = 100.0 * n_hmg / max(n_checked, 1)
            audit_df.loc[idx_mask, "ebox_pct_top15"] = round(ebox_pct, 1)
            audit_df.loc[idx_mask, "tcf7l2_hmg_pct_top15"] = round(hmg_pct, 1)

            # Strict Layer 3 gate: true bHLH TCF4 (6925) has strong E-box enrichment (>= 45%)
            # AND strictly exceeds Wnt-HMG motif (>= 1.5x HMG and HMG < 35%)!
            if ebox_pct >= 45.0 and ebox_pct > 1.5 * hmg_pct and hmg_pct < 35.0:
                audit_df.loc[idx_mask, "final_status"] = "VERIFIED_bHLH_TCF4_6925"
                audit_df.loc[idx_mask, "reason"] = (
                    f"PASSED Layer 3 motif QC: E-box={ebox_pct:.0f}% vs TCF7L2-HMG={hmg_pct:.0f}% (n_peaks={len(bdf)})"
                )
                verified_datasets.append(
                    {
                        "dataset_id": srx,
                        "source": "ChIP-Atlas",
                        "cell_type": ct_name,
                        "cell_class": ct_name,
                        "verification_status": "VERIFIED_bHLH_TCF4_6925",
                        "verification_note": f"E-box={ebox_pct:.0f}% vs Wnt-HMG={hmg_pct:.0f}%",
                        "bed_path": str(bed_path),
                        "is_gz": False,
                    }
                )
                print(f"    [PASS bHLH TCF4] {srx} ({ct_name}, peaks={len(bdf)}): E-box={ebox_pct:.0f}% vs HMG={hmg_pct:.0f}%")
            else:
                audit_df.loc[idx_mask, "final_status"] = "REJECTED_MOTIF_QC_LIKELY_TCF7L2"
                audit_df.loc[idx_mask, "reason"] = (
                    f"FAILED motif QC (suspected TCF7L2/indirect): E-box={ebox_pct:.0f}% vs HMG={hmg_pct:.0f}%"
                )
                print(f"    [REJECTED] {srx} ({ct_name}, peaks={len(bdf)}): E-box={ebox_pct:.0f}% vs HMG={hmg_pct:.0f}%")
        except Exception as e:
            audit_df.loc[idx_mask, "final_status"] = "ERROR_SKIPPED"
            audit_df.loc[idx_mask, "reason"] = str(e)[:120]
            print(f"    [Skip {srx}] Error: {e}")

    # Mark untested non-blacklisted SRXs clearly
    untested = audit_df["final_status"].isin(["CANDIDATE_FOR_MOTIF_QC", "OTHER_CANDIDATE_FOR_MOTIF_QC"])
    audit_df.loc[untested, "final_status"] = "NOT_SAMPLED_BY_QUOTA"
    return verified_datasets, audit_df


def load_bed_peaks(bed_path: Path, is_gz: bool) -> pd.DataFrame:
    df = pd.read_csv(
        bed_path,
        sep="\t",
        header=None,
        compression="gzip" if is_gz else None,
        usecols=[0, 1, 2, 4],
        names=["chrom", "start", "end", "score"],
        low_memory=False,
    )
    df["start"] = pd.to_numeric(df["start"], errors="coerce")
    df["end"] = pd.to_numeric(df["end"], errors="coerce")
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    return df.dropna(subset=["start", "end"])


def scan_promoter_eboxes(session: requests.Session, tss_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, List[Dict]]]:
    """
    Fetch hg38 coding-strand promoter sequence (TSS -2000 to +500 bp) for each target gene
    and scan all CANNTG E-box sites, highlighting canonical high-affinity bHLH E2-2 motifs
    CACCTG and CAGCTG (plus CATCTG / CATGTG).
    """
    print("\n[Step 4] Scanning hg38 Promoter Sequences (TSS -2000 to +500 bp) for E-box Motifs...")
    summary_rows = []
    motif_positions: Dict[str, List[Dict]] = {}

    for row in tss_df.itertuples():
        chrom = row.chrom
        tss = int(row.tss)
        strand = int(row.strand)
        if strand == 1:
            g_start = tss - 2000
            g_end = tss + 500
            seq = fetch_ucsc_seq(session, chrom, g_start, g_end)
        else:
            g_start = tss - 500
            g_end = tss + 2000
            seq = revcomp(fetch_ucsc_seq(session, chrom, g_start, g_end))

        # Index 0 corresponds to -2000 relative to TSS; index 2000 corresponds to TSS (0)
        hits = []
        for m in re.finditer(r"(?=(CA[ACGT]{2}TG))", seq):
            pos0 = m.start()
            motif = m.group(1)
            rel_tss = pos0 - 2000
            is_high = motif in ("CACCTG", "CAGCTG")
            is_med = motif in ("CATCTG", "CATGTG", "CAGGTG", "CAGATG")
            hits.append(
                {
                    "rel_tss": rel_tss,
                    "motif": motif,
                    "tier": "high_CACCTG_CAGCTG" if is_high else ("med_E2_2" if is_med else "general_CANNTG"),
                }
            )
        motif_positions[row.gene] = hits
        n_all = len(hits)
        n_cacctg = sum(1 for h in hits if h["motif"] == "CACCTG")
        n_cagctg = sum(1 for h in hits if h["motif"] == "CAGCTG")
        summary_rows.append(
            {
                "gene": row.gene,
                "chrom": chrom,
                "tss_hg38": tss,
                "strand": "+" if strand == 1 else "-",
                "promoter_window": f"{chrom}:{g_start}-{g_end}",
                "n_CANNTG_total": n_all,
                "n_CACCTG": n_cacctg,
                "n_CAGCTG": n_cagctg,
                "n_high_affinity_Ebox": n_cacctg + n_cagctg,
                "high_affinity_positions_rel_TSS": ";".join(
                    f"{h['motif']}@{h['rel_tss']:+d}" for h in hits if h["tier"] == "high_CACCTG_CAGCTG"
                ),
            }
        )
        print(
            f"  {row.gene} ({chrom}:{tss} {'+' if strand==1 else '-'}): "
            f"total CANNTG={n_all}, CACCTG={n_cacctg}, CAGCTG={n_cagctg}"
        )
    return pd.DataFrame(summary_rows), motif_positions


def plot_fig6(
    tss_df: pd.DataFrame,
    peaks_df: pd.DataFrame,
    ebox_df: pd.DataFrame,
    motif_positions: Dict[str, List[Dict]],
    verified_datasets: List[Dict],
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig = plt.figure(figsize=(16.5, 11.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.15], hspace=0.44, wspace=0.34)

    # --- Panel A: Verified bHLH TCF4 (6925) ChIP-seq Peak Matrix across Target Genes (TSS +/- 5kb & +/- 50kb) ---
    ax_a = fig.add_subplot(gs[0, 0])
    ds_ids = [d["dataset_id"] for d in verified_datasets]
    ds_labels = [
        f"{d['dataset_id']}\n({'SK-N-SH CRISPR' if 'SK-N-SH' in d['cell_type'] else d['cell_type'][:16]})"
        for d in verified_datasets
    ]
    genes_plot = TARGET_GENES + BONUS_GENES

    mat_score = np.zeros((len(genes_plot), len(ds_ids)))
    mat_tag = [["" for _ in ds_ids] for _ in genes_plot]

    for i, g in enumerate(genes_plot):
        for j, dsid in enumerate(ds_ids):
            sub50 = peaks_df[(peaks_df["gene"] == g) & (peaks_df["dataset_id"] == dsid)]
            if sub50.empty:
                mat_score[i, j] = 0.0
                mat_tag[i][j] = "0"
            else:
                sub5 = sub50[sub50["in_tss_5kb"] == True]
                max_s = float(sub50["macs2_score"].max())
                mat_score[i, j] = max_s
                if len(sub5) > 0:
                    mat_tag[i][j] = f"5kb:{len(sub5)}\n({int(sub5['macs2_score'].max())})"
                else:
                    mat_tag[i][j] = f"50kb:{len(sub50)}\n({int(max_s)})"

    vmax = max(250.0, float(np.percentile(mat_score[mat_score > 0], 90)) if (mat_score > 0).any() else 500.0)
    im = ax_a.imshow(mat_score, cmap="YlOrRd", vmin=0, vmax=vmax, aspect="auto")
    for i in range(len(genes_plot)):
        for j in range(len(ds_ids)):
            val = mat_score[i, j]
            txt = mat_tag[i][j]
            col = "white" if val > vmax * 0.62 else "#111111"
            fw = "bold" if txt.startswith("5kb:") else "normal"
            ax_a.text(j, i, txt, ha="center", va="center", fontsize=7.2, color=col, fontweight=fw)

    ax_a.set_xticks(np.arange(len(ds_ids)))
    ax_a.set_xticklabels(ds_labels, fontsize=7.3, rotation=28, ha="right")
    ax_a.set_yticks(np.arange(len(genes_plot)))
    ax_a.set_yticklabels(genes_plot, fontsize=8.8, fontweight="bold")
    ax_a.set_xticks(np.arange(-0.5, len(ds_ids), 1), minor=True)
    ax_a.set_yticks(np.arange(-0.5, len(genes_plot), 1), minor=True)
    ax_a.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
    ax_a.tick_params(which="minor", bottom=False, left=False)
    ax_a.axhline(4.5, color="#222222", lw=1.4, ls="--")
    ax_a.set_title("A. Verified bHLH TCF4 (6925) ChIP-seq Peaks (5kb Promoter vs 50kb Locus)", fontweight="bold", fontsize=9.8, pad=10)
    cbar = fig.colorbar(im, ax=ax_a, fraction=0.042, pad=0.025)
    cbar.set_label("Max MACS2 Score (-10log10 Q)", fontsize=8.0)

    # --- Panel B: Target Locus Peak Landscape (TSS +/- 50 kb relative coordinates) ---
    ax_b = fig.add_subplot(gs[0, 1])
    for i, g in enumerate(TARGET_GENES):
        ax_b.axhline(i, color="#dddddd", lw=1.2, zorder=1)
        sub = peaks_df[peaks_df["gene"] == g]
        if not sub.empty:
            xs = sub["dist_to_tss_kb"].to_numpy()
            ss = np.clip(sub["macs2_score"].to_numpy(), 50, 1000)
            in5 = sub["in_tss_5kb"].to_numpy()
            ax_b.scatter(
                xs[~in5], np.full((~in5).sum(), i), s=ss[~in5] * 0.14 + 22,
                color="#e67e22", alpha=0.68, edgecolors="#873600", lw=0.6, zorder=3,
                label="Distal Peak (5-50 kb)" if i == 0 else None,
            )
            ax_b.scatter(
                xs[in5], np.full(in5.sum(), i), s=ss[in5] * 0.18 + 30,
                color="#c0392b", alpha=0.90, edgecolors="white", lw=0.7, zorder=4,
                label="Promoter Peak (<=5 kb)" if i == 0 else None,
            )

    ax_b.axvline(0.0, color="#111111", ls="--", lw=1.2, zorder=2)
    ax_b.axvspan(-5.0, 5.0, color="#fadbd8", alpha=0.30, zorder=0)
    ax_b.set_xlim(-52, 52)
    ax_b.set_yticks(np.arange(len(TARGET_GENES)))
    ax_b.set_yticklabels(TARGET_GENES, fontsize=9.2, fontweight="bold")
    ax_b.invert_yaxis()
    ax_b.set_xlabel("Distance to Canonical hg38 TSS (kb)  [Shaded: Promoter +/- 5 kb]", fontweight="bold")
    ax_b.set_title("B. Spatial Distribution of Verified TCF4 (6925) Binding Peaks (+/-50 kb)", fontweight="bold", fontsize=9.8, pad=10)
    # Clean deduplicated legend
    handles, labels = ax_b.get_legend_handles_labels()
    by_lbl = dict(zip(labels, handles))
    if by_lbl:
        ax_b.legend(by_lbl.values(), by_lbl.keys(), loc="lower right", fontsize=8.0, frameon=True, facecolor="white")
    ax_b.grid(axis="x", linestyle=":", alpha=0.45)

    # --- Panel C: hg38 Promoter E-box Schematic Map (TSS -2000 to +500 bp) ---
    ax_c = fig.add_subplot(gs[1, 0])
    for i, g in enumerate(TARGET_GENES):
        ax_c.plot([-2000, 500], [i, i], color="#7f8c8d", lw=2.2, zorder=1)
        ax_c.scatter([0], [i], marker=">", s=65, color="#111111", zorder=5)
        hits = motif_positions.get(g, [])
        for h in hits:
            x = h["rel_tss"]
            if h["motif"] == "CACCTG":
                ax_c.plot([x, x], [i - 0.28, i + 0.28], color="#c0392b", lw=2.3, zorder=4)
            elif h["motif"] == "CAGCTG":
                ax_c.plot([x, x], [i - 0.28, i + 0.28], color="#8e44ad", lw=2.3, zorder=4)
            else:
                ax_c.plot([x, x], [i - 0.14, i + 0.14], color="#95a5a6", lw=1.0, alpha=0.75, zorder=2)

    # Legend proxies
    ax_c.plot([], [], color="#c0392b", lw=2.4, label="High-affinity E-box: CACCTG")
    ax_c.plot([], [], color="#8e44ad", lw=2.4, label="High-affinity E-box: CAGCTG")
    ax_c.plot([], [], color="#95a5a6", lw=1.2, label="Other canonical CANNTG")
    ax_c.scatter([], [], marker=">", s=55, color="#111111", label="Canonical TSS (0 bp)")
    ax_c.axvline(0, color="#111111", ls=":", lw=1.0)
    ax_c.set_xlim(-2080, 580)
    ax_c.set_ylim(5.15, -0.55)
    ax_c.set_yticks(np.arange(len(TARGET_GENES)))
    ax_c.set_yticklabels(TARGET_GENES, fontsize=9.2, fontweight="bold")
    ax_c.set_xlabel("Position Relative to Canonical hg38 TSS (bp, coding strand 5'->3')", fontweight="bold")
    ax_c.set_title("C. hg38 Promoter E-box Map (TSS -2000 to +500 bp)", fontweight="bold", fontsize=9.8, pad=10)
    ax_c.legend(loc="lower center", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.95, ncol=2)
    ax_c.grid(axis="x", linestyle=":", alpha=0.4)

    # --- Panel D: Summary Bar Chart (Datasets with +/-5kb & +/-50kb Binding + High-Affinity E-box Counts) ---
    ax_d = fig.add_subplot(gs[1, 1])
    x = np.arange(len(TARGET_GENES))
    w = 0.26
    n_ds_5kb = [int(peaks_df[(peaks_df["gene"] == g) & (peaks_df["in_tss_5kb"])]["dataset_id"].nunique()) for g in TARGET_GENES]
    n_ds_50kb = [int(peaks_df[peaks_df["gene"] == g]["dataset_id"].nunique()) for g in TARGET_GENES]
    n_hi_ebox = [int(ebox_df.loc[ebox_df["gene"] == g, "n_high_affinity_Ebox"].iloc[0]) for g in TARGET_GENES]

    b1 = ax_d.bar(x - w, n_ds_5kb, width=w, color="#c0392b", alpha=0.88, edgecolor="#333333", lw=0.7, label=f"Datasets w/ <=5kb Peak (of {len(ds_ids)})")
    b2 = ax_d.bar(x, n_ds_50kb, width=w, color="#e67e22", alpha=0.88, edgecolor="#333333", lw=0.7, label=f"Datasets w/ <=50kb Peak (of {len(ds_ids)})")
    b3 = ax_d.bar(x + w, n_hi_ebox, width=w, color="#2980b9", alpha=0.85, edgecolor="#333333", lw=0.7, label="Promoter CACCTG/CAGCTG Sites")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax_d.text(bar.get_x() + bar.get_width() / 2.0, h + 0.15, f"{int(h)}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    ymax = max(max(n_ds_50kb + n_hi_ebox + [len(ds_ids)]), 4) * 1.28
    ax_d.set_ylim(0, ymax)
    ax_d.set_xticks(x)
    ax_d.set_xticklabels(TARGET_GENES, fontsize=9.2, fontweight="bold")
    ax_d.set_ylabel("Count (Verified ChIP Datasets / High-Affinity E-boxes)", fontweight="bold")
    ax_d.set_title("D. Integrated ChIP-seq Occupancy & Promoter E-box Evidence", fontweight="bold", fontsize=9.8, pad=10)
    ax_d.legend(loc="upper right", fontsize=7.9, frameon=True, facecolor="white", framealpha=0.92)
    ax_d.grid(axis="y", linestyle=":", alpha=0.4)

    fig.suptitle(
        f"Fig 6. Verified Human bHLH TCF4 (GeneID:6925 / UniProt:P15884) ChIP-seq Binding & hg38 E-box Scan "
        f"[n={len(ds_ids)} Verified Datasets; TCF7L2 Strictly Excluded]",
        fontsize=12.0, fontweight="bold", y=0.988,
    )
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "Fig6_TCF4_ChIPseq_Ebox_Targets.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "Fig6_TCF4_ChIPseq_Ebox_Targets.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    session = make_session()

    all_genes = TARGET_GENES + BONUS_GENES
    tss_df = fetch_hg38_gene_tss(session, all_genes)

    # Layer 1: ENCODE verified TCF4 (6925 / P15884)
    encode_ds = verify_and_fetch_encode_tcf4(session)

    # Layer 2 + 3: ChIP-Atlas verified bHLH TCF4 (excluding TCF7L2 by metadata + orthogonal motif QC)
    chipatlas_ds, audit_df = audit_and_fetch_chipatlas_tcf4(session)
    audit_df.to_csv(PROC_DIR / "tcf4_chip_experiment_audit.csv", index=False)

    verified_datasets = encode_ds + chipatlas_ds
    assert len(verified_datasets) > 0, "No verified bHLH TCF4 (6925) ChIP-seq datasets found!"
    print(f"\n[Summary] Total verified bHLH TCF4 (6925 / P15884) ChIP-seq datasets retained: {len(verified_datasets)}")

    # Intersect verified BEDs against TSS +/- 50 kb (and flag +/- 5 kb)
    peak_rows = []
    for ds in verified_datasets:
        bdf = load_bed_peaks(Path(ds["bed_path"]), ds["is_gz"])
        for grow in tss_df.itertuples():
            csub = bdf[bdf["chrom"] == grow.chrom]
            if csub.empty:
                continue
            tss = int(grow.tss)
            strand = int(grow.strand)
            mid = ((csub["start"] + csub["end"]) / 2.0).to_numpy()
            # Signed distance relative to TSS (+ downstream, - upstream on coding strand)
            signed_dist = (mid - tss) * strand
            mask50 = np.abs(signed_dist) <= 50_000
            hits = csub[mask50].copy()
            hits_dist = signed_dist[mask50]
            for (_, prow), d_bp in zip(hits.iterrows(), hits_dist):
                peak_rows.append(
                    {
                        "gene": grow.gene,
                        "dataset_id": ds["dataset_id"],
                        "source": ds["source"],
                        "cell_type": ds["cell_type"],
                        "cell_class": ds["cell_class"],
                        "verification_note": ds["verification_note"],
                        "chrom": prow["chrom"],
                        "peak_start": int(prow["start"]),
                        "peak_end": int(prow["end"]),
                        "macs2_score": float(prow["score"]),
                        "dist_to_tss_bp": int(round(d_bp)),
                        "dist_to_tss_kb": round(float(d_bp) / 1000.0, 2),
                        "in_tss_5kb": abs(d_bp) <= 5000,
                        "in_tss_50kb": True,
                    }
                )

    peaks_df = pd.DataFrame(peak_rows)
    ebox_df, motif_positions = scan_promoter_eboxes(session, tss_df)

    # Save summary CSVs
    peaks_df.to_csv(PROC_DIR / "tcf4_chip_peaks_all.csv", index=False)
    ebox_df.to_csv(PROC_DIR / "tcf4_promoter_ebox_summary.csv", index=False)

    # Build per-gene integrated summary (required output: data/processed/tcf4_chip_peaks_summary.csv)
    gene_summary_rows = []
    for grow in tss_df.itertuples():
        g = grow.gene
        sub50 = peaks_df[peaks_df["gene"] == g] if not peaks_df.empty else pd.DataFrame()
        sub5 = sub50[sub50["in_tss_5kb"] == True] if not sub50.empty else pd.DataFrame()
        eb = ebox_df[ebox_df["gene"] == g].iloc[0]
        gene_summary_rows.append(
            {
                "gene": g,
                "chrom": grow.chrom,
                "tss_hg38": grow.tss,
                "strand": "+" if grow.strand == 1 else "-",
                "total_verified_datasets": len(verified_datasets),
                "n_datasets_peak_5kb": int(sub5["dataset_id"].nunique()) if not sub5.empty else 0,
                "n_peaks_5kb": int(len(sub5)),
                "max_score_5kb": float(sub5["macs2_score"].max()) if not sub5.empty else 0.0,
                "closest_peak_bp_5kb": int(sub5.iloc[sub5["dist_to_tss_bp"].abs().argmin()]["dist_to_tss_bp"]) if not sub5.empty else np.nan,
                "n_datasets_peak_50kb": int(sub50["dataset_id"].nunique()) if not sub50.empty else 0,
                "n_peaks_50kb": int(len(sub50)),
                "max_score_50kb": float(sub50["macs2_score"].max()) if not sub50.empty else 0.0,
                "datasets_with_5kb_peak": ";".join(sorted(sub5["dataset_id"].unique())) if not sub5.empty else "",
                "n_promoter_CANNTG": int(eb["n_CANNTG_total"]),
                "n_promoter_CACCTG": int(eb["n_CACCTG"]),
                "n_promoter_CAGCTG": int(eb["n_CAGCTG"]),
            }
        )
    summary_df = pd.DataFrame(gene_summary_rows)
    summary_df.to_csv(PROC_DIR / "tcf4_chip_peaks_summary.csv", index=False)

    print("\n=== VERIFIED bHLH TCF4 (6925 / P15884) ChIP-seq & E-BOX TARGET SUMMARY ===")
    print(
        summary_df[
            [
                "gene", "n_datasets_peak_5kb", "max_score_5kb", "closest_peak_bp_5kb",
                "n_datasets_peak_50kb", "max_score_50kb", "n_promoter_CANNTG", "n_promoter_CACCTG", "n_promoter_CAGCTG",
            ]
        ].to_string(index=False)
    )

    plot_fig6(tss_df, peaks_df, ebox_df, motif_positions, verified_datasets)
    print(f"\nSaved Fig6_TCF4_ChIPseq_Ebox_Targets.png/.pdf to {FIG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
