"""
preprocessing.py — Robust ingestion and preprocessing for heterogeneous
lipidomics / metabolomics exports (MSDIAL, LipidSearch, Lipotype, etc.).

This module sits between file I/O and the existing analysis pipeline.
It auto-detects column roles, strips metadata, validates abundance data,
parses diverse lipid names, and produces the canonical DataFrame contracts
expected by all downstream functions.

Output contract (identical to legacy pipeline):
    df_raw  : columns = ["Sample Name", <abundance cols …>]
    df_meta : columns = ["Sample Name", "Head Group", "Head Group 2",
                          "Acyl Chain Length", "Unsaturation", "Unsaturation 2"]
"""

import re
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

METADATA_BLACKLIST = {
    "average rt(min)", "average mz", "adduct type", "formula",
    "ontology", "inchikey", "smiles", "ms/ms spectrum",
    "alignment id", "comment", "reference rt", "reference m/z",
    "total score", "s/n average", "msms spectrum",
    "post curation result", "fill %", "dot product",
    "reverse dot product", "fragment presence %",
    "spectrum reference file name", "ms1 isotopic spectrum",
    "ms/ms assigned", "quantmass", "rt left(min)", "rt right(min)",
}

LIPID_ID_HINTS = [
    "metabolite name", "lipid species", "lipid name",
    "compound name", "shorthand notation", "sample name",
]

NON_LIPID_DENYLIST = {
    "vitamin", "unknown", "metabolite", "adenosine",
    "cholecalciferol", "w/o", "could not", "unparsed",
    "unidentified", "noise",
    # Chemical contaminants / reagents / non-biological compounds
    "cyclopentasiloxane", "cyclohexasiloxane", "phthalate",
    "dioctyl", "elaidylphosphocholine", "coq",
    "docosenamide", "siloxane",
}


# ---------------------------------------------------------------------------
# PreprocessReport — structured validation summary
# ---------------------------------------------------------------------------

@dataclass
class PreprocessReport:
    """Collects all warnings / diagnostics from a preprocessing run."""
    detected_lipid_column: str = ""
    detected_sample_columns: List[str] = field(default_factory=list)
    removed_metadata_columns: List[str] = field(default_factory=list)
    dropped_nonlipid_rows: int = 0
    dropped_nonlipid_categories: List[str] = field(default_factory=list)
    dropped_allzero_columns: List[str] = field(default_factory=list)
    dropped_nonnumeric_columns: List[str] = field(default_factory=list)
    dropped_duplicate_columns: List[str] = field(default_factory=list)
    failed_numeric_coercions: int = 0
    failed_lipid_parses: int = 0
    duplicates_collapsed: int = 0
    column_confidence: Dict[str, float] = field(default_factory=dict)
    inferred_cohorts: Dict[str, str] = field(default_factory=dict)
    missing_summary: List[dict] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def add_warning(self, msg: str):
        self.warnings.append(msg)
        logger.warning(msg)

    def summary_lines(self) -> List[str]:
        """Return human-readable summary lines for UI display."""
        lines = []
        if self.detected_lipid_column:
            lines.append(f"Lipid ID column: {self.detected_lipid_column}")
        if self.detected_sample_columns:
            lines.append(f"Sample/abundance columns detected: "
                         f"{len(self.detected_sample_columns)}")
        if self.removed_metadata_columns:
            lines.append(f"Metadata columns removed: "
                         f"{len(self.removed_metadata_columns)} "
                         f"({', '.join(self.removed_metadata_columns[:5])}"
                         f"{'…' if len(self.removed_metadata_columns) > 5 else ''})")
        if self.dropped_allzero_columns:
            lines.append(f"All-zero columns dropped: "
                         f"{len(self.dropped_allzero_columns)}")
        if self.dropped_nonnumeric_columns:
            lines.append(f"Non-numeric columns dropped: "
                         f"{len(self.dropped_nonnumeric_columns)}")
        if self.dropped_duplicate_columns:
            lines.append(f"Duplicate columns dropped: "
                         f"{len(self.dropped_duplicate_columns)}")
        if self.failed_numeric_coercions:
            lines.append(f"Non-numeric cells coerced to missing: "
                         f"{self.failed_numeric_coercions}")
        if self.failed_lipid_parses:
            lines.append(f"Lipid names that could not be parsed: "
                         f"{self.failed_lipid_parses}")
        if self.duplicates_collapsed > 0:
            lines.append(f"Duplicate lipid rows consolidated (sum): "
                         f"{self.duplicates_collapsed}")
        if self.dropped_nonlipid_rows:
            cats = ", ".join(self.dropped_nonlipid_categories[:8])
            lines.append(f"Non-lipid rows removed: "
                         f"{self.dropped_nonlipid_rows} ({cats})")
        for w in self.warnings:
            lines.append(f"⚠ {w}")
        return lines


# ---------------------------------------------------------------------------
# Column detection
# ---------------------------------------------------------------------------

def detect_lipid_id_column(
    df: pd.DataFrame,
    user_hint: Optional[str] = None,
) -> str:
    """
    Return the column name most likely holding lipid identifiers.

    Priority:
      1. Exact match to *user_hint* (if provided and present).
      2. Case-insensitive substring match against LIPID_ID_HINTS.
      3. Fallback: first column.
    """
    # 1. User-supplied hint
    if user_hint and str(user_hint).strip():
        hint = str(user_hint).strip()
        if hint in df.columns:
            return hint
        # Case-insensitive fallback
        for col in df.columns:
            if str(col).lower().strip() == hint.lower().strip():
                return col

    # 2. Scan known hint strings
    lowered = {c: str(c).lower().strip() for c in df.columns}
    for hint_str in LIPID_ID_HINTS:
        for col, low in lowered.items():
            if hint_str in low:
                return col

    # 3. Fallback: first column
    return df.columns[0]


def detect_abundance_columns(
    df: pd.DataFrame,
    lipid_col: str,
    report: Optional[PreprocessReport] = None,
) -> List[str]:
    """
    Return column names that are numeric abundance data.

    Excludes:
      - The lipid identifier column.
      - Columns whose name (lowered) is in METADATA_BLACKLIST.
      - Columns where >80% of values fail pd.to_numeric coercion.
    """
    abundance = []
    report = report or PreprocessReport()

    confidence_scores = {}

    for col in df.columns:
        if col == lipid_col:
            continue

        col_lower = str(col).lower().strip()
        
        # Blacklist check (case-insensitive)
        if col_lower in METADATA_BLACKLIST:
            report.removed_metadata_columns.append(col)
            continue

        # Numeric viability check
        numeric_series = pd.to_numeric(df[col], errors="coerce")
        valid_frac = numeric_series.notna().mean()
        if valid_frac < 0.20:
            report.dropped_nonnumeric_columns.append(col)
            continue

        # Compute confidence score for diagnostic purposes
        score = 0.0
        score += valid_frac * 0.4  # Up to 0.4 for being mostly numeric
        
        # Variance check
        valid_vals = numeric_series.dropna()
        if len(valid_vals) > 1 and valid_vals.std() > 0:
            score += 0.3  # 0.3 for having variance (not constant)
            
        # Keyword check - known metadata substrings that aren't exact blacklist matches
        suspicious_keywords = ["rt", "mz", "ontology", "formula", "comment", "spectrum", "adduct", "alignment", "ccs", "score", "%", "ratio"]
        if not any(kw in col_lower for kw in suspicious_keywords):
            score += 0.3  # 0.3 for not having suspicious substrings
            
        confidence_scores[col] = round(score, 2)
        abundance.append(col)

    report.column_confidence = confidence_scores
    report.detected_sample_columns = list(abundance)
    
    import logging
    logger = logging.getLogger(__name__)
    logger.info(f"Detected {len(abundance)} abundance columns. Max confidence: {max(confidence_scores.values()) if confidence_scores else 0}")
    
    return abundance


# ---------------------------------------------------------------------------
# Abundance validation
# ---------------------------------------------------------------------------

def validate_abundance_df(
    df: pd.DataFrame,
    abundance_cols: List[str],
    report: Optional[PreprocessReport] = None,
    preserve_nan: bool = False,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Coerce abundance columns to numeric, record missing/zero stats, drop invalid
    columns, and return cleaned df.

    Returns (df_clean, kept_cols).
    """
    report = report or PreprocessReport()
    df = df.copy()
    kept = []

    for col in abundance_cols:
        original = df[col].copy()
        df[col] = pd.to_numeric(df[col], errors="coerce")

        # Count coercion failures
        n_failed = int(original.notna().sum() - df[col].notna().sum())
        report.failed_numeric_coercions += n_failed

        n_rows = len(df)
        n_nan = int(df[col].isna().sum())
        n_zero = int((df[col] == 0).sum())
        if n_nan > 0 or n_zero > 0:
            report.missing_summary.append({
                "Column": col,
                "Missing (NaN)": n_nan,
                "% Missing": round((n_nan / n_rows) * 100, 1) if n_rows > 0 else 0.0,
                "Zero (0)": n_zero,
                "% Zero": round((n_zero / n_rows) * 100, 1) if n_rows > 0 else 0.0,
                "Total Rows": n_rows,
            })

        if not preserve_nan:
            df[col] = df[col].fillna(0)

        # Drop all-zero / all-empty columns
        if (df[col].fillna(0) == 0).all():
            report.dropped_allzero_columns.append(col)
            continue

        kept.append(col)

    # Detect exact-duplicate columns (same name after dedup, same values)
    seen_data = {}
    final_kept = []
    for col in kept:
        col_hash = pd.util.hash_pandas_object(df[col]).sum()
        if col_hash in seen_data and col in seen_data[col_hash]:
            report.dropped_duplicate_columns.append(col)
            continue
        seen_data.setdefault(col_hash, set()).add(col)
        final_kept.append(col)

    return df, final_kept


# ---------------------------------------------------------------------------
# Lipid name parsing — 4-tier regex cascade
# ---------------------------------------------------------------------------

# Pre-compiled patterns (most-specific first)
_RE_TIER1_CER = re.compile(
    r"^(?P<hg>[A-Za-z0-9_]+(?:Cer|HexCer|Hex2Cer|LacCer|ASG|AHexCer|Gb3))"
    r"\s*[\(\s]*[dteOP-]*"
    r"(?P<cl>\d+):(?P<us>\d+)",
    re.IGNORECASE,
)

_RE_TIER1_STD = re.compile(
    r"^(?P<hg>[A-Za-z]+)"                      # base class: LPC, PC, PE, SM …
    r"(?:\s+(?P<mod>[OP])(?=-|\s|\d)|\(\s*(?P<mod_p>[OP])-)?"  # optional O/P ether/plasmalogen modifier
    r"\s*[\(-]?\s*[dte]?"                        # optional separator / sphingoid prefix
    r"(?P<cl>\d+):(?P<us>\d+)",                 # chain:unsaturation
)

_RE_TIER2_LOOSE = re.compile(
    r"^(?P<hg>[A-Za-z]+).*?"
    r"(?P<cl>\d+):(?P<us>\d+)",
)

_RE_TIER3_HG_ONLY = re.compile(
    r"^(?P<hg>[A-Za-z][A-Za-z0-9_]*)",
)

_RE_CHAIN_GROUP = re.compile(
    r"(?P<chains>\d+:\d+(?:;[A-Za-z0-9]+)?(?:\s*[/_,]\s*(?:[A-Za-z]+-?)?\d+:\d+(?:;[A-Za-z0-9]+)?)*)"
)


def _sum_chain_group(name: str, start_idx: int) -> Tuple[int, int]:
    """Sum all acyl chain lengths and unsaturations in a chain specification starting at start_idx."""
    cm = _RE_CHAIN_GROUP.match(name, pos=start_idx)
    if not cm:
        return 0, 0
    pairs = re.findall(r"(\d+):(\d+)", cm.group("chains"))
    if not pairs:
        return 0, 0
    return sum(int(c) for c, _ in pairs), sum(int(u) for _, u in pairs)


def _normalise_head_group(hg: str) -> str:
    """
    Produce 'Head Group 2' — normalised lipid class.

    - Strip trailing digits (GD1 → GD)
    - Normalise HexCer variants
    - DO NOT strip O/P ether/plasmalogen suffixes — these are distinct classes
    """
    hg2 = hg.strip()
    # Do NOT strip " O" or " P" — LPC O and LPC are different lipid classes
    hg2 = re.sub(r"\d+$", "", hg2).strip()
    hg2 = hg2.replace("HexCer", "Hex_Cer")
    return hg2 if hg2 else "Unparsed"


def parse_lipid_name(name: str) -> dict:
    """
    Parse a lipid name string into head group, chain length, unsaturation.

    Uses a 4-tier regex cascade. Never returns None for any field.

    Returns
    -------
    dict with keys: head_group, head_group_2, chain_length, unsaturation,
                    unsaturation_2
    """
    name = str(name).strip()
    hg, cl, us = "Unparsed", 0, 0

    # Tier 1a: Ceramide / sphingolipid / glyco-lipid class names
    m = _RE_TIER1_CER.match(name)
    if m:
        hg = m.group("hg")
        cl, us = _sum_chain_group(name, m.start("cl"))
    else:
        # Tier 1b: Standard lipid  (PC 34:1, PE O-36:2, SM 42:2;O, PC 16:0_18:1)
        m = _RE_TIER1_STD.match(name)
        if m:
            base = m.group("hg")
            mod  = m.group("mod") or m.group("mod_p")  # "O", "P", or None
            hg   = f"{base} {mod}" if mod else base   # "LPC O", "PE P", or "LPC"
            cl, us = _sum_chain_group(name, m.start("cl"))
        else:
            # Tier 2: Loose — head-group anywhere + chain:unsat anywhere
            m = _RE_TIER2_LOOSE.match(name)
            if m:
                hg = m.group("hg")
                cl, us = _sum_chain_group(name, m.start("cl"))
            else:
                # Tier 3: Head-group only (no chain info)
                m = _RE_TIER3_HG_ONLY.match(name)
                if m:
                    hg = m.group("hg")
                # else: stays "Unparsed"

    hg2 = _normalise_head_group(hg)
    us2 = str(us) if us < 3 else ">=3"

    return {
        "head_group": hg,
        "head_group_2": hg2,
        "chain_length": cl,
        "unsaturation": us,
        "unsaturation_2": us2,
    }


# ---------------------------------------------------------------------------
# Metadata extraction (robust replacement for analysis.extract_metadata)
# ---------------------------------------------------------------------------

def extract_metadata_robust(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Parse the 'Sample Name' column using the robust lipid parser.

    Returns DataFrame with identical columns to the legacy extract_metadata():
        Sample Name | Head Group | Head Group 2 |
        Acyl Chain Length | Unsaturation | Unsaturation 2
    """
    if df_raw is None or df_raw.empty:
        return pd.DataFrame()

    names = df_raw["Sample Name"].tolist()
    records = []
    n_failed = 0

    for name in names:
        parsed = parse_lipid_name(name)
        if parsed["head_group"] == "Unparsed":
            n_failed += 1
        records.append({
            "Sample Name":      str(name).strip(),
            "Head Group":       parsed["head_group"],
            "Head Group 2":     parsed["head_group_2"],
            "Acyl Chain Length": parsed["chain_length"],
            "Unsaturation":     parsed["unsaturation"],
            "Unsaturation 2":   parsed["unsaturation_2"],
        })

    if n_failed:
        logger.info("Lipid parser: %d / %d names could not be fully parsed "
                     "(marked as 'Unparsed')", n_failed, len(names))

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Ontology / non-lipid filtering
# ---------------------------------------------------------------------------

def filter_non_lipids(
    df_raw: pd.DataFrame,
    df_meta: pd.DataFrame,
    ontology_series: Optional[pd.Series] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Remove non-lipid rows based on parsed head groups and optional ontology data.

    Parameters
    ----------
    ontology_series : optional Series aligned with df_meta index, containing
                      the ontology annotation from the original raw file.

    Returns
    -------
    (df_raw_filtered, df_meta_filtered, report_dict)
    where report_dict = {"removed_count": N, "removed_categories": [...]}
    """
    if df_raw.empty or df_meta.empty:
        return df_raw, df_meta, {"removed_count": 0, "removed_categories": []}

    mask = pd.Series(True, index=df_meta.index)

    # 1. Head-group deny-list check
    hg_lower = df_meta["Head Group"].str.lower().str.strip()
    for deny in NON_LIPID_DENYLIST:
        mask &= ~hg_lower.str.contains(deny, na=False)

    # 2. Ontology column check (if available)
    if ontology_series is not None and not ontology_series.empty:
        ont_lower = ontology_series.str.lower().str.strip()
        # Keep rows where ontology is NaN (unknown) or contains lipid-related terms
        lipid_terms = ["lipid", "sphingo", "glycero", "sterol", "fatty"]
        ont_is_lipid = ont_lower.isna()
        for term in lipid_terms:
            ont_is_lipid = ont_is_lipid | ont_lower.str.contains(term, na=False)
        mask &= ont_is_lipid

    removed_meta = df_meta[~mask]
    removed_cats = sorted(removed_meta["Head Group"].unique().tolist())
    removed_count = int((~mask).sum())

    keep_names = set(df_meta.loc[mask, "Sample Name"])
    df_raw_f = df_raw[df_raw["Sample Name"].isin(keep_names)].copy()
    df_meta_f = df_meta[mask].copy()

    return df_raw_f, df_meta_f, {
        "removed_count": removed_count,
        "removed_categories": removed_cats,
    }


# ---------------------------------------------------------------------------
# Heuristic cohort inference from sample column names
# ---------------------------------------------------------------------------

# Common instrument prefixes to strip
_INSTRUMENT_PREFIXES = re.compile(
    r"^(?:Neg|Pos)(?:MSMS(?:ALL)?|MS1|DDA)?[-_]",
    re.IGNORECASE,
)

# Trailing replicate suffixes:  _A, _B, -1, -2, -01, -02, -03
_REPLICATE_SUFFIX = re.compile(
    r"[-_]\s*(?:[A-Za-z]|\d{1,3})\s*$"
)


def heuristic_cohort_from_name(col_name: str) -> Tuple[str, str]:
    """
    Infer (mutation/cohort, replicate) from a sample column name.

    Strips:
      1. Known instrument prefixes (NegMSMSALL-, PosMSMSALL-, etc.)
      2. Trailing replicate suffixes (_A, _B, -1, -2, -01, etc.)

    Returns
    -------
    (mutation: str, replicate: str)
    """
    s = str(col_name).strip()

    # Strip deduplication suffix (.1, .2) added by pandas/our dedup
    base = re.sub(r"\.\d+$", "", s)

    # Strip instrument prefix
    base = _INSTRUMENT_PREFIXES.sub("", base)

    # Extract replicate suffix
    m = _REPLICATE_SUFFIX.search(base)
    if m:
        replicate = m.group(0).lstrip("-_").strip()
        mutation = base[:m.start()].strip()
    else:
        mutation = base
        replicate = "1"

    # If mutation is empty after stripping, use the full name
    if not mutation:
        mutation = base if base else s
        replicate = "1"

    return mutation, replicate


# ---------------------------------------------------------------------------
# Cohort Suggestion (Replaces silent inference with explicit mapping)
# ---------------------------------------------------------------------------

def suggest_cohort_mapping(sample_columns: List[str]) -> Tuple[pd.DataFrame, float]:
    """
    Intelligently infer cohort groups and replicates from sample column names.
    Follows conservative "under-grouping is safer" rule.
    
    Returns
    -------
    mapping_df : pd.DataFrame
        Columns: ["Include", "Sample", "Cohort", "Replicate"]
    confidence : float
        Overall confidence score (0.0 to 1.0)
    """
    if not sample_columns:
        return pd.DataFrame(columns=["Include", "Sample", "Cohort", "Replicate"]), 0.0

    records = []
    
    # Pass 1: Try strict suffix stripping for replicate detection
    # Looks for clearly separated numbers at the end (1-3 digits): -1, _2, rep3
    strict_rep_pattern = re.compile(r"[-_ ](?:rep)?\s*(\d{1,3})$", re.IGNORECASE)
    
    groups = {}
    for col in sample_columns:
        # Strip instrument prefixes first to find the real base name
        base_col = _INSTRUMENT_PREFIXES.sub("", col)
        
        m = strict_rep_pattern.search(base_col)
        if m:
            cohort_name = base_col[:m.start()].strip()
            rep_num = m.group(1)
            # Avoid making empty cohorts
            if not cohort_name:
                cohort_name = base_col
                rep_num = "1"
        else:
            cohort_name = base_col
            rep_num = "1"
            
        groups.setdefault(cohort_name, []).append((col, rep_num))

    # Review groups. If a group only has 1 item, it's a singleton.
    # If a group has multiple items, verify they have distinct replicates.
    final_records = []
    replicate_groups_count = 0
    singleton_count = 0
    total_samples = len(sample_columns)
    
    for cohort, members in groups.items():
        if len(members) > 1:
            # We have potential replicates
            rep_nums = [m[1] for m in members]
            # Are the replicates unique?
            if len(set(rep_nums)) == len(rep_nums):
                # Good replicate group
                replicate_groups_count += 1
                for col, rep in members:
                    final_records.append({
                        "Include": True,
                        "Sample": col,
                        "Cohort": cohort,
                        "Replicate": rep
                    })
            else:
                # Replicate numbers clash. This means our splitting was likely wrong.
                # E.g. "LN-1", "LN-1" (shouldn't happen with unique cols, but just in case)
                # Fall back to sequential replicates
                replicate_groups_count += 1
                for i, (col, _) in enumerate(members):
                    final_records.append({
                        "Include": True,
                        "Sample": col,
                        "Cohort": cohort,
                        "Replicate": str(i + 1)
                    })
        else:
            # Singleton. Don't aggressively merge it with something else.
            singleton_count += 1
            col, rep = members[0]
            final_records.append({
                "Include": True,
                "Sample": col,
                "Cohort": cohort,
                "Replicate": "1"
            })

    # Calculate Confidence
    # High confidence: Most samples belong to groups with >1 replicate
    grouped_samples = total_samples - singleton_count
    
    if total_samples == 0:
        confidence = 0.0
    elif grouped_samples == total_samples and replicate_groups_count > 0:
        confidence = 0.9  # Perfect grouping
    elif grouped_samples > total_samples * 0.5:
        confidence = 0.6  # Mostly grouped
    elif grouped_samples > 0:
        confidence = 0.3  # Barely grouped
    else:
        confidence = 0.1  # All singletons
        
    logger.info(f"Cohort inference: {total_samples} samples, {replicate_groups_count} groups, {singleton_count} singletons. Confidence: {confidence}")
        
    df_mapping = pd.DataFrame(final_records, columns=["Include", "Sample", "Cohort", "Replicate"])
    
    # Sort to match original column order
    col_order = {c: i for i, c in enumerate(sample_columns)}
    df_mapping["_order"] = df_mapping["Sample"].map(col_order)
    df_mapping = df_mapping.sort_values("_order").drop(columns=["_order"]).reset_index(drop=True)
    
    return df_mapping, confidence


def coerce_bool_series(series: pd.Series) -> pd.Series:
    """
    Robustly convert a pandas Series containing mixed boolean/string/integer 
    representations of truthy/falsy values into a strict boolean Series.
    Used for safe DataGrid/DataTable roundtrip coercion.
    """
    if series.dtype == bool:
        return series
        
    # Convert to lowercase strings and strip whitespace
    s_str = series.astype(str).str.lower().str.strip()
    
    truthy_vals = {"true", "1", "t", "yes", "y", "1.0"}
    
    return s_str.isin(truthy_vals)


# ---------------------------------------------------------------------------
# Multi-level aggregation
# ---------------------------------------------------------------------------

def aggregate_by_hierarchy(
    df_p: pd.DataFrame,
    df_exps: pd.DataFrame,
    levels: Sequence[str] = ("Mutation",),
    method: str = "mean",
) -> pd.DataFrame:
    """
    Aggregate per-experiment data across specified hierarchy levels.

    When called with levels=["Mutation"] this produces identical output to
    the legacy aggregate_by_cohort().

    Parameters
    ----------
    df_p     : DataFrame with 'Sample Name' col + one col per experiment
               (columns may be repeated mutation names = technical replicates)
    df_exps  : DataFrame from extract_experiments()
    levels   : Sequence of column names in df_exps to group by
    method   : 'mean' | 'median' | 'sum'

    Returns
    -------
    df_agg : DataFrame  index='Sample Name', cols=unique group labels
    """
    if df_p.empty:
        return pd.DataFrame()

    # For the standard single-level case (most common), use the
    # proven aggregation logic from the legacy pipeline.
    if len(levels) == 1 and levels[0] == "Mutation":
        mutations = df_exps["Mutation"].unique().tolist()
        agg = {}
        for mtn in mutations:
            sub = df_p.loc[:, df_p.columns == mtn]
            if sub.empty:
                continue
            if method == "median":
                agg[mtn] = sub.median(axis=1)
            elif method == "sum":
                agg[mtn] = sub.sum(axis=1, min_count=1)
            else:
                agg[mtn] = sub.mean(axis=1)

        df_agg = pd.DataFrame(agg)
        df_agg.index = df_p["Sample Name"].values
        df_agg.index.name = "Sample Name"
        return df_agg

    # Multi-level aggregation (future use)
    # Build mapping: experiment → group label (concatenated hierarchy)
    group_cols = [l for l in levels if l in df_exps.columns]
    if not group_cols:
        group_cols = ["Mutation"]

    exp_to_group = {}
    for _, row in df_exps.iterrows():
        label = " | ".join(str(row.get(g, "")) for g in group_cols)
        exp_to_group[row["Exp"]] = label

    groups = sorted(set(exp_to_group.values()))
    agg = {}
    for grp in groups:
        member_exps = [e for e, g in exp_to_group.items() if g == grp]
        member_cols = [c for c in df_p.columns
                       if c != "Sample Name" and c in member_exps]
        if not member_cols:
            continue
        sub = df_p[member_cols]
        if method == "median":
            agg[grp] = sub.median(axis=1)
        elif method == "sum":
            agg[grp] = sub.sum(axis=1)
        else:
            agg[grp] = sub.mean(axis=1)

    df_agg = pd.DataFrame(agg)
    df_agg.index = df_p["Sample Name"].values
    df_agg.index.name = "Sample Name"
    return df_agg


def compute_missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize missing (NaN) and zero (0) counts per sample column."""
    if df is None or df.empty:
        return pd.DataFrame()
    num_cols = [c for c in df.columns if c != "Sample Name"]
    n_rows = len(df)
    rows = []
    for col in num_cols:
        s = pd.to_numeric(df[col], errors="coerce")
        n_nan = int(s.isna().sum())
        n_zero = int((s == 0).sum())
        if n_nan > 0 or n_zero > 0:
            rows.append({
                "Column": col,
                "Missing (NaN)": n_nan,
                "% Missing": round((n_nan / n_rows) * 100, 1) if n_rows > 0 else 0.0,
                "Zero (0)": n_zero,
                "% Zero": round((n_zero / n_rows) * 100, 1) if n_rows > 0 else 0.0,
                "Total Rows": n_rows,
            })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(
        ["Missing (NaN)", "Zero (0)"], ascending=False
    ).reset_index(drop=True)


def handle_missing_values(
    df_raw: pd.DataFrame,
    df_exps: Optional[pd.DataFrame] = None,
    mode: str = "smart_b",
    treat_zero_as_missing: bool = False,
    max_missing_frac: float = 0.50,
) -> Tuple[pd.DataFrame, dict]:
    """
    Handle missing (NaN) and optionally zero (0) values in df_raw.

    Modes:
      - 'smart_b'     : Group-aware filter (keep lipids present in >= (1 - max_missing_frac)
                        of samples in at least one cohort) + Half-Minimum imputation.
      - 'option_a'    : Keep missing values as NaN so cohort averages & stats ignore them.
      - 'legacy_zero' : Replace missing values with 0.

    Returns (df_processed, summary_dict).
    """
    if df_raw is None or df_raw.empty:
        return df_raw, {"dropped_rows": 0, "imputed_cells": 0, "fill_value": 0.0}

    df = df_raw.copy()
    num_cols = [c for c in df.columns if c != "Sample Name"]
    if not num_cols:
        return df, {"dropped_rows": 0, "imputed_cells": 0, "fill_value": 0.0}

    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    if treat_zero_as_missing:
        df[num_cols] = df[num_cols].replace(0, np.nan)

    n_missing_before = int(df[num_cols].isna().sum().sum())

    if mode == "legacy_zero":
        df[num_cols] = df[num_cols].fillna(0.0)
        return df, {
            "dropped_rows": 0,
            "imputed_cells": n_missing_before,
            "fill_value": 0.0,
        }

    if mode == "option_a":
        return df, {
            "dropped_rows": 0,
            "imputed_cells": 0,
            "remaining_nan": n_missing_before,
            "fill_value": None,
        }

    # --- Smart Option B: group-aware prevalence filter + half-minimum fill ---
    min_present_frac = 1.0 - max_missing_frac
    dropped_rows = 0

    cohort_groups: Dict[str, List[str]] = {}
    if df_exps is not None and not df_exps.empty and "Exp" in df_exps.columns and "Mutation" in df_exps.columns:
        for _, row in df_exps.iterrows():
            exp_name = row["Exp"]
            mut_name = row["Mutation"]
            if exp_name in num_cols:
                cohort_groups.setdefault(str(mut_name), []).append(exp_name)

    if cohort_groups:
        keep_mask = pd.Series(False, index=df.index)
        for cols_in_cohort in cohort_groups.values():
            present_frac = df[cols_in_cohort].notna().mean(axis=1)
            keep_mask = keep_mask | (present_frac >= min_present_frac)
    else:
        keep_mask = df[num_cols].notna().mean(axis=1) >= min_present_frac

    if keep_mask.any():
        dropped_rows = int((~keep_mask).sum())
        df = df.loc[keep_mask].copy()

    # Half-minimum positive value across the dataset
    vals = df[num_cols].values.astype(float)
    pos_vals = vals[np.isfinite(vals) & (vals > 0)]
    min_pos = float(pos_vals.min()) if pos_vals.size > 0 else 1.0
    fill_val = 0.5 * min_pos

    imputed_cells = int(df[num_cols].isna().sum().sum())
    df[num_cols] = df[num_cols].fillna(fill_val)

    return df, {
        "dropped_rows": dropped_rows,
        "imputed_cells": imputed_cells,
        "fill_value": fill_val,
    }


# ---------------------------------------------------------------------------
# Central preprocessing function
# ---------------------------------------------------------------------------

def preprocess_raw_metabolomics_export(
    file_infos,
    *,
    sheet_name: Union[int, str] = 0,
    idx_col: Optional[str] = None,
    num_idx: int = 0,
    skip_rows: int = 0,
    preserve_nan: bool = False,
) -> Tuple[pd.DataFrame, PreprocessReport]:
    """
    Load raw CSV/XLS/XLSX exports, auto-detect columns, strip metadata,
    validate abundance data.

    Returns
    -------
    (df_clean, report) where df_clean has:
        columns = ["Sample Name", <abundance columns only>]
        all abundance columns are numeric (float64), NaN filled with 0.
    """
    # Lazy import to avoid circular dependency
    try:
        from app.analysis import load_file_any_format, deduplicate_columns
    except ImportError:
        from analysis import load_file_any_format, deduplicate_columns

    report = PreprocessReport()

    dfs = []
    import os
    for fi in file_infos:
        path = fi["datapath"] if isinstance(fi, dict) else fi
        fname = (
            os.path.basename(str(fi.get("name") or path))
            if isinstance(fi, dict)
            else os.path.basename(str(path))
        )
        try:
            df = load_file_any_format(path, skip_rows=skip_rows,
                                       sheet_name=sheet_name)
        except Exception as e:
            report.add_warning(f"Failed to read file {fname}: {type(e).__name__}")
            continue

        if df.empty:
            report.add_warning(f"File {fname} produced an empty DataFrame")
            continue

        # --- Detect lipid ID column ---
        lipid_col = detect_lipid_id_column(df, user_hint=idx_col)
        report.detected_lipid_column = lipid_col

        # --- Drop leading metadata columns (num_idx) ---
        if num_idx > 0:
            cols_to_drop = list(df.columns[:num_idx])
            # Preserve the lipid column even if it's in the drop range
            if lipid_col in cols_to_drop:
                cols_to_drop.remove(lipid_col)
            dropped_meta = [c for c in cols_to_drop]
            report.removed_metadata_columns.extend(dropped_meta)
            df = df.drop(columns=cols_to_drop, errors="ignore")

        # --- Auto-detect abundance vs metadata columns ---
        abundance_cols = detect_abundance_columns(df, lipid_col, report)

        # --- Rename lipid column → "Sample Name" ---
        df = df.rename(columns={lipid_col: "Sample Name"})

        # --- Keep only Sample Name + abundance columns ---
        keep_cols = ["Sample Name"] + abundance_cols
        keep_cols = [c for c in keep_cols if c in df.columns]
        df = df[keep_cols]

        dfs.append(df)

    if not dfs:
        report.add_warning("No valid data files could be loaded")
        return pd.DataFrame(), report

    # Combine files
    combined = pd.concat(dfs, axis=0, ignore_index=True)

    # Deduplicate column names (preserves the intentional duplicate behavior)
    combined.columns = deduplicate_columns(list(combined.columns))

    # Validate and coerce abundance columns
    abundance_cols = [c for c in combined.columns if c != "Sample Name"]
    combined, kept_cols = validate_abundance_df(
        combined, abundance_cols, report, preserve_nan=preserve_nan
    )

    # Final output: Sample Name + validated abundance columns only
    result = combined[["Sample Name"] + kept_cols].copy()

    # --- Consolidate duplicate lipid species (sum abundances) ---
    n_before = len(result)
    num_cols = [c for c in result.columns if c != "Sample Name"]
    if preserve_nan:
        result = result.groupby("Sample Name", as_index=False)[num_cols].sum(min_count=1)
    else:
        result = result.groupby("Sample Name", as_index=False)[num_cols].sum()
    n_collapsed = n_before - len(result)
    if n_collapsed > 0:
        report.duplicates_collapsed = n_collapsed

    return result, report
