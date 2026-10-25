from __future__ import annotations

import pandas as pd
import numpy as np
from .common import ROOT, clean_study_id, load_config, yes_no_to_bool, validate_cohort, normalize_ids, output_path


def validate_cycles(values):
    cycles = pd.to_numeric(values, errors="raise")
    if cycles.isna().any() or not np.isfinite(cycles).all() or not ((cycles >= 1) & cycles.mod(1).eq(0)).all():
        raise ValueError("Review cycles must be finite positive integers.")
    return cycles


def content_log_available(log, fields):
    if any(field not in log.columns for field in fields):
        raise ValueError("Required content-log column missing.")
    return log[fields].apply(lambda x: x.astype("string").str.strip().fillna("").ne("")).all(axis=1)


def classify_strict_corrections(log, category_column, detail_column, category_map):
    """Identify strict factual or clinical corrections using explicit categories and before-after records."""
    required = {category_column, detail_column}
    if not required.issubset(log.columns):
        raise ValueError("Strict-correction category/detail column missing.")
    categories = log[category_column].astype("string").str.strip()
    details = log[detail_column].astype("string").str.strip().fillna("")
    unknown = set(categories.dropna()) - set(category_map)
    if categories.isna().any() or unknown:
        raise ValueError(f"Unknown strict-correction category: {sorted(unknown)}")
    strict = categories.map(category_map).astype(bool)
    has_before_after = details.str.contains("→", regex=False) | details.str.contains("->", regex=False)
    if (strict & ~has_before_after).any():
        raise ValueError("A strict correction lacks a recorded before/after trace.")
    return strict


def analyze_pharmacist_oversight(config: dict | None = None) -> pd.DataFrame:
    config = config or load_config()
    path = (ROOT / config["data_root"] / config["inputs"]["revision_workbook"]).resolve()
    df = pd.read_excel(path, sheet_name=config["inputs"]["revision_sheet"], header=4)
    df.columns = [" ".join(str(c).split()) for c in df.columns]
    id_col = next(c for c in df.columns if "Subject ID" in c)
    expected_ids = set().union(*config["counseling_time"]["explicit_sequence_groups"].values())
    ocfg = config["pharmacist_oversight"]
    labels = df[id_col].map(lambda v: " ".join(str(v).split()))
    df = df[df[id_col].notna() & ~labels.isin(ocfg["repeated_header_values"])].copy()
    df["study_id"] = normalize_ids(df[id_col], "pharmacist_oversight")
    df = df[~df.study_id.isin(config["study"].get("exclude_study_ids", []))].copy()
    validate_cohort(df, config, "pharmacist oversight")
    if len(df) != config["study"]["analyzed_n"] or not df.study_id.is_unique:
        raise ValueError("Oversight must contain one record per analyzed participant.")

    def flag(column):
        result = df[column].map(yes_no_to_bool)
        if result.isna().any():
            raise ValueError(f"Missing or invalid oversight flag: {column}")
        return result.astype(bool)

    revised = flag("Revised?")
    rows = []

    def add(name, mask, eligible, definition):
        denominator = int(eligible.sum())
        count = int((mask & eligible).sum())
        rows.append({"measure": name, "denominator": denominator, "count": count,
                     "percent": 100 * count / denominator, "definition": definition,
                     "source": config["inputs"]["revision_sheet"]})

    all_rows = pd.Series(True, index=df.index)
    add("revision_required", revised, all_rows, "Recorded pharmacist revision flag")
    add("approved_unchanged", ~revised, all_rows, "Recorded no-revision flag")
    validate_cycles(df["Cycles"])
    cycles = validate_cycles(df.loc[revised, "Cycles"])
    rows.append({"measure": "review_cycles_among_revised_median", "denominator": len(cycles),
                 "value": cycles.median(), "q1": cycles.quantile(.25), "q3": cycles.quantile(.75),
                 "definition": "Recorded cycles; linear-interpolated quartiles"})
    for key in ["Medication Changed", "Reminder Changed", "Safety Wording Changed", "Factual Correction", "Image Changed", "Regenerated"]:
        mask = flag(key)
        if (mask & ~revised).any():
            raise ValueError(f"Modification flag on unchanged draft: {key}")
        label = "Factual Correction (raw tracking flag)" if key == "Factual Correction" else key
        definition = "Broad recorded tracking flag; reconciled against detailed log for strict corrections." if key == "Factual Correction" else "Recorded process-level flag; overlapping categories."
        add(label, mask, revised, definition)
    add("Final Approved", flag("Final Approved"), all_rows, "Recorded workflow authorization; not proof of delivery or perfect accuracy")
    log = pd.read_excel(path, sheet_name=ocfg["content_log_sheet"], header=4)
    log.columns = [" ".join(str(c).split()) for c in log.columns]
    log_id = ocfg["content_log_id_column"]
    labels = log[log_id].map(lambda v: " ".join(str(v).split()))
    log = log[log[log_id].notna() & ~labels.isin(ocfg["content_log_repeated_header_values"])].copy()
    log["study_id"] = normalize_ids(log[log_id], "content_modification_log")
    if not log.study_id.isin(df.loc[revised, "study_id"]).all():
        raise ValueError("Content-log record does not belong to a revised study draft.")
    log = log[log.study_id.isin(df.loc[revised, "study_id"])].copy()
    if not log.study_id.is_unique:
        raise ValueError("Duplicate participant in content modification log.")
    documented = content_log_available(log, ocfg["content_log_fields"])
    if not documented.all():
        raise ValueError("A content-log row is incomplete and cannot be classified.")
    rows.append({"measure": "content_modification_records_available", "denominator": int(revised.sum()),
                 "count": int(documented.sum()), "percent": 100 * documented.sum() / revised.sum(),
                 "source": "Content Modification Log", "definition": "Both content-log fields nonempty; not a verified complete pharmacist audit trail"})

    factual_flag_ids = set(df.loc[revised & flag("Factual Correction"), "study_id"])
    if factual_flag_ids != set(log.study_id):
        raise ValueError("Factual-correction flags and detailed-log case set do not match.")
    strict = classify_strict_corrections(
        log,
        ocfg["content_log_category_column"],
        ocfg["content_log_fields"][0],
        ocfg["strict_correction_category_map"],
    )
    strict_ids = set(log.loc[strict, "study_id"])
    strict_mask = df.study_id.isin(strict_ids)
    add(
        "strict_factual_or_clinical_correction",
        strict_mask,
        revised,
        "Detailed-log categories mapped as factual/clinical correction with a before/after trace; excludes pure medication-selection revisions.",
    )
    out = pd.DataFrame(rows)
    out.to_csv(output_path("tables/table2_pharmacist_oversight.csv"), index=False)
    return out
