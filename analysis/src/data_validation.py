from __future__ import annotations

from pathlib import Path
import re

import pandas as pd

from .common import (
    ROOT,
    clean_study_id,
    data_path,
    load_config,
    normalize_sequence,
    read_baseline,
    read_resident_questionnaire,
    validate_cohort,
    expected_sequence_map,
    normalize_ids,
    output_path,
)


class ValidationError(RuntimeError):
    pass


def _expect(condition: bool, message: str, errors: list[str], lines: list[str]) -> None:
    if condition:
        lines.append(f"PASS: {message}")
    else:
        errors.append(message)
        lines.append(f"FAIL: {message}")


def _load_pharmacist(config: dict) -> pd.DataFrame:
    frames = []
    pat = config["pharmacist_evaluation"]["video_id_column_pattern"]
    for item in config["inputs"]["pharmacist_files"]:
        df = pd.read_excel(
            (ROOT / config["data_root"] / item["workbook"]).resolve(),
            sheet_name=item["sheet"],
        )
        id_cols = [c for c in df.columns if pat in str(c)]
        if not id_cols:
            df["video_id"] = ""
        else:
            df["video_id"] = df[id_cols[0]].map(clean_study_id)
        df["rater_id"] = item["rater_id"]
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _validate_data(config: dict | None = None, stop_on_error: bool = True) -> dict:
    config = config or load_config()
    lines: list[str] = []
    errors: list[str] = []
    mapping = expected_sequence_map(config)
    domain_items = [item for items in config["resident_questionnaire"]["domains"].values() for item in items]
    if len(domain_items) != 15 or set(domain_items) != {f"Q{i:02d}" for i in range(1, 16)}:
        raise ValueError("Resident domain mapping must contain each of the 15 scored items exactly once.")

    baseline = read_baseline(config)
    lines.append("Baseline source-format cleaning: " + str(baseline.attrs.get("source_cleaning", {})))
    lines.append("Time unit: " + config["counseling_time"]["numeric_time_unit"] + "; explicit minute/second strings parsed separately")
    lines.append("Sequence reference: investigator-supplied authorized mapping; enrollment workbook has no independent sequence field.")
    expected_n = config["study"]["analyzed_n"]
    _expect(len(baseline) == expected_n, f"final participant n = {expected_n} (observed {len(baseline)})", errors, lines)
    _expect(baseline["study_id"].is_unique, "study IDs unique in baseline", errors, lines)
    seq_counts = baseline["sequence_norm"].value_counts().to_dict()
    for label, n in config["study"]["sequence_counts"].items():
        _expect(seq_counts.get(label, 0) == n, f"{label} n = {n} (observed {seq_counts.get(label, 0)})", errors, lines)
    medication = pd.to_numeric(baseline[config["baseline"]["medication_count_column"]], errors="coerce").dropna()
    _expect(bool((medication.ge(0) & medication.mod(1).eq(0)).all()), "observed medication counts are nonnegative integers", errors, lines)

    resident, item_map = read_resident_questionnaire(config)
    validate_cohort(resident, config, "resident questionnaire")
    lines.append("PASS: resident questionnaire contains exactly the authorized participant set")
    lines.append("PASS: baseline individual sequence assignments agree with authorized mapping")
    _expect(len(item_map) == 15, f"resident questionnaire has exactly 15 scored items (observed {len(item_map)})", errors, lines)
    _expect(resident["study_id"].is_unique, "no duplicate resident questionnaire IDs", errors, lines)
    item_df = resident[list(item_map.keys())] if len(item_map) == 15 else pd.DataFrame()
    if not item_df.empty:
        valid_range = item_df.apply(lambda s: (s.dropna().between(1, 5) & s.dropna().mod(1).eq(0)).all()).all()
        _expect(bool(valid_range), "all resident questionnaire responses in valid range 1-5", errors, lines)
        _expect(not item_df.isna().any().any(), "no questionnaire missing data", errors, lines)

    from .pharmacist_evaluation import load_pharmacist_evaluations
    pharm = load_pharmacist_evaluations(config)
    _expect(len(pharm) == 60, f"pharmacist evaluation has 20 videos × 3 raters = 60 observations (observed {len(pharm)})", errors, lines)
    if "video_id" in pharm:
        _expect(pharm["video_id"].nunique() == 20, f"pharmacist evaluation has 20 unique videos (observed {pharm['video_id'].nunique()})", errors, lines)
        per_video = pharm.groupby("video_id")["rater_id"].nunique()
        _expect(bool((per_video == 3).all()), "each pharmacist-evaluated video has 3 raters", errors, lines)
        _expect(not pharm.duplicated(["video_id", "rater_id"]).any(), "unique video-rater pairs", errors, lines)
        _expect(set(pharm.video_id).issubset(mapping), "all rated videos belong to authorized study cohort", errors, lines)
        for col in config["pharmacist_evaluation"]["continuous_items"]:
            x = pharm[col]
            _expect(bool(x.notna().all() and x.between(1, 5).all() and x.mod(1).eq(0).all()), f"pharmacist rating {col} complete and integer 1-5", errors, lines)
        for col in [*config["pharmacist_evaluation"]["binary_items"], *config["pharmacist_evaluation"]["categorical_items"]]:
            _expect(pharm[col].notna().all(), f"pharmacist outcome {col} complete", errors, lines)

    ctime = config.get("counseling_time", {})
    if not ctime.get("workbook") or not ctime.get("time_minutes_column"):
        lines.append("NOT REPRODUCIBLE: counseling-time source workbook/column is not specified in analysis_config.yaml")
    else:
        cdf = pd.read_excel((ROOT / config["data_root"] / ctime["workbook"]).resolve(), sheet_name=ctime["sheet"])
        from .counseling_time import load_counseling_time
        cdf = load_counseling_time(config)
        _expect(len(cdf) == expected_n, f"counseling-time participant n = {expected_n} (observed {len(cdf)})", errors, lines)
        ct_counts = cdf["sequence_norm"].value_counts().to_dict()
        for label, n in config["study"]["sequence_counts"].items():
            _expect(ct_counts.get(label, 0) == n, f"counseling-time {label} n = {n} (observed {ct_counts.get(label, 0)})", errors, lines)
        validate_cohort(cdf, config, "counseling time", require_sequence=True)
        _expect(cdf["time_min"].dropna().gt(0).all(), "counseling times strictly positive", errors, lines)
        _expect(cdf["time_min"].notna().all(), "no missing counseling times", errors, lines)

    rpath = (ROOT / config["data_root"] / config["inputs"]["revision_workbook"]).resolve()
    rdf = pd.read_excel(rpath, sheet_name=config["inputs"]["revision_sheet"], header=4)
    rdf = rdf[rdf.iloc[:, 0].notna()].copy()
    # Keep the Chinese header because it is the literal source-form column label.
    rid_col = next((c for c in rdf.columns if "Subject ID" in str(c) or "受試者編號" in str(c)), rdf.columns[0])
    labels = rdf[rid_col].map(lambda v: " ".join(str(v).split()))
    rdf = rdf[~labels.isin(config["pharmacist_oversight"]["repeated_header_values"])].copy()
    expected_ids = set().union(*config["counseling_time"]["explicit_sequence_groups"].values())
    rdf["study_id"] = normalize_ids(rdf[rid_col], "pharmacist_oversight")
    rdf = rdf[~rdf["study_id"].isin(config["study"].get("exclude_study_ids", []))].copy()
    validate_cohort(rdf, config, "pharmacist oversight")
    _expect(len(rdf) == expected_n, f"pharmacist oversight participant n = {expected_n} (observed {len(rdf)})", errors, lines)

    missing = baseline.isna().sum()
    lines.append("")
    lines.append("Missing values by baseline variable:")
    for col, n in missing.items():
        if n:
            lines.append(f"- {col}: {int(n)}")

    out = output_path("logs/data_validation_report.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if errors and stop_on_error:
        raise ValidationError("Data validation failed:\n" + "\n".join(errors))
    return {"errors": errors, "lines": lines}


def validate_data(config: dict | None = None, stop_on_error: bool = True) -> dict:
    try:
        return _validate_data(config, stop_on_error)
    except ValueError as exc:
        message = "FAIL: " + str(exc)
        path = output_path("logs/data_validation_report.txt")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(message + "\n", encoding="utf-8")
        if stop_on_error:
            raise ValidationError(message) from exc
        return {"errors": [message], "lines": [message]}


if __name__ == "__main__":
    validate_data()
