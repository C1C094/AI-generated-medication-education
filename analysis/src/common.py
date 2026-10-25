from __future__ import annotations

from pathlib import Path
import hashlib
import json
import platform
import re
import subprocess
import sys
from numbers import Real
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "outputs"


def output_path(relative: str) -> Path:
    return OUTPUT_ROOT / relative


def set_output_root(path: Path) -> None:
    global OUTPUT_ROOT
    OUTPUT_ROOT = path


def load_config(path: Path | None = None) -> dict:
    path = path or ROOT / "analysis_config.yaml"
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def data_path(config: dict, key: str) -> Path:
    return (ROOT / config["data_root"] / config["inputs"][key]).resolve()


def ensure_outputs() -> None:
    for sub in [
        "outputs/tables",
        "outputs/figures",
        "outputs/logs",
        "outputs/manuscript_numbers",
    ]:
        output_path(sub.removeprefix("outputs/")).mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_input_hashes(config: dict) -> pd.DataFrame:
    rows = []
    keys = [
        "baseline_workbook",
        "resident_questionnaire_workbook",
        "revision_workbook",
        "enrollment_workbook",
    ]
    for key in keys:
        p = data_path(config, key)
        if p.exists():
            rows.append({"dataset": key, "path": str(p), "sha256": sha256_file(p)})
    for item in config["inputs"].get("pharmacist_files", []):
        p = (ROOT / config["data_root"] / item["workbook"]).resolve()
        if p.exists():
            rows.append({"dataset": f"pharmacist_{item['rater_id']}", "path": str(p), "sha256": sha256_file(p)})
    config_bytes = yaml.safe_dump(config, sort_keys=True, allow_unicode=True).encode("utf-8")
    rows.append({"dataset": "analysis_configuration_including_corrections", "path": "in-memory canonical YAML", "sha256": hashlib.sha256(config_bytes).hexdigest()})
    df = pd.DataFrame(rows)
    df.to_csv(output_path("logs/input_hashes.csv"), index=False)
    return df


def write_environment_log(config: dict) -> None:
    packages = ["pandas", "numpy", "scipy", "statsmodels", "openpyxl", "yaml", "pytest"]
    versions = {}
    for pkg in packages:
        try:
            mod = __import__(pkg)
            versions[pkg] = getattr(mod, "__version__", "unknown")
        except Exception:
            versions[pkg] = "not installed"
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        commit = "not available"
    payload = {
        "analysis_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": versions,
        "git_commit": commit,
    }
    output_path("logs/analysis_environment.txt").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def clean_study_id(value, allowed_prefixes=()) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, bool):
        raise ValueError("Boolean is not a participant identifier.")
    if isinstance(value, Real):
        if not np.isfinite(value) or float(value) != int(value) or not 1 <= value <= 999:
            raise ValueError("Participant numeric ID must be an integer between 1 and 999.")
        return str(int(value)).zfill(3)
    text = str(value).strip()
    for prefix in allowed_prefixes:
        if text.startswith(prefix):
            text = text[len(prefix):]
            break
    if not re.fullmatch(r"[0-9]{1,3}", text) or int(text) == 0:
        raise ValueError("Participant ID has an unapproved source format.")
    return text.zfill(3)


def normalize_ids(values: pd.Series, dataset: str, allowed_prefixes=()) -> pd.Series:
    canonical = values.map(lambda v: clean_study_id(v, allowed_prefixes))
    # Do not write person-level identifiers or normalization crosswalks.
    return canonical


def normalize_sequence(value: str, config: dict) -> str:
    text = str(value or "").strip()
    mapping = config["study"]["sequence_labels"]
    for raw, label in mapping.items():
        if raw in text or label in text:
            return label
    # Preserve the original Chinese sequence labels for matching the source workbook.
    if "A" == text or "先衛教" in text or "Counseling" in text:
        return "Counseling-first"
    if "B" == text or "先影片" in text or "Video" in text:
        return "Video-first"
    return text


def yes_no_to_bool(value):
    if pd.isna(value):
        return np.nan
    text = str(value).strip().lower()
    # Preserve the original Chinese yes/no options accepted from source forms.
    if text in {"yes", "y", "是", "true", "1"}:
        return True
    if text in {"no", "n", "否", "false", "0"}:
        return False
    return np.nan


def mean_sd(series: pd.Series) -> str:
    x = pd.to_numeric(series, errors="coerce").dropna()
    if x.empty:
        return ""
    return f"{x.mean():.2f} ({x.std(ddof=1):.2f})"


def median_iqr(series: pd.Series) -> str:
    x = pd.to_numeric(series, errors="coerce").dropna()
    if x.empty:
        return ""
    return f"{x.median():.1f} ({x.quantile(0.25):.1f}–{x.quantile(0.75):.1f})"


def n_pct(mask: pd.Series, denom: int | None = None) -> str:
    valid = mask.dropna()
    n = int(valid.sum())
    d = int(denom if denom is not None else valid.shape[0])
    if d == 0:
        return ""
    return f"{n} ({100*n/d:.1f}%)"


def ci_mean(series: pd.Series) -> tuple[float, float]:
    from scipy import stats

    x = pd.to_numeric(series, errors="coerce").dropna()
    if len(x) < 2:
        return (np.nan, np.nan)
    se = x.std(ddof=1) / np.sqrt(len(x))
    delta = stats.t.ppf(0.975, len(x) - 1) * se
    return (x.mean() - delta, x.mean() + delta)


def cronbach_alpha(df: pd.DataFrame) -> float:
    items = df.apply(pd.to_numeric, errors="coerce").dropna()
    k = items.shape[1]
    if k < 2 or items.shape[0] < 2:
        return np.nan
    item_vars = items.var(axis=0, ddof=1)
    total_var = items.sum(axis=1).var(ddof=1)
    if total_var == 0:
        return np.nan
    return float(k / (k - 1) * (1 - item_vars.sum() / total_var))


def read_baseline(config: dict) -> pd.DataFrame:
    bcfg = config["baseline"]
    df = pd.read_excel(
        data_path(config, "baseline_workbook"),
        sheet_name=config["inputs"]["baseline_sheet"],
        header=bcfg["header_row_zero_indexed"],
    )
    df = df[df[bcfg["participant_id_column"]].notna()].copy()
    header_mask = df[bcfg["participant_id_column"]].astype(str).str.strip().isin(bcfg.get("repeated_header_values", []))
    removed_headers = int(header_mask.sum())
    df = df[~header_mask].copy()
    df["study_id"] = normalize_ids(df[bcfg["participant_id_column"]], "baseline")
    df["sequence_norm"] = df[bcfg["sequence_column"]].map(lambda x: normalize_sequence(x, config))
    df = clean_baseline_records(df, config)
    df.attrs["source_cleaning"]["repeated_header_rows_removed"] += removed_headers
    for correction in bcfg.get("medication_count_corrections", []):
        mask = df["study_id"].eq(correction["study_id"])
        if mask.sum() != 1 or not correction.get("reason"):
            raise ValueError("Medication correction requires one matching participant and documented provenance.")
        value = correction["value"]
        if not isinstance(value, int) or value < 0:
            raise ValueError("Corrected medication count must be a nonnegative integer.")
        current = df.loc[mask, bcfg["medication_count_column"]].iloc[0]
        if pd.notna(current) and current != value:
            raise ValueError("Medication correction conflicts with a nonmissing source value.")
        df.loc[mask, bcfg["medication_count_column"]] = value
        df.loc[mask, bcfg["polypharmacy_column"]] = "Yes" if value >= 5 else "No"
    return df


def clean_baseline_records(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    b = config["baseline"]
    allowed_headers = b.get("repeated_header_values", [])
    header_mask = df[b["participant_id_column"]].astype(str).str.strip().isin(allowed_headers)
    df = df.loc[~header_mask].copy()
    source_columns = [col for col in df.columns if col not in {b["participant_id_column"], "study_id", "sequence_norm"}]
    empty = df[source_columns].replace(r"^\s*$", pd.NA, regex=True).isna().all(axis=1)
    if empty.any() and not b.get("allow_id_only_placeholder_rows", False):
        raise ValueError("ID-only baseline placeholder requires an explicit source-cleaning rule.")
    df = df.loc[~empty].copy()
    df = df.loc[~df.study_id.isin(config["study"].get("exclude_study_ids", []))].copy()
    validate_cohort(df, config, "baseline", require_sequence=True)
    df.attrs["source_cleaning"] = {"repeated_header_rows_removed": int(header_mask.sum()), "id_only_placeholders_removed": int(empty.sum()), "duplicate_participant_resolution": "none; duplicates raise an error"}
    return df


def expected_sequence_map(config: dict) -> dict[str, str]:
    groups = config["counseling_time"]["explicit_sequence_groups"]
    mapping = {}
    for label, ids in groups.items():
        if label not in config["study"]["sequence_counts"] or len(ids) != config["study"]["sequence_counts"][label]:
            raise ValueError("Authorized sequence mapping has an invalid group size/label.")
        for study_id in ids:
            if study_id in mapping or clean_study_id(study_id) != study_id:
                raise ValueError("Authorized sequence mapping has duplicate or noncanonical IDs.")
            mapping[study_id] = label
    if len(mapping) != config["study"]["analyzed_n"]:
        raise ValueError("Authorized sequence mapping is incomplete.")
    return mapping


def validate_cohort(df: pd.DataFrame, config: dict, dataset: str, require_sequence=False) -> None:
    mapping = expected_sequence_map(config)
    if df.study_id.isna().any() or not df.study_id.is_unique:
        raise ValueError(f"{dataset}: missing or duplicate study IDs.")
    if len(df) != len(mapping) or set(df.study_id) != set(mapping):
        raise ValueError(f"{dataset}: participant set differs from the authorized cohort.")
    if require_sequence and not df.sequence_norm.eq(df.study_id.map(mapping)).all():
        raise ValueError(f"{dataset}: participant-level sequence mismatch.")


def resident_item_columns(df: pd.DataFrame, config: dict) -> dict[str, str]:
    mapping = {}
    for prefix in config["resident_questionnaire"]["item_prefixes"]:
        matches = [col for col in df.columns if str(col).strip().startswith(prefix)]
        if len(matches) != 1:
            raise ValueError("Resident item mapping must have exactly one column per question.")
        mapping["Q" + prefix[:2]] = matches[0]
    return mapping


def read_resident_questionnaire(config: dict) -> tuple[pd.DataFrame, dict[str, str]]:
    df = pd.read_excel(
        data_path(config, "resident_questionnaire_workbook"),
        sheet_name=config["inputs"]["resident_questionnaire_sheet"],
    )
    id_col = config["resident_questionnaire"]["id_column"]
    df = df[df[id_col].notna()].copy()
    df["study_id"] = normalize_ids(df[id_col], "resident_questionnaire")
    validate_cohort(df, config, "resident questionnaire")
    item_map = resident_item_columns(df, config)
    for qid, col in item_map.items():
        df[qid] = pd.to_numeric(df[col], errors="coerce")
    return df, item_map
