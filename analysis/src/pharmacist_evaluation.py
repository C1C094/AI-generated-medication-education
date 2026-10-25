from __future__ import annotations

import re
import pandas as pd

from .common import ROOT, clean_study_id, load_config, normalize_ids, output_path


def _find_col(columns, pattern: str) -> str | None:
    numbered = bool(re.fullmatch(r"\d+\.", pattern))
    matches = [col for col in columns if (str(col).strip().startswith(pattern) if numbered else pattern in str(col))]
    if len(matches) != 1:
        raise ValueError("Pharmacist item/identifier mapping must identify exactly one column.")
    return matches[0]


def load_pharmacist_evaluations(config: dict | None = None) -> pd.DataFrame:
    config = config or load_config()
    frames = []
    pcfg = config["pharmacist_evaluation"]
    for item in config["inputs"]["pharmacist_files"]:
        path = (ROOT / config["data_root"] / item["workbook"]).resolve()
        df = pd.read_excel(path, sheet_name=item["sheet"])
        id_col = _find_col(df.columns, pcfg["video_id_column_pattern"])
        df["video_id"] = normalize_ids(df[id_col], "pharmacist_" + item["rater_id"], pcfg.get("id_prefixes", []))
        df["rater_id"] = item["rater_id"]
        # Keep only coded outcomes; exclude free-text fields.
        for name, pattern in pcfg["continuous_items"].items():
            col = _find_col(df.columns, pattern)
            df[name] = pd.to_numeric(df[col], errors="coerce") if col else pd.NA
        for name, pattern in pcfg["binary_items"].items():
            col = _find_col(df.columns, pattern)
            df[name] = df[col] if col else pd.NA
        for name, pattern in pcfg["categorical_items"].items():
            col = _find_col(df.columns, pattern)
            df[name] = df[col] if col else pd.NA
        for name in [*pcfg["binary_items"], *pcfg["categorical_items"]]:
            df[name] = df[name].astype("string").str.strip()
            encode_response(df[name], pcfg["response_value_maps"][name])
        frames.append(df[["video_id", "rater_id", *pcfg["continuous_items"].keys(), *pcfg["binary_items"].keys(), *pcfg["categorical_items"].keys()]])
    return pd.concat(frames, ignore_index=True)


def encode_response(series: pd.Series, value_map: dict) -> pd.Series:
    normalized = series.astype("string").str.strip()
    if normalized.isna().any() or not normalized.isin(value_map).all():
        raise ValueError("Unknown or missing pharmacist response category; update only from authorized questionnaire options.")
    return normalized.map(value_map)


def _yes_count(series: pd.Series, value_map: dict) -> int:
    encoded = encode_response(series, value_map)
    if not encoded.isin([0, 1]).all():
        raise ValueError("Binary response mapping must contain only 0/1.")
    return int(encoded.eq(1).sum())


def summarize_pharmacist_evaluation(config: dict | None = None) -> pd.DataFrame:
    config = config or load_config()
    df = load_pharmacist_evaluations(config)
    rows = []
    for col in config["pharmacist_evaluation"]["continuous_items"].keys():
        x = pd.to_numeric(df[col], errors="coerce").dropna()
        rows.append({"metric": col, "n": len(x), "mean": x.mean(), "sd": x.std(ddof=1)})
    for col in config["pharmacist_evaluation"]["binary_items"].keys():
        rows.append({"metric": col, "n": len(df[col].dropna()), "count": _yes_count(df[col], config["pharmacist_evaluation"]["response_value_maps"][col])})
    for col in config["pharmacist_evaluation"]["categorical_items"].keys():
        counts = df[col].value_counts(dropna=False)
        for level, n in counts.items():
            rows.append({"metric": col, "category": str(level), "count": int(n)})
    out = pd.DataFrame(rows)
    out.to_csv(output_path("tables/pharmacist_evaluation.csv"), index=False)
    return out
