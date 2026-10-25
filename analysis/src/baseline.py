from __future__ import annotations

import re
import pandas as pd

from .common import ROOT, load_config, mean_sd, median_iqr, n_pct, read_baseline, yes_no_to_bool, output_path


def _sequence_tables(df: pd.DataFrame, config: dict) -> dict[str, pd.DataFrame]:
    labels = ["Counseling-first", "Video-first", "Overall"]
    return {
        "Counseling-first": df[df["sequence_norm"] == "Counseling-first"],
        "Video-first": df[df["sequence_norm"] == "Video-first"],
        "Overall": df,
    }


def _count_diagnoses(value) -> float:
    if pd.isna(value):
        return float("nan")
    m = re.search(r"(\d+)", str(value))
    return float(m.group(1)) if m else float("nan")


def make_table1(config: dict | None = None) -> pd.DataFrame:
    config = config or load_config()
    b = config["baseline"]
    df = read_baseline(config)
    df["_female"] = df[b["sex_column"]].astype(str).str.contains(b["female_value_pattern"], regex=True, na=False)
    df["_htn"] = df[b["htn_column"]].map(yes_no_to_bool)
    df["_dm"] = df[b["dm_column"]].map(yes_no_to_bool)
    df["_poly"] = df[b["polypharmacy_column"]].map(yes_no_to_bool)
    df["_fall"] = df[b["fall_column"]].map(yes_no_to_bool)
    df["_dx_n"] = df[b["chronic_diagnoses_column"]].map(_count_diagnoses)
    mobility_map = {"Independent": "Independent", "Assistive device": "Uses assistive device", "Wheelchair-bound": "Wheelchair-dependent"}
    mobility = df[b["mobility_column"]].astype("string").str.strip()
    if (~mobility.dropna().isin(mobility_map)).any():
        raise ValueError("Unmapped mobility category; review source classifications.")
    df["_mobility"] = mobility.map(mobility_map)

    groups = _sequence_tables(df, config)
    rows = []

    def add(label: str, values: dict[str, str]) -> None:
        rows.append({"Characteristic": label, **values})

    def bygroup(func):
        return {k: func(v) for k, v in groups.items()}

    add("Demographic characteristics", {k: "" for k in groups})
    add("Age, years, mean (SD)", bygroup(lambda x: mean_sd(x[b["age_column"]])))
    add("Female sex, n (%)", bygroup(lambda x: n_pct(x["_female"], len(x))))
    add("Educational and cognitive characteristics", {k: "" for k in groups})
    edu_order = ["Primary school or below", "Secondary", "Higher"]
    for level in edu_order:
        add(level, bygroup(lambda x, level=level: n_pct(x[b["education_column"]].eq(level), len(x))))
    add("SPMSQ score, median (IQR)", bygroup(lambda x: median_iqr(x[b["spmsq_column"]])))
    add("Clinical burden", {k: "" for k in groups})
    add("Documented chronic diagnoses, number, mean (SD)", bygroup(lambda x: mean_sd(x["_dx_n"])))
    add("Hypertension, n (%)", bygroup(lambda x: n_pct(x["_htn"], len(x))))
    add("Diabetes mellitus, n (%)", bygroup(lambda x: n_pct(x["_dm"], len(x))))
    add("Medication burden", {k: "" for k in groups})
    add("Concurrent medications, number, mean (SD)", bygroup(lambda x: mean_sd(x[b["medication_count_column"]])))
    # Use available observations as the denominators for medication count and polypharmacy.
    add("Polypharmacy (≥5 concurrent medications), n (%)", bygroup(lambda x: n_pct(x["_poly"], x["_poly"].notna().sum())))
    add("Functional characteristics", {k: "" for k in groups})
    for level in ["Independent", "Uses assistive device", "Wheelchair-dependent"]:
        add(level, bygroup(lambda x, level=level: n_pct(x["_mobility"].eq(level), x["_mobility"].notna().sum())))
    add("Fall in previous year, n (%)", bygroup(lambda x: n_pct(x["_fall"], len(x))))

    out = pd.DataFrame(rows)
    out.to_csv(output_path("tables/table1_baseline.csv"), index=False)
    return out


if __name__ == "__main__":
    make_table1()
