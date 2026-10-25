from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .common import ROOT, clean_study_id, load_config, normalize_sequence, read_baseline, validate_cohort, normalize_ids, output_path


def parse_time_to_minutes(value, numeric_unit: str) -> float:
    """Parse durations using the declared unit and require complete matching of formatted values."""
    if numeric_unit not in {"minutes", "excel_days"}:
        raise ValueError("Specify numeric_time_unit as minutes or excel_days.")
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float)):
        return float(value) * (1440 if numeric_unit == "excel_days" else 1)
    text = str(value).strip()
    if not text:
        return np.nan
    import re
    # Preserve the original Chinese minute and second unit labels used in the source sheet.
    m = re.fullmatch(r"(?:(\d+(?:\.\d+)?)\s*分)?\s*(?:(\d+(?:\.\d+)?)\s*秒)?", text)
    if m and (m.group(1) or m.group(2)):
        mins = float(m.group(1) or 0)
        secs = float(m.group(2) or 0)
        return mins + secs / 60
    try:
        return float(text) * (1440 if numeric_unit == "excel_days" else 1)
    except ValueError:
        return np.nan


def _sequence_from_explicit(study_id: str, config: dict) -> str:
    groups = config["counseling_time"].get("explicit_sequence_groups", {})
    for label, ids in groups.items():
        if study_id in set(ids):
            return label
    return ""


def load_counseling_time(config: dict | None = None) -> pd.DataFrame:
    config = config or load_config()
    c = config["counseling_time"]
    df = pd.read_excel((ROOT / config["data_root"] / c["workbook"]).resolve(), sheet_name=c["sheet"])
    df = df[df[c["id_column"]].notna()].copy()
    df["study_id"] = normalize_ids(df[c["id_column"]], "counseling_time")
    df = df[~df["study_id"].isin(config["study"].get("exclude_study_ids", []))].copy()
    df["time_min"] = df[c["time_minutes_column"]].map(lambda v: parse_time_to_minutes(v, c["numeric_time_unit"]))
    if c.get("explicit_sequence_groups"):
        df["sequence_norm"] = df["study_id"].map(lambda x: _sequence_from_explicit(x, config))
    elif c.get("sequence_column"):
        df["sequence_norm"] = df[c["sequence_column"]].map(lambda x: normalize_sequence(x, config))
    else:
        df["sequence_norm"] = ""
    validate_cohort(df, config, "counseling time", require_sequence=True)
    if not np.isfinite(df.time_min).all() or not df.time_min.gt(0).all():
        raise ValueError("Counseling time must be finite and strictly positive for log/Gamma analyses.")
    return df


def _rank_biserial_from_u(u: float, n1: int, n2: int) -> float:
    # A positive value indicates that group 1 tends to have larger observations than group 2.
    return 2 * u / (n1 * n2) - 1


def analyze_counseling_time(config: dict | None = None) -> pd.DataFrame:
    config = config or load_config()
    c = config.get("counseling_time", {})
    out_path = output_path("tables/counseling_time_primary.csv")
    if not c.get("workbook") or not c.get("time_minutes_column"):
        df = pd.DataFrame([{
            "metric": "counseling_time",
            "status": "NOT REPRODUCIBLE",
            "notes": "No counseling-time workbook/column specified in analysis_config.yaml.",
        }])
        df.to_csv(out_path, index=False)
        return df

    data = load_counseling_time(config)
    a = data.loc[data["sequence_norm"] == "Counseling-first", "time_min"].dropna()
    b = data.loc[data["sequence_norm"] == "Video-first", "time_min"].dropna()
    method = "exact" if len(a) < 8 and len(b) < 8 else "asymptotic"
    mw = stats.mannwhitneyu(a, b, alternative="two-sided", method=method)
    rel = (b.median() - a.median()) / a.median()
    rows = [{
        "metric": "primary",
        "counseling_first_n": len(a),
        "video_first_n": len(b),
        "counseling_first_median": a.median(),
        "counseling_first_q1": a.quantile(0.25),
        "counseling_first_q3": a.quantile(0.75),
        "video_first_median": b.median(),
        "video_first_q1": b.quantile(0.25),
        "video_first_q3": b.quantile(0.75),
        "relative_median_difference": rel,
        "mann_whitney_u": mw.statistic,
        "p_value": mw.pvalue,
        "p_method": method,
        "rank_biserial_counseling_minus_video": _rank_biserial_from_u(mw.statistic, len(a), len(b)),
    }]
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    return df


def sensitivity_models(config: dict | None = None) -> pd.DataFrame:
    config = config or load_config()
    c = config.get("counseling_time", {})
    out_path = output_path("tables/supp_table_s1_sensitivity.csv")
    if not c.get("workbook") or not c.get("time_minutes_column"):
        df = pd.DataFrame([{
            "model": "all",
            "status": "NOT REPRODUCIBLE",
            "notes": "No counseling-time workbook/column specified in analysis_config.yaml.",
        }])
        df.to_csv(out_path, index=False)
        return df
    import statsmodels.formula.api as smf
    import statsmodels.api as sm

    data = load_counseling_time(config)
    baseline = read_baseline(config)
    med_col = config["baseline"]["medication_count_column"]
    data = data.merge(baseline[["study_id", med_col]], on="study_id", how="left", validate="one_to_one")
    data["video_first"] = (data["sequence_norm"] == "Video-first").astype(int)
    data["medication_count"] = pd.to_numeric(data[med_col], errors="coerce")
    d = data.dropna(subset=["time_min", "video_first", "medication_count"]).copy()
    d["log_time"] = np.log(d["time_min"])
    rows = []

    ols = smf.ols("log_time ~ video_first + medication_count", data=d).fit(cov_type="HC3")
    beta = ols.params["video_first"]
    ci = ols.conf_int().loc["video_first"]
    rows.append({
        "model": "log_time_OLS_HC3",
        "beta": beta,
        "robust_se": ols.bse["video_first"],
        "ci_low": ci[0],
        "ci_high": ci[1],
        "p_value": ols.pvalues["video_first"],
        "adjusted_relative_difference": np.exp(beta) - 1,
    })
    raw = smf.ols("time_min ~ video_first + medication_count", data=d).fit(cov_type="HC3")
    rows.append({"model": "raw_time_OLS_HC3", "beta": raw.params["video_first"], "robust_se": raw.bse["video_first"], "p_value": raw.pvalues["video_first"]})
    qreg = smf.quantreg("time_min ~ video_first + medication_count", data=d).fit(q=0.5)
    rows.append({"model": "median_quantile_regression", "beta": qreg.params["video_first"], "robust_se": qreg.bse["video_first"], "p_value": qreg.pvalues["video_first"]})
    glm = smf.glm("time_min ~ video_first + medication_count", data=d, family=sm.families.Gamma(sm.families.links.Log())).fit()
    rows.append({"model": "gamma_GLM_log", "beta": glm.params["video_first"], "robust_se": glm.bse["video_first"], "p_value": glm.pvalues["video_first"], "adjusted_relative_difference": np.exp(glm.params["video_first"]) - 1})
    out = pd.DataFrame(rows)
    fits = [ols, raw, qreg, glm]
    for index, fit in enumerate(fits):
        interval = fit.conf_int().loc["video_first"]
        out.loc[index, "ci_low"] = interval.iloc[0]
        out.loc[index, "ci_high"] = interval.iloc[1]
        out.loc[index, "n"] = int(fit.nobs)
        out.loc[index, "missing_covariate_n"] = len(data) - len(d)
        out.loc[index, "se_type"] = "HC3" if index < 2 else "model-based"
        if index in (0, 3):
            out.loc[index, "relative_ci_low"] = np.exp(interval.iloc[0]) - 1
            out.loc[index, "relative_ci_high"] = np.exp(interval.iloc[1]) - 1
    out.to_csv(out_path, index=False)
    return out
