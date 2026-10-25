from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.stats.inter_rater import fleiss_kappa

from .common import ROOT, load_config, output_path
from .pharmacist_evaluation import load_pharmacist_evaluations
from .pharmacist_video_level import icc_2_1_with_ci


def icc_2_1(data: pd.DataFrame, target: str, rater: str, rating: str) -> dict:
    d = data[[target, rater, rating]].dropna().copy()
    wide = d.pivot(index=target, columns=rater, values=rating).dropna()
    n, k = wide.shape
    if n < 2 or k < 2:
        return {"icc": np.nan, "n_videos": n, "n_raters": k}
    y = wide.to_numpy(dtype=float)
    grand = y.mean()
    row_means = y.mean(axis=1)
    col_means = y.mean(axis=0)
    ss_rows = k * ((row_means - grand) ** 2).sum()
    ss_cols = n * ((col_means - grand) ** 2).sum()
    ss_total = ((y - grand) ** 2).sum()
    ss_error = ss_total - ss_rows - ss_cols
    ms_rows = ss_rows / (n - 1)
    ms_cols = ss_cols / (k - 1)
    ms_error = ss_error / ((n - 1) * (k - 1))
    icc = (ms_rows - ms_error) / (ms_rows + (k - 1) * ms_error + k * (ms_cols - ms_error) / n)
    return {"icc": icc, "n_videos": n, "n_raters": k}


def raw_agreement(wide: pd.DataFrame) -> float:
    if wide.empty:
        return np.nan
    return float(wide.apply(lambda row: row.nunique(dropna=True) == 1, axis=1).mean())


def analyze_interrater(config: dict | None = None) -> pd.DataFrame:
    config = config or load_config()
    df = load_pharmacist_evaluations(config)
    rows = []
    for col in config["pharmacist_evaluation"]["continuous_items"].keys():
        temp = df[["video_id", "rater_id", col]].rename(columns={col: "rating"})
        temp["rating"] = pd.to_numeric(temp["rating"], errors="coerce")
        res = icc_2_1(temp, "video_id", "rater_id", "rating")
        wide = temp.pivot(index="video_id", columns="rater_id", values="rating").dropna()
        _, ci_low, ci_high = icc_2_1_with_ci(wide.to_numpy(dtype=float))
        rows.append({"outcome": col, "type": "continuous", "method": "ICC(2,1)", **res,
                     "icc_ci95_lower": ci_low, "icc_ci95_upper": ci_high})
    for col in [*config["pharmacist_evaluation"]["binary_items"].keys(), *config["pharmacist_evaluation"]["categorical_items"].keys()]:
        value_map = config["pharmacist_evaluation"]["response_value_maps"][col]
        encoded = df[col].map(value_map)
        if encoded.isna().any():
            raise ValueError(f"Unrecognized response category in {col}.")
        if col in config["pharmacist_evaluation"]["binary_items"]:
            display_map = {0: "no", 1: "yes"}
        elif col == "ncc_merp":
            display_map = {"not_applicable": "Not applicable", "A": "A", "B": "B", "C": "C"}
        else:
            display_map = {"direct_use": "direct use", "minor_revision": "minor revision", "major_revision": "major revision"}
        df[f"{col}_english"] = encoded.map(display_map)
        wide = df.pivot(index="video_id", columns="rater_id", values=f"{col}_english").dropna()
        cats = sorted(pd.unique(wide.values.ravel()))
        table = np.array([[list(row).count(cat) for cat in cats] for row in wide.to_numpy()])
        kappa = fleiss_kappa(table) if len(cats) > 1 and table.size else np.nan
        rows.append({
            "outcome": col,
            "type": "categorical",
            "method": "Fleiss kappa",
            "icc_ci95_lower": np.nan,
            "icc_ci95_upper": np.nan,
            "kappa": kappa,
            "raw_agreement": raw_agreement(wide),
            "n_videos": wide.shape[0],
            "n_raters": wide.shape[1],
            "categories": "; ".join(map(str, cats)),
        })
    out = pd.DataFrame(rows)
    out.to_csv(output_path("tables/supp_table_10_interrater.csv"), index=False)
    return out
