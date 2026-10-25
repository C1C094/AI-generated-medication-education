from __future__ import annotations

import pandas as pd
from scipy import stats

from .common import ROOT, load_config, read_resident_questionnaire, output_path
from .pharmacist_evaluation import load_pharmacist_evaluations


def analyze_matched(config: dict | None = None) -> pd.DataFrame:
    config = config or load_config()
    resident, _ = read_resident_questionnaire(config)
    pharm = load_pharmacist_evaluations(config)
    # Aggregate pharmacist ratings by video.
    agg = pharm.groupby("video_id")[["accuracy", "personalization", "overall_clinical_quality", "overall_usability"]].mean(numeric_only=True).reset_index()
    # Define the resident overall-satisfaction proxy as the mean of all 15 questionnaire items.
    qcols = [f"Q{i:02d}" for i in range(1, 16)]
    resident["resident_overall"] = resident[qcols].mean(axis=1)
    merged = agg.merge(resident[["study_id", "resident_overall"]], left_on="video_id", right_on="study_id", how="inner", validate="one_to_one")
    if len(merged) != 20:
        raise ValueError("Matched analysis requires all 20 rated videos to match resident records.")
    outcomes = {
        "accuracy": "accuracy",
        "personalization": "personalization",
        "overall_quality_satisfaction": "overall_clinical_quality",
    }
    rows = []
    for label, col in outcomes.items():
        d = merged[[col, "resident_overall"]].dropna()
        if len(d) < 3 or d[col].nunique() < 2 or d["resident_overall"].nunique() < 2:
            rows.append({"outcome": label, "n": len(d), "rho": pd.NA, "p_value": pd.NA, "notes": "constant or insufficient data"})
        else:
            rho, p = stats.spearmanr(d[col], d["resident_overall"])
            rows.append({"outcome": label, "n": len(d), "rho": rho, "p_value": p})
    out = pd.DataFrame(rows)
    out.to_csv(output_path("tables/resident_pharmacist_correlation.csv"), index=False)
    return out
