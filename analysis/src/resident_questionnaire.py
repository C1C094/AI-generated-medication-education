from __future__ import annotations

import pandas as pd
from scipy import stats

from .common import ROOT, ci_mean, cronbach_alpha, load_config, read_baseline, read_resident_questionnaire, output_path


def analyze_resident_questionnaire(config: dict | None = None) -> pd.DataFrame:
    config = config or load_config()
    resident, item_map = read_resident_questionnaire(config)
    baseline = read_baseline(config)[["study_id", "sequence_norm"]]
    df = resident.merge(baseline, on="study_id", how="left", validate="one_to_one")
    rows = []
    domains = config["resident_questionnaire"]["domains"]
    for domain, items in domains.items():
        df[domain] = df[items].mean(axis=1)
        x = df[domain].dropna()
        ci = ci_mean(x)
        a = df.loc[df["sequence_norm"] == "Counseling-first", domain].dropna()
        b = df.loc[df["sequence_norm"] == "Video-first", domain].dropna()
        p = stats.mannwhitneyu(a, b, alternative="two-sided", method="asymptotic").pvalue if len(a) and len(b) else pd.NA
        rows.append({
            "domain": domain,
            "n": len(x),
            "mean": x.mean(),
            "sd": x.std(ddof=1),
            "ci_low": ci[0],
            "ci_high": ci[1],
            "counseling_first_mean": a.mean(),
            "video_first_mean": b.mean(),
            "mann_whitney_p": p,
            "cronbach_alpha": cronbach_alpha(df[items]),
        })
    all_items = [f"Q{i:02d}" for i in range(1, 16)]
    rows.append({"domain": "All 15 items", "n": len(df), "cronbach_alpha": cronbach_alpha(df[all_items])})
    out = pd.DataFrame(rows)
    out.to_csv(output_path("tables/resident_questionnaire_results.csv"), index=False)
    return out
