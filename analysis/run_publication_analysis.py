from __future__ import annotations

"""Reproduce study analyses from controlled inputs without exporting identifiers."""

import argparse
import hashlib
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import statsmodels
import yaml
from scipy import stats

from src import common
from src.baseline import make_table1
from src.counseling_time import load_counseling_time, analyze_counseling_time, sensitivity_models
from src.data_validation import validate_data
from src.interrater import analyze_interrater
from src.matched_analysis import analyze_matched
from src.pharmacist_evaluation import load_pharmacist_evaluations, summarize_pharmacist_evaluation
from src.pharmacist_oversight import analyze_pharmacist_oversight
from src.resident_questionnaire import analyze_resident_questionnaire


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_ROOT = PACKAGE_ROOT / "analysis"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _exact_permutation_mw(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Compute a two-sided exact permutation P value with ties; U is oriented to x."""
    pooled = np.concatenate([x, y]).astype(float)
    n_x, n_y = len(x), len(y)
    ranks = stats.rankdata(pooled, method="average")
    observed_u2 = int(round(2 * ranks[:n_x].sum() - n_x * (n_x + 1)))
    center_u2 = n_x * n_y
    groups = pd.Series(pooled).value_counts(sort=False).sort_index()
    rank_by_value = {}
    offset = 0
    for value, count in groups.items():
        # Store doubled midranks as integers to avoid half-rank arithmetic.
        rank_by_value[value] = 2 * (offset + 1) + int(count) - 1
        offset += int(count)
    distribution: dict[tuple[int, int], int] = {(0, 0): 1}
    for value, count_value in groups.items():
        count = int(count_value)
        rank2 = rank_by_value[value]
        updated: dict[tuple[int, int], int] = {}
        for (selected, rank_sum2), ways in distribution.items():
            for take in range(min(count, n_x - selected) + 1):
                key = (selected + take, rank_sum2 + take * rank2)
                updated[key] = updated.get(key, 0) + ways * math.comb(count, take)
        distribution = updated
    rank_base2 = n_x * (n_x + 1)
    extreme = 0
    total = math.comb(n_x + n_y, n_x)
    for (selected, rank_sum2), ways in distribution.items():
        if selected == n_x:
            u2 = rank_sum2 - rank_base2
            if abs(u2 - center_u2) >= abs(observed_u2 - center_u2):
                extreme += ways
    u_x = observed_u2 / 2
    return float(u_x), float(extreme / total)


def _hl_and_bootstrap(control: np.ndarray, intervention: np.ndarray) -> tuple[float, float, float]:
    """Return the intervention-minus-control Hodges–Lehmann shift and bootstrap CI."""
    pairwise = intervention[:, None] - control[None, :]
    estimate = float(np.median(pairwise))
    rng = np.random.default_rng(20261025)
    draws = np.empty(20_000, dtype=float)
    for index in range(len(draws)):
        c = rng.choice(control, size=len(control), replace=True)
        v = rng.choice(intervention, size=len(intervention), replace=True)
        draws[index] = np.median(v[:, None] - c[None, :])
    lower, upper = np.quantile(draws, [0.025, 0.975], method="linear")
    return estimate, float(lower), float(upper)


def _time_analyses(config: dict) -> None:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    data = load_counseling_time(config)
    c = data.loc[data.sequence_norm.eq("Counseling-first"), "time_min"].to_numpy(float)
    v = data.loc[data.sequence_norm.eq("Video-first"), "time_min"].to_numpy(float)
    mw_default = stats.mannwhitneyu(c, v, alternative="two-sided")
    u_exact, p_exact = _exact_permutation_mw(c, v)
    hl, hl_low, hl_high = _hl_and_bootstrap(c, v)
    med_c, med_v = float(np.median(c)), float(np.median(v))
    q1c, q3c = np.quantile(c, [0.25, 0.75])
    q1v, q3v = np.quantile(v, [0.25, 0.75])
    rows = [{
        "counseling_first_n": len(c), "video_first_n": len(v),
        "counseling_first_median_minutes": med_c, "video_first_median_minutes": med_v,
        "relative_median_difference_video_vs_counseling": (med_v - med_c) / med_c,
        "counseling_first_q1": q1c, "counseling_first_q3": q3c,
        "counseling_first_iqr_width": q3c - q1c,
        "video_first_q1": q1v, "video_first_q3": q3v,
        "video_first_iqr_width": q3v - q1v,
        "mann_whitney_u_counseling_first_vs_video_first": float(mw_default.statistic),
        "mann_whitney_p_scipy_default_two_sided_asymptotic": float(mw_default.pvalue),
        "rank_biserial_counseling_first_minus_video_first": 2 * float(mw_default.statistic) / (len(c) * len(v)) - 1,
        "mann_whitney_u_exact_permutation": u_exact,
        "mann_whitney_p_exact_permutation_two_sided": p_exact,
        "mann_whitney_default_method": "scipy.stats.mannwhitneyu default; two-sided asymptotic; tie and continuity corrections",
        "hodges_lehmann_shift_video_minus_counseling_minutes": hl,
        "hl_bootstrap_95ci_lower": hl_low, "hl_bootstrap_95ci_upper": hl_high,
        "bootstrap_iterations": 20_000, "bootstrap_seed": 20261025,
        "bootstrap_resampling": "independent within-group resampling; retain original group sizes",
        "exact_p_method": "conditional permutation distribution of tied midranks; two-sided absolute distance from null U",
    }]
    pd.DataFrame(rows).to_csv(PACKAGE_ROOT / "results/counseling_time_primary.csv", index=False)

    baseline = common.read_baseline(config)
    med_col = config["baseline"]["medication_count_column"]
    edu_col = config["baseline"]["education_column"]
    dx_col = config["baseline"]["chronic_diagnoses_column"]
    merged = data.merge(baseline[["study_id", med_col, edu_col, dx_col]], on="study_id", validate="one_to_one")
    merged["video_first"] = merged.sequence_norm.eq("Video-first").astype(int)
    merged["medication_count"] = pd.to_numeric(merged[med_col], errors="coerce")
    merged["primary_school_or_below"] = merged[edu_col].astype("string").str.strip().eq("Primary school or below").astype(int)
    merged["chronic_diagnosis_count"] = pd.to_numeric(merged[dx_col].astype("string").str.extract(r"^\s*(\d+)", expand=False), errors="coerce")
    model_data = merged.dropna(subset=["time_min", "medication_count", "primary_school_or_below", "chronic_diagnosis_count"]).copy()
    model_data["log_time"] = np.log(model_data.time_min)
    model_specs = [
        ("log_time_OLS_HC3_primary", "log_time ~ video_first + medication_count", "HC3", True),
        ("log_time_OLS_HC3_expanded", "log_time ~ video_first + medication_count + primary_school_or_below + chronic_diagnosis_count", "HC3", True),
        ("median_quantile_regression_q0_5", "time_min ~ video_first + medication_count", "statsmodels asymptotic robust covariance", False),
        ("raw_time_OLS_HC3", "time_min ~ video_first + medication_count", "HC3", False),
        ("gamma_GLM_log_model_based", "time_min ~ video_first + medication_count", "model-based", True),
    ]
    output_rows = []
    for model_name, formula, se_type, is_log in model_specs:
        if model_name == "median_quantile_regression_q0_5":
            fit = smf.quantreg(formula, model_data).fit(q=0.5)
        elif model_name == "gamma_GLM_log_model_based":
            fit = smf.glm(formula, model_data, family=sm.families.Gamma(link=sm.families.links.Log())).fit()
        else:
            base = smf.ols(formula, model_data)
            fit = base.fit(cov_type="HC3") if se_type == "HC3" else base.fit()
        beta = float(fit.params["video_first"])
        ci = fit.conf_int().loc["video_first"]
        row = {
            "model": model_name, "outcome": "log_minutes" if is_log and model_name.startswith("log_") else "minutes",
            "n": int(fit.nobs), "counseling_first_n": int((model_data.video_first == 0).sum()),
            "video_first_n": int((model_data.video_first == 1).sum()), "video_first_beta": beta,
            "standard_error": float(fit.bse["video_first"]), "standard_error_type": se_type,
            "ci95_lower_beta": float(ci.iloc[0]), "ci95_upper_beta": float(ci.iloc[1]),
            "p_value": float(fit.pvalues["video_first"]), "p_value_display": f"{float(fit.pvalues['video_first']):.2e}",
            "relative_difference_percent": 100 * (np.exp(beta) - 1) if is_log else np.nan,
            "relative_difference_ci95_lower_percent": 100 * (np.exp(float(ci.iloc[0])) - 1) if is_log else np.nan,
            "relative_difference_ci95_upper_percent": 100 * (np.exp(float(ci.iloc[1])) - 1) if is_log else np.nan,
            "missing_covariate_n_from_62": 62 - int(fit.nobs),
        }
        output_rows.append(row)
    pd.DataFrame(output_rows).to_csv(PACKAGE_ROOT / "results/supp_table_11_counseling_time_models.csv", index=False)


def _questionnaire_figure(config: dict) -> None:
    from src.common import read_resident_questionnaire, ci_mean

    residents, _ = read_resident_questionnaire(config)
    baseline = common.read_baseline(config)[["study_id", "sequence_norm"]]
    data = residents.merge(baseline, on="study_id", how="inner", validate="one_to_one")
    domains = config["resident_questionnaire"]["domains"]
    rows = []
    for domain, items in domains.items():
        data[domain] = data[items].mean(axis=1)
        group_data = {}
        for label in ("Counseling-first", "Video-first"):
            values = data.loc[data.sequence_norm.eq(label), domain].dropna().to_numpy(float)
            lo, hi = ci_mean(pd.Series(values))
            group_data[label] = values
            rows.append({"domain": domain, "sequence": label, "n": len(values), "mean": float(np.mean(values)),
                         "sd": float(np.std(values, ddof=1)), "ci95_lower": lo, "ci95_upper": hi})
        a, b = group_data["Counseling-first"], group_data["Video-first"]
        p = stats.mannwhitneyu(a, b, alternative="two-sided", method="asymptotic").pvalue
        for row in rows[-2:]:
            row["mann_whitney_p"] = float(p)
    pd.DataFrame(rows).to_csv(PACKAGE_ROOT / "results/resident_questionnaire_by_sequence.csv", index=False)
    _write_figure_svg(pd.DataFrame(rows))


def _write_figure_svg(table: pd.DataFrame) -> None:
    """Create an editable vector figure with the standard library and no graphics backend."""
    domains = list(table.domain.drop_duplicates())
    width, height = 1120, 620
    left, right, top, bottom = 330, 70, 60, 100
    plot_w, plot_h = width - left - right, height - top - bottom
    x_min, x_max = 1.0, 5.0
    y_positions = [top + 60 + i * 125 for i in range(len(domains))]
    def xmap(value: float) -> float:
        return left + (value - x_min) / (x_max - x_min) * plot_w
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<style>text{font-family:Arial,sans-serif;fill:#222}.title{font-size:23px;font-weight:bold}.axis{font-size:15px}.label{font-size:17px}.legend{font-size:15px}</style>',
             '<text class="title" x="40" y="36">Figure 5. Resident questionnaire domain scores by intervention sequence</text>']
    for tick in range(1, 6):
        xx = xmap(tick)
        parts.append(f'<line x1="{xx:.1f}" y1="{top}" x2="{xx:.1f}" y2="{height-bottom}" stroke="#dddddd"/>')
        parts.append(f'<text class="axis" x="{xx:.1f}" y="{height-bottom+30}" text-anchor="middle">{tick}</text>')
    colors = {"Counseling-first": "#355C7D", "Video-first": "#C06C4E"}
    offsets = {"Counseling-first": -13, "Video-first": 13}
    for domain, yy in zip(domains, y_positions):
        parts.append(f'<text class="label" x="{left-18}" y="{yy+5}" text-anchor="end">{domain}</text>')
        for sequence in ("Counseling-first", "Video-first"):
            row = table[(table.domain == domain) & (table.sequence == sequence)].iloc[0]
            y = yy + offsets[sequence]
            lo, mean, hi = xmap(row.ci95_lower), xmap(row["mean"]), xmap(row.ci95_upper)
            parts.append(f'<line x1="{lo:.1f}" y1="{y:.1f}" x2="{hi:.1f}" y2="{y:.1f}" stroke="{colors[sequence]}" stroke-width="3"/>')
            parts.append(f'<line x1="{lo:.1f}" y1="{y-5:.1f}" x2="{lo:.1f}" y2="{y+5:.1f}" stroke="{colors[sequence]}" stroke-width="2"/>')
            parts.append(f'<line x1="{hi:.1f}" y1="{y-5:.1f}" x2="{hi:.1f}" y2="{y+5:.1f}" stroke="{colors[sequence]}" stroke-width="2"/>')
            parts.append(f'<circle cx="{mean:.1f}" cy="{y:.1f}" r="6" fill="{colors[sequence]}"/>')
    parts.extend([f'<text class="axis" x="{left+plot_w/2:.1f}" y="{height-28}" text-anchor="middle">Domain mean (95% confidence interval; scale 1–5)</text>',
                  f'<line x1="{left}" y1="{height-70}" x2="{left+35}" y2="{height-70}" stroke="{colors["Counseling-first"]}" stroke-width="4"/><text class="legend" x="{left+43}" y="{height-65}">Counseling-first</text>',
                  f'<line x1="{left+220}" y1="{height-70}" x2="{left+255}" y2="{height-70}" stroke="{colors["Video-first"]}" stroke-width="4"/><text class="legend" x="{left+263}" y="{height-65}">Video-first</text>', '</svg>'])
    (PACKAGE_ROOT / "figures/Figure_5_questionnaire_domains.svg").write_text("\n".join(parts), encoding="utf-8")


def _pemat(config: dict) -> None:
    # Preserve original response labels for matching; do not export free-text responses.
    frames = []
    for item in config["inputs"]["pharmacist_files"]:
        path = common.data_path(config, "baseline_workbook")
        del path
        form_path = (common.ROOT / config["data_root"] / item["workbook"]).resolve()
        raw = pd.read_excel(form_path, sheet_name=item["sheet"])
        for number in range(1, 5):
            matches = [column for column in raw.columns if str(column).strip().startswith(f"{number}.")]
            if len(matches) != 1:
                raise ValueError("PEMAT item columns must be uniquely identifiable; no result was guessed.")
            answer = raw[matches[0]].astype("string").str.strip()
            lower = answer.str.lower()
            category = pd.Series("unknown", index=answer.index, dtype="string")
            # Preserve these original Chinese answer labels for matching the source form.
            na_mask = lower.str.contains("不涉及此元素|不涉及|not applicable|does not address", regex=True, na=False)
            yes_mask = lower.str.match(r"^(是|符合|同意|agree|yes)", case=False, na=False)
            no_mask = lower.str.match(r"^(否|不符合|不同意|disagree|no)", case=False, na=False)
            category.loc[na_mask] = "not_applicable"
            category.loc[yes_mask & ~na_mask] = "yes"
            category.loc[no_mask & ~na_mask] = "no"
            category.loc[answer.isna() | answer.eq("")] = "missing"
            frames.append(pd.DataFrame({"item": number, "category": category}))
    tall = pd.concat(frames, ignore_index=True)
    if tall.category.eq("unknown").any():
        raise ValueError("PEMAT contains an unmapped response option; update the explicit mapping from the authorized form.")
    rows = []
    for label, numbers in [("Comprehensibility_items_1_to_3", [1, 2, 3]), ("Actionability_item_4", [4])]:
        part = tall[tall.item.isin(numbers)]
        yes = int(part.category.eq("yes").sum())
        denominator = int(part.category.isin(["yes", "no"]).sum())
        rows.append({"outcome": label, "item_numbers": ";".join(map(str, numbers)), "positive_responses": yes,
                     "applicable_denominator": denominator, "not_applicable_excluded_n": int(part.category.eq("not_applicable").sum()),
                     "missing_n": int(part.category.eq("missing").sum()), "percentage": 100 * yes / denominator if denominator else np.nan,
                     "scoring_rule": "positive / (positive + negative); not-applicable excluded"})
    pd.DataFrame(rows).to_csv(PACKAGE_ROOT / "results/pharmacist_pemat_summary.csv", index=False)


def _pharmacist_cluster_bootstrap(config: dict) -> None:
    from src.pharmacist_video_level import analyze as analyze_video_clusters

    ratings = load_pharmacist_evaluations(config)
    rename = {
        "accuracy": "clinical_accuracy",
        "benefit_completeness": "treatment_benefit_completeness",
        "risk_completeness": "risk_information_completeness",
    }
    matrix = ratings.rename(columns=rename)
    scores, _ = analyze_video_clusters(matrix, bootstrap_iterations=20_000, random_seed=20261006)
    domain_map = {
        "Clinical accuracy": "accuracy",
        "Treatment-benefit completeness": "benefit_completeness",
        "Risk-information completeness": "risk_completeness",
        "Overall clinical quality": "overall_clinical_quality",
        "Overall usability": "overall_usability",
        "Medication-record fidelity": "medication_record_fidelity",
        "Personalization": "personalization",
    }
    path = PACKAGE_ROOT / "results/pharmacist_evaluation.csv"
    summary = pd.read_csv(path)
    for _, row in scores.iterrows():
        metric = domain_map[row["domain"]]
        mask = summary.metric.eq(metric)
        if int(mask.sum()) != 1:
            raise ValueError("A pharmacist quality-score row could not be uniquely matched.")
        summary.loc[mask, "video_cluster_mean"] = row["cluster_bootstrap_mean"]
        summary.loc[mask, "video_cluster_bootstrap_95ci_lower"] = row["bootstrap_95CI_lower"]
        summary.loc[mask, "video_cluster_bootstrap_95ci_upper"] = row["bootstrap_95CI_upper"]
        summary.loc[mask, "bootstrap_iterations"] = 20_000
        summary.loc[mask, "bootstrap_seed"] = 20261006
    concordance = summary.loc[summary.metric.eq("medication_record_fidelity")].iloc[0]
    if not (round(concordance["mean"], 2) == 4.48
            and round(concordance["video_cluster_bootstrap_95ci_lower"], 2) == 4.32
            and round(concordance["video_cluster_bootstrap_95ci_upper"], 2) == 4.63):
        raise ValueError("Cluster-bootstrap concordance did not reproduce the specified manuscript target.")
    summary.to_csv(path, index=False)


def _concerns_readiness(config: dict) -> None:
    ratings = load_pharmacist_evaluations(config)
    value_maps = config["pharmacist_evaluation"]["response_value_maps"]
    definitions = []
    for field, label in [("important_omission", "Clinically important omission"),
                         ("incorrect_information", "Incorrect information")]:
        mapped = ratings[field].map(value_maps[field])
        definitions.append((label, mapped.eq(1)))
    for category, label in [("direct_use", "Readiness: direct use"),
                            ("minor_revision", "Readiness: minor revision"),
                            ("major_revision", "Readiness: major revision")]:
        mapped = ratings["readiness"].map(value_maps["readiness"])
        definitions.append((label, mapped.eq(category)))
    for category in ("B", "C"):
        mapped = ratings["ncc_merp"].map(value_maps["ncc_merp"])
        definitions.append((f"NCC MERP {category}", mapped.eq(category)))
    rows = []
    for label, positive in definitions:
        positive = positive.fillna(False).astype(bool)
        video_counts = positive.groupby(ratings.video_id).sum()
        rows.append({
            "outcome": label,
            "positive_rating_n": int(positive.sum()),
            "rating_denominator": int(positive.notna().sum()),
            "rating_percent": 100 * float(positive.mean()),
            "videos_with_at_least_1_positive_rater": int(video_counts.ge(1).sum()),
            "videos_with_at_least_2_positive_raters": int(video_counts.ge(2).sum()),
            "videos_with_3_positive_raters": int(video_counts.eq(3).sum()),
            "unique_videos_n": int(video_counts.size),
        })
    result = pd.DataFrame(rows)
    omission = result.loc[result.outcome.eq("Clinically important omission")].iloc[0]
    if (omission.positive_rating_n, omission.videos_with_at_least_1_positive_rater,
            omission.videos_with_at_least_2_positive_raters, omission.videos_with_3_positive_raters) != (9, 6, 3, 0):
        raise ValueError("Omission rating/video counts did not reproduce 9/60 and 6/3/0.")
    result.to_csv(PACKAGE_ROOT / "results/supp_table_9_concerns_readiness.csv", index=False)


def _publication_table2(source_path: Path) -> None:
    source = pd.read_csv(source_path)
    source_rows = {row.measure: row for row in source.itertuples(index=False)}
    specifications = [
        ("Modified drafts", "revision_required", 62),
        ("Approved unchanged", "approved_unchanged", 62),
        ("Final pharmacist approval", "Final Approved", 62),
        ("Review cycles among modified drafts", "review_cycles_among_revised_median", 34),
        ("Clinical or safety wording modified", "Safety Wording Changed", 34),
        ("Medication selection modified", "Medication Changed", 34),
        ("Individualized reminder modified", "Reminder Changed", 34),
        ("Factual or clinical content modified", "strict_factual_or_clinical_correction", 34),
        ("Medication image modified", "Image Changed", 34),
    ]
    rows = []
    for label, key, denominator in specifications:
        item = source_rows[key]
        if key == "review_cycles_among_revised_median":
            rows.append({"outcome": label, "numerator": pd.NA, "denominator": denominator,
                         "percent": pd.NA, "median": item.value, "iqr_lower": item.q1, "iqr_upper": item.q3})
        else:
            count = int(item.count)
            rows.append({"outcome": label, "numerator": count, "denominator": denominator,
                         "percent": 100 * count / denominator, "median": pd.NA, "iqr_lower": pd.NA, "iqr_upper": pd.NA})
    output = PACKAGE_ROOT / "results/table2_pharmacist_oversight.csv"
    pd.DataFrame(rows).to_csv(output, index=False)


def _supplementary_ratings(config: dict) -> None:
    matrix_name = config["inputs"].get("pharmacist_rating_matrix")
    source = ((common.ROOT / config["data_root"] / matrix_name).resolve() if matrix_name
              else PACKAGE_ROOT.parent / "pharmacist_rating_video_level_audit/02_video_rater_matrix.csv")
    if not source.exists():
        raise FileNotFoundError("Authorized video-level pharmacist rating source is unavailable.")
    ratings = pd.read_csv(source)
    videos = sorted(ratings.video_id.astype(str).unique())
    raters = sorted(ratings.rater_id.astype(str).unique())
    if len(videos) != 20 or len(raters) != 3 or len(ratings) != 60:
        raise ValueError("Supplementary rating source is not a complete 20 by 3 matrix.")
    vmap = {value: f"V{index:02d}" for index, value in enumerate(videos, 1)}
    rmap = {value: f"R{index}" for index, value in enumerate(raters, 1)}
    columns = ["video_id", "rater_id", "clinical_accuracy", "treatment_benefit_completeness",
               "risk_information_completeness", "overall_clinical_quality", "overall_usability",
               "medication_record_fidelity", "personalization", "clinically_important_omission",
               "incorrect_information", "ncc_merp_category", "readiness"]
    safe = ratings[columns].copy()
    safe["video_id"] = safe.video_id.astype(str).map(vmap)
    safe["rater_id"] = safe.rater_id.astype(str).map(rmap)
    safe = safe.rename(columns={column: f"item_{index:02d}" for index, column in enumerate(columns[2:], 5)})
    pemat = _pemat_items_by_rating(config)
    pemat["video_id"] = pemat.video_id.astype(str).map({value: f"V{index:02d}" for index, value in
                                                        enumerate(sorted(pemat.video_id.astype(str).unique()), 1)})
    safe = safe.merge(pemat, on=["video_id", "rater_id"], how="left", validate="1:1")
    if safe[[f"item_{number:02d}" for number in range(1, 5)]].isna().any().any():
        raise ValueError("Items 1-4 could not be aligned with the rating matrix; no values were guessed.")
    safe = safe[["video_id", "rater_id", *[f"item_{number:02d}" for number in range(1, 16)]]]
    safe = safe.sort_values(["video_id", "rater_id"]).reset_index(drop=True)
    safe.to_csv(PACKAGE_ROOT / "supplementary_data/Supplementary_Data_1.csv", index=False)


def _pemat_items_by_rating(config: dict) -> pd.DataFrame:
    """Items 1-4 (agree / disagree / not present in this video) per video and rater, coded labels only."""
    from src.common import normalize_ids
    labels = {"同意": "agree", "不同意": "disagree", "本片不涉及此元素": "not present in this video"}
    pcfg = config["pharmacist_evaluation"]
    frames = []
    for item in config["inputs"]["pharmacist_files"]:
        raw = pd.read_excel((common.ROOT / config["data_root"] / item["workbook"]).resolve(), sheet_name=item["sheet"])
        id_column = [column for column in raw.columns if pcfg["video_id_column_pattern"] in str(column)]
        id_column = id_column[0] if id_column else raw.columns[2 if "電子郵件地址" in raw.columns else 1]
        frame = pd.DataFrame({"video_id": normalize_ids(raw[id_column], "pharmacist_" + item["rater_id"],
                                                        pcfg.get("id_prefixes", [])),
                              "rater_id": item["rater_id"]})
        for number in range(1, 5):
            matches = [column for column in raw.columns if str(column).strip().startswith(f"{number}.")]
            if len(matches) != 1:
                raise ValueError("PEMAT item columns must be uniquely identifiable; no result was guessed.")
            answer = raw[matches[0]].astype("string").str.strip()
            if not answer.isin(list(labels) + list(labels.values())).all():
                raise ValueError("PEMAT contains an unmapped response option.")
            frame[f"item_{number:02d}"] = answer.replace(labels)
        frames.append(frame)
    result = pd.concat(frames, ignore_index=True)
    understand = result[["item_01", "item_02", "item_03"]].stack()
    action = result["item_04"]
    if ((understand == "agree").sum(), understand.isin(["agree", "disagree"]).sum(),
            (action == "agree").sum(), action.isin(["agree", "disagree"]).sum()) != (170, 171, 53, 54):
        raise ValueError("Items 1-4 did not reproduce 170/171 and 53/54.")
    return result


def _run_manifest(config_path: Path, config: dict, status: str, started: datetime) -> None:
    files = {}
    aliases = [
        ("baseline", "baseline_workbook"), ("resident_questionnaire", "resident_questionnaire_workbook"),
        ("revision_tracking", "revision_workbook"), ("counseling_time", "enrollment_workbook"),
    ]
    for alias, key in aliases:
        path = common.data_path(config, key)
        files[alias] = _sha256(path)
    for index, item in enumerate(config["inputs"].get("pharmacist_files", []), 1):
        path = (common.ROOT / config["data_root"] / item["workbook"]).resolve()
        files[f"pharmacist_form_{index}"] = _sha256(path)
    if config["inputs"].get("pharmacist_rating_matrix"):
        path = (common.ROOT / config["data_root"] / config["inputs"]["pharmacist_rating_matrix"]).resolve()
        files["pharmacist_video_rating_matrix"] = _sha256(path)
    else:
        path = PACKAGE_ROOT.parent / "pharmacist_rating_video_level_audit/02_video_rater_matrix.csv"
        if path.exists():
            files["pharmacist_video_rating_matrix"] = _sha256(path)
    try:
        config_bytes = yaml.safe_dump(config, sort_keys=True, allow_unicode=True).encode()
        config_hash = hashlib.sha256(config_bytes).hexdigest()
    except Exception:
        config_hash = "unavailable"
    outputs = {str(path.relative_to(PACKAGE_ROOT)): _sha256(path) for path in PACKAGE_ROOT.rglob("*")
               if path.is_file() and path.parent.name in {"results", "figures", "supplementary_data"}}
    packages = {"pandas": pd.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
                "statsmodels": statsmodels.__version__, "PyYAML": yaml.__version__,
                "matplotlib": "not installed; Figure 5 generated as SVG with the standard library"}
    code_hashes = {str(path.relative_to(PACKAGE_ROOT)): _sha256(path)
                   for path in [PACKAGE_ROOT / "analysis/run_publication_analysis.py",
                                *sorted((PACKAGE_ROOT / "analysis/src").glob("*.py"))]}
    payload = {
        "status": status, "started_at_utc": started.isoformat(), "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0], "platform": platform.platform(), "packages": packages,
        "inputs_sha256": files, "controlled_configuration_sha256": config_hash,
        "input_paths_recorded": False, "participant_mapping_recorded": False,
        "analysis_code_sha256": code_hashes,
        "outputs_sha256": outputs, "analysis_script": "analysis/run_publication_analysis.py",
    }
    (PACKAGE_ROOT / "manifest/analysis_run_manifest.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ANALYSIS_ROOT / "analysis_config.yaml",
                        help="Path to the private controlled-data configuration; do not include it in the public release.")
    args = parser.parse_args()
    started = datetime.now(timezone.utc)
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    common.ROOT = ANALYSIS_ROOT
    common.set_output_root(PACKAGE_ROOT / "_temporary_analysis_output")
    for folder in ("tables", "figures", "logs", "manuscript_numbers"):
        (Path(common.OUTPUT_ROOT) / folder).mkdir(parents=True, exist_ok=True)
    status = "failed"
    try:
        validate_data(config, stop_on_error=True)
        tasks = [make_table1, analyze_counseling_time, sensitivity_models, analyze_resident_questionnaire,
                 summarize_pharmacist_evaluation, analyze_interrater, analyze_matched, analyze_pharmacist_oversight]
        for task in tasks:
            task(config)
        # Copy only aggregate outputs to the release results directory.
        temp_tables = Path(common.OUTPUT_ROOT) / "tables"
        for source in temp_tables.glob("*.csv"):
            output_names = {
                "supp_table_s1_sensitivity.csv": "supp_table_11_counseling_time_models.csv",
                "supp_table_s2_interrater.csv": "supp_table_10_interrater.csv",
                "supp_table_s3_matched.csv": "resident_pharmacist_correlation.csv",
            }
            target = PACKAGE_ROOT / "results" / output_names.get(source.name, source.name)
            if source.name == "pharmacist_evaluation.csv":
                frame = pd.read_csv(source)
                if "category" in frame.columns:
                    normalized = frame.category.astype("string").str.lower()
                    # Keep these Chinese fragments to recognize exact source-form categories.
                    category_values = np.select(
                        [normalized.str.contains("not applicable|無適用", regex=True, na=False),
                         normalized.str.fullmatch("a類.*|a", na=False),
                         normalized.str.fullmatch("b類.*|b", na=False),
                         normalized.str.fullmatch("c類.*|c", na=False),
                         normalized.str.contains("直接|direct_use", regex=True, na=False),
                         normalized.str.contains("小幅|minor_revision", regex=True, na=False),
                         normalized.str.contains("重大|major_revision", regex=True, na=False)],
                        ["NA", "A", "B", "C", "direct_use", "minor_revision", "major_revision"],
                        default="",
                    )
                    frame["category"] = pd.Series(category_values, index=frame.index).replace("", pd.NA)
                frame.to_csv(target, index=False)
            else:
                shutil_copy(source, target)
        _publication_table2(Path(common.OUTPUT_ROOT) / "tables/table2_pharmacist_oversight.csv")
        _pharmacist_cluster_bootstrap(config)
        _concerns_readiness(config)
        _time_analyses(config)
        _questionnaire_figure(config)
        _pemat(config)
        _supplementary_ratings(config)
        status = "success"
    finally:
        _run_manifest(config_path, config, status, started)
        temp = PACKAGE_ROOT / "_temporary_analysis_output"
        if temp.exists():
            import shutil
            shutil.rmtree(temp)
    print(f"Analysis status: {status}")
    return 0 if status == "success" else 1


def shutil_copy(source: Path, target: Path) -> None:
    import shutil
    shutil.copyfile(source, target)


if __name__ == "__main__":
    raise SystemExit(main())
