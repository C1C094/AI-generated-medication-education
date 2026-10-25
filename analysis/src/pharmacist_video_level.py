"""Video-level pharmacist rating analysis: ICC(2,1) confidence intervals and video-cluster bootstrap."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


DEFAULT_DOMAINS = {
    "clinical_accuracy": "Clinical accuracy",
    "treatment_benefit_completeness": "Treatment-benefit completeness",
    "risk_information_completeness": "Risk-information completeness",
    "overall_clinical_quality": "Overall clinical quality",
    "overall_usability": "Overall usability",
    "medication_record_fidelity": "Medication-record fidelity",
    "personalization": "Personalization",
}


def read_rating_matrix(path: str | Path) -> pd.DataFrame:
    """Read a de-identified long-format rating file and validate the complete video-by-rater matrix."""
    data = pd.read_csv(path)
    required = {"video_id", "rater_id", *DEFAULT_DOMAINS}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Input is missing required columns: {', '.join(sorted(missing))}")
    if data[["video_id", "rater_id"]].isna().any().any():
        raise ValueError("video_id and rater_id must not be missing.")
    if data.duplicated(["video_id", "rater_id"]).any():
        raise ValueError("Duplicate rating found for a video-rater pair.")
    if data["rater_id"].nunique() != 3:
        raise ValueError("Input must contain exactly three raters.")
    counts = data.groupby("video_id")["rater_id"].nunique()
    if len(counts) != 20 or not counts.eq(3).all() or len(data) != 60:
        raise ValueError("Input must contain 20 videos, three raters per video, and 60 ratings total.")
    rater_sets = data.groupby("video_id")["rater_id"].agg(lambda values: frozenset(values))
    if rater_sets.nunique() != 1:
        raise ValueError("The set of raters is inconsistent across videos.")
    for domain in DEFAULT_DOMAINS:
        values = pd.to_numeric(data[domain], errors="coerce")
        if values.isna().any() or not values.between(1, 5).all():
            raise ValueError(f"{domain} must be complete and within the range 1 to 5.")
        data[domain] = values
    return data


def icc_2_1_with_ci(wide: np.ndarray) -> tuple[float, float, float]:
    """Calculate two-way random-effects, absolute-agreement, single-measure ICC(2,1) and ANOVA CI."""
    y = np.asarray(wide, dtype=float)
    if y.ndim != 2 or y.shape[0] < 2 or y.shape[1] < 2 or not np.isfinite(y).all():
        raise ValueError("ICC input must be a complete numeric video-by-rater matrix.")
    n, k = y.shape
    grand = y.mean()
    row_means = y.mean(axis=1)
    col_means = y.mean(axis=0)
    ms_rows = k * np.square(row_means - grand).sum() / (n - 1)
    ms_cols = n * np.square(col_means - grand).sum() / (k - 1)
    residual = y - row_means[:, None] - col_means[None, :] + grand
    ms_error = np.square(residual).sum() / ((n - 1) * (k - 1))
    denominator = ms_rows + (k - 1) * ms_error + k * (ms_cols - ms_error) / n
    icc = (ms_rows - ms_error) / denominator if denominator else np.nan

    f_j = ms_cols / ms_error if ms_error > 0 else np.inf
    numerator = (k - 1) * (n - 1) * (
        k * icc * f_j + n * (1 + (k - 1) * icc) - k * icc
    ) ** 2
    denominator_v = (n - 1) * k**2 * icc**2 * f_j**2 + (
        n * (1 + (k - 1) * icc) - k * icc
    ) ** 2
    degrees = numerator / denominator_v if denominator_v > 0 else np.inf
    f_upper = stats.f.ppf(0.975, n - 1, degrees)
    f_lower = stats.f.ppf(0.975, degrees, n - 1)
    common = k * ms_cols + (k * n - k - n) * ms_error
    lower = n * (ms_rows - f_upper * ms_error) / (
        f_upper * common + n * ms_rows
    )
    upper = n * (f_lower * ms_rows - ms_error) / (
        common + n * f_lower * ms_rows
    )
    return float(icc), float(lower), float(upper)


def analyze(
    data: pd.DataFrame,
    *,
    bootstrap_iterations: int = 20_000,
    random_seed: int = 2_026_1006,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate video-cluster bootstrap mean intervals and ICC(2,1) intervals."""
    if bootstrap_iterations < 1:
        raise ValueError("bootstrap_iterations must be greater than zero.")
    rng = np.random.default_rng(random_seed)
    videos = sorted(data["video_id"].unique())
    score_rows = []
    icc_rows = []
    for column, label in DEFAULT_DOMAINS.items():
        wide = data.pivot(index="video_id", columns="rater_id", values=column)
        wide = wide.reindex(index=videos, columns=sorted(data["rater_id"].unique()))
        matrix = wide.to_numpy(dtype=float)

        # Resample complete videos and retain all three ratings for each selected video.
        sampled_video_indexes = rng.integers(0, len(videos), size=(bootstrap_iterations, len(videos)))
        bootstrap_means = matrix[sampled_video_indexes, :].mean(axis=(1, 2))
        video_means = matrix.mean(axis=1)
        t_critical = stats.t.ppf(0.975, len(video_means) - 1)
        half_width = t_critical * stats.sem(video_means)
        score_rows.append({
            "domain": label,
            "rating_n": int(matrix.size),
            "unique_video_n": len(videos),
            "rating_level_mean": matrix.mean(),
            "rating_level_SD": matrix.std(ddof=1),
            "cluster_bootstrap_mean": bootstrap_means.mean(),
            "bootstrap_95CI_lower": np.quantile(bootstrap_means, 0.025),
            "bootstrap_95CI_upper": np.quantile(bootstrap_means, 0.975),
            "bootstrap_iterations": bootstrap_iterations,
            "random_seed": random_seed,
            "video_mean_mean": video_means.mean(),
            "video_mean_95CI_lower": video_means.mean() - half_width,
            "video_mean_95CI_upper": video_means.mean() + half_width,
        })
        estimate, lower, upper = icc_2_1_with_ci(matrix)
        icc_rows.append({
            "outcome": label,
            "statistic": "ICC(2,1)",
            "estimate": estimate,
            "ci95_lower": lower,
            "ci95_upper": upper,
            "videos_n": len(videos),
            "raters_n": matrix.shape[1],
        })
    return pd.DataFrame(score_rows), pd.DataFrame(icc_rows)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", help="Controlled, de-identified long-format video-by-rater CSV")
    parser.add_argument("--output-dir", default="outputs/pharmacist_video_level")
    parser.add_argument("--iterations", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=2_026_1006)
    args = parser.parse_args()
    input_path = Path(args.input_csv)
    data = read_rating_matrix(input_path)
    scores, reliability = analyze(data, bootstrap_iterations=args.iterations, random_seed=args.seed)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    score_path = output / "pharmacist_video_level_cluster_bootstrap.csv"
    icc_path = output / "pharmacist_video_level_icc_2_1.csv"
    scores.to_csv(score_path, index=False)
    reliability.to_csv(icc_path, index=False)

    def sha256(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    packages = {}
    for package in ("numpy", "pandas", "scipy"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = "not installed"
    manifest = {
        "analysis": "pharmacist_video_level_reanalysis",
        "analysis_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "success",
        "python": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "input_sha256": sha256(input_path),
        "input_rows": len(data),
        "video_count": int(data["video_id"].nunique()),
        "rater_count": int(data["rater_id"].nunique()),
        "bootstrap_iterations": args.iterations,
        "random_seed": args.seed,
        "icc_method": "two-way random effects, absolute agreement, single measure (ICC(2,1)); ANOVA-based 95% CI",
        "bootstrap_method": "resample videos with replacement, retaining all three ratings per sampled video; percentile 95% CI",
        "analysis_script_sha256": sha256(Path(__file__).resolve()),
        "outputs": {
            score_path.name: sha256(score_path),
            icc_path.name: sha256(icc_path),
        },
        "input_path_recorded": False,
    }
    (output / "pharmacist_video_level_run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
