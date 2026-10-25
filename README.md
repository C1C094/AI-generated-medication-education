# Supplementary Code

This package contains the study analysis code, aggregate results, and a synthetic demonstration with no participant identifiers. Controlled source data and private configuration files are not included. The package excludes source workbooks, enrollment records, participant crosswalks, free-text comments, videos, production-generation code, study prompts, licensed material, and medication photographs.

## Requirements

- Python 3.12
- Install the pinned packages in `requirements.txt`.
- Reanalysis requires institutionally authorized controlled data and a private configuration file.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run the analysis

Place authorized workbooks in `data/` and use a private configuration file to specify filenames, worksheets, source columns, sequence assignments, and approved data corrections. Do not add controlled data or the private configuration to the public release.

```bash
python analysis/run_publication_analysis.py --config /path/to/private_analysis_config.yaml
```

Tables are written to `results/`, figures to `figures/`, and the run record to `manifest/analysis_run_manifest.json`. The manifest stores input hashes, package versions, and output hashes, but no input paths or participant-level identifiers.

## Code-to-manuscript map

| Code/output | Manuscript component |
|---|---|
| `analysis/src/baseline.py`; `results/table1_baseline.csv` | Table 1: baseline characteristics |
| `analysis/src/counseling_time.py`; `results/counseling_time_primary.csv` | Unadjusted counseling-time comparison |
| `analysis/run_publication_analysis.py`; `results/supp_table_11_counseling_time_models.csv` | Adjusted and sensitivity counseling-time models |
| `analysis/src/resident_questionnaire.py`; `results/resident_questionnaire_by_sequence.csv`; `figures/Figure_5_questionnaire_domains.svg` | Resident questionnaire domains by sequence and Figure 5 |
| `analysis/src/pharmacist_evaluation.py`; `results/pharmacist_evaluation.csv`; `results/pharmacist_pemat_summary.csv` | Pharmacist quality ratings, video-cluster bootstrap intervals, and PEMAT-like percentages |
| `results/supp_table_9_concerns_readiness.csv` | Rating-level safety/readiness counts and video-level positive-rating counts |
| `analysis/src/pharmacist_oversight.py`; `results/table2_pharmacist_oversight.csv` | Table 2: pharmacist oversight |
| `analysis/src/interrater.py`; `results/supp_table_10_interrater.csv` | Inter-rater reliability |
| `analysis/src/matched_analysis.py`; `results/resident_pharmacist_correlation.csv` | Exploratory resident–pharmacist correlations |
| `analysis/src/pharmacist_video_level.py`; `results/pharmacist_evaluation.csv` | Video-cluster bootstrap implementation |

## Statistical definitions

The manuscript counseling-time comparison uses `scipy.stats.mannwhitneyu` with its default two-sided asymptotic method, including tie and continuity corrections. The sample order is counseling-first followed by video-first. The CSV also retains a separate exact conditional permutation result with ties. Rank-biserial correlation is oriented counseling-first minus video-first, so a positive estimate indicates longer times in the counseling-first group.

The Hodges–Lehmann shift is the median of all pairwise video-first minus counseling-first differences. Its percentile bootstrap independently resamples within each group for 20,000 iterations with seed 20261025. Model P values use the standard errors specified for each model; QuantReg uses the statsmodels default asymptotic robust covariance. CSV files retain full-precision estimates and P values.

Pharmacist quality-score confidence intervals use a video-cluster bootstrap: videos are sampled with replacement, retaining all three ratings for each selected video, for 20,000 iterations with seed 20261006. PEMAT-like percentages use positive responses divided by positive plus negative responses; not-applicable responses are excluded from the denominator. Questionnaire group mean 95% CIs use the t distribution; Mann–Whitney questionnaire comparisons are exploratory and are not adjusted for multiple comparisons.

Continuous inter-rater reliability is reported as ICC(2,1), with ANOVA-based 95% confidence intervals. Categorical response labels in `supp_table_10_interrater.csv` are translated to English for display; the underlying response mapping and agreement calculations are unchanged.

`Supplementary_Data_1.csv` contains 60 pharmacist ratings with videos recoded as V01–V20 and raters as R1–R3; it includes items 1–15 (items 1–4 coded as agree, disagree, or not present in this video). Source rating workbooks and all crosswalks are excluded.

## Synthetic demonstration

Run `synthetic_demo/demo.py --mock` for a local mock using entirely fictional inputs. It makes no API calls or external connections and does not represent the study's production generation system.

## License and scope

The MIT license applies only to original code included in this package. Third-party and controlled study data are outside its scope. The public materials provide an analysis implementation and a synthetic demonstration; they should not be described as the exact generation system used for each study run.
