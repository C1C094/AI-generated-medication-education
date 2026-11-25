# Where errors arise in AI-generated medication education: analysis code

Analysis code, aggregate results, and a synthetic workflow demonstration for:

> Chen Y-C, Hsieh P-H, Yeh J-Z, et al. Where errors arise in AI-generated medication education: a real-world evaluation in long-term care. Manuscript under review.

Archived release: https://doi.org/10.5281/zenodo.[DOI]

## Contents and exclusions

This package contains the study analysis code, aggregate results, and a synthetic demonstration with no participant identifiers. It excludes source workbooks, enrollment records, participant crosswalks, free-text comments, videos, production-generation code, study prompts, licensed material, medication photographs, and the private configuration file. Participant-level data are available only as described in the manuscript's Data availability statement.

## Requirements

- Python 3.12
- Pinned packages in `requirements.txt`
- Reanalysis requires institutionally authorized controlled data and a private configuration file.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run the analysis

Place authorized workbooks in `data/` and specify filenames, worksheets, source columns, sequence assignments, and approved data corrections in a private configuration file. Controlled data and the private configuration are not part of this release.

```bash
python analysis/run_publication_analysis.py --config /path/to/private_analysis_config.yaml
```

Tables are written to `results/`, figures to `figures/`, and the run record to `manifest/analysis_run_manifest.json`. The manifest stores input hashes, package versions, and output hashes, but no input paths or participant-level identifiers.

## Code-to-manuscript map

| Code/output | Manuscript component |
|---|---|
| `analysis/src/baseline.py`; `results/table1_baseline.csv` | Table 1 |
| `analysis/src/pharmacist_review.py`; `results/table2_review_modifications.csv` | Review outcomes and modification categories (Table 2, pre-release section; Supplementary Table S4) |
| `analysis/src/pharmacist_evaluation.py`; `analysis/src/pharmacist_video_level.py`; `results/pharmacist_evaluation.csv`; `results/pharmacist_pemat_summary.csv` | Independent evaluation of released videos (Table 3; Supplementary Figure S2) |
| `results/supp_table_9_concerns_readiness.csv` | Supplementary Table S9 |
| `analysis/src/interrater.py`; `results/supp_table_10_interrater.csv` | Supplementary Table S10 |
| `analysis/src/counseling_time.py`; `results/counseling_time_primary.csv` | Unadjusted counseling-time comparison (Results, Workflow integration; Figure 3) |
| `analysis/run_publication_analysis.py`; `results/supp_table_11_counseling_time_models.csv` | Adjusted and sensitivity models (Supplementary Table S11) |
| `analysis/src/resident_questionnaire.py`; `results/resident_questionnaire_by_sequence.csv` | Resident questionnaire (Supplementary Table S6) |
| `analysis/src/matched_analysis.py`; `results/resident_pharmacist_correlation.csv` | Resident–pharmacist correlations (Results, Resident acceptability) |
| `Supplementary_Data_S1.csv` | Supplementary Data S1 |

Attribution of modifications to pipeline components (Table 2, component columns) was performed manually by the investigators from before–after review records and the retained source of each field, as described in the Methods, and is not reproduced by this code.

## Statistical definitions

Counseling time was compared with `scipy.stats.mannwhitneyu` using its default two-sided asymptotic method, including tie and continuity corrections; the sample order is counseling-first followed by video-first. The CSV also retains an exact conditional permutation result with ties. Rank-biserial correlation is oriented counseling-first minus video-first, so a positive estimate indicates longer times in the counseling-first sequence.

The Hodges–Lehmann shift is the median of all pairwise video-first minus counseling-first differences; its percentile bootstrap resamples within each sequence for 20,000 iterations (seed 20261025). Model P values use the standard errors specified for each model; quantile regression uses the statsmodels default asymptotic robust covariance. CSV files retain full-precision estimates and P values.

Confidence intervals for pharmacist quality scores use a video-cluster bootstrap in which videos are sampled with replacement and all 3 ratings of each selected video are retained (20,000 iterations; seed 20261006). For the 4 statements adapted from PEMAT-A/V, percentages are endorsed responses divided by applicable responses; responses marked "not present in this video" are excluded from the denominator. Questionnaire 95% CIs use the t distribution; between-sequence questionnaire comparisons are exploratory and not adjusted for multiple comparisons.

Inter-rater reliability for continuous items is reported as ICC(2,1) with ANOVA-based 95% CIs. Categorical response labels in `supp_table_10_interrater.csv` are translated to English for display; the response mapping and agreement calculations are unchanged.

`Supplementary_Data_S1.csv` contains 60 pharmacist ratings with videos recoded as V01–V20 and raters as R1–R3, covering items 1–15 (items 1–4 coded as agree, disagree, or not present in this video). Source rating workbooks and all crosswalks are excluded.

## Synthetic demonstration

`python synthetic_demo/demo.py --mock` runs a local mock using entirely fictional inputs. It makes no API calls or external connections and does not represent the study's production generation system.

## License and contact

Code is released under the [LICENSE] license. Questions: corresponding authors (see manuscript).
