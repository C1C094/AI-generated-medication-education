# Analysis code

`run_publication_analysis.py` is the entry point for controlled-data reanalysis. It validates inputs before generating Table 1, Table 2, counseling-time primary and sensitivity analyses, questionnaire results, pharmacist ratings and inter-rater reliability, matched analyses, PEMAT-like summaries, Figure 5, and Supplementary Data 1.

Use a private configuration file to specify controlled filenames, source columns, and sequence assignments. The public `analysis_config.yaml` is only a template. The analysis does not write participant-ID normalization records; external input paths remain in memory and are not stored in the manifest.

Models code `video_first=1` for the video-first sequence. The primary adjusted model is `log(minutes) ~ video_first + concurrent medication count`, fitted by OLS with HC3 standard errors. The expanded model adds an education indicator and chronic-diagnosis count. Supporting models include median regression, raw-minute OLS with HC3 standard errors, and a Gamma GLM with log link.
