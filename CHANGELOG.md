# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.2.1] - 2026-11-29

### Changed
- README: simplified the author section.

## [0.2.0] - 2026-11-29

### Changed
- `Report.to_html()` opens the written report in a new browser tab when run in a
  Jupyter notebook (`open_browser=` to control it; `CORRLENS_NO_BROWSER=1` to disable),
  and no longer dumps the raw HTML into the notebook output. It still returns the HTML
  string, now an `HTMLReport` with `.path` and `.open()`.

### Added
- `Report.show()`: open the HTML report in a browser tab without choosing a file name.

## [0.1.0] - 2026-11-22

### Added
- Semantic type detection (`detect`) with confidence scores, reasons and review flags:
  numbers stored as text, boolean text, dates, free text, IDs, zip/postal and other codes,
  bitmask/quality flags, years, rating scales (ordinal), constants and empty columns.
- Editable `Schema`: `review`, `set`, `drop`, `confirm`, `interactive_review`, JSON save/load.
- Automatic test selection for every pair: Pearson / Spearman / Kendall; chi-square /
  Fisher's exact / Monte Carlo chi-square; Welch's t / Mann-Whitney U; ANOVA / Kruskal-Wallis.
- Effect sizes on a common 0–1 strength scale; bias-corrected Cramér's V; Theil's U.
- Benjamini–Hochberg and Bonferroni correction.
- `Report` with summary, findings table, p-value matrix, three heatmaps, HTML and CSV export.
- `corrlens` command-line tool (CSV, TSV, Parquet, Excel, FITS).
- `convert()` and `Report.clean_df`: a typed copy of the data (`float64`, `category`,
  ordered `category`, `boolean`, `datetime64`, `string`) with a change report; never imputes.
- `missing=` option for `analyze()`: `pairwise` (default), `listwise` (falls back to pairwise
  when fewer than `min_rows` complete rows remain) and `impute` (median / mode, clearly reported).
- CLI options `--missing` and `--clean-out`.
- Row sampling for large datasets; accepts astropy / polars / pyarrow tables.
