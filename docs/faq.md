# FAQ & limitations

### Why did my integer column get excluded or treated as a category?

Integers often aren't quantities: IDs, zip codes, product codes, flags, rating
scales. corrlens flags these and tells you why (`schema.review()`). If it is
wrong, fix it with `schema.set("col", "numeric")`.

### Why is everything significant?

With large n, even tiny effects reach significance. Look at the `strength`
column. The summary separates "significant and meaningful" from "significant but
negligible".

### Why is nothing significant?

Possible causes: a small sample (see the `n` column), many columns (a stricter
correction is needed for each test), or no real relationships. Try
`correction="none"` only for exploration, and never report those p-values as
confirmatory.

### Why Spearman instead of Pearson for my numbers?

At least one variable failed the normality check or had more than 1 % extreme
outliers. The reason is in `why_this_test`, and Pearson's r is still available in
`report.results[i].secondary["pearson_r"]`.

### Can I force a particular test?

Not in v0.1. Use the secondary statistics, or call scipy directly on the pair.
A `methods=` option is on the roadmap.

### Does corrlens change my DataFrame?

No. `convert()` and `report.clean_df` return a new, typed copy; the original is
untouched.

### Does corrlens handle missing values?

Yes. By default each pair uses the rows where both values are present, and `n`
is reported per pair. `missing="listwise"` uses only fully complete rows (falling
back to pairwise if too few remain), and `missing="impute"` fills with the median or
mode. See [Cleaned data & missing values](cleaning.md).

### Does it find causal relationships?

No. All tests are pairwise associations. A confounder can create an association
between two variables that don't affect each other, or hide a real one.

### Is the result reproducible?

Yes. Sampling (`random_state`) and Monte Carlo p-values use fixed seeds. Save the
schema with `to_json()` so type decisions are reproducible too.

## Known limitations

* Type detection is heuristic. Always review flagged columns before reporting
  results.
* Only pairwise tests; no partial correlation or adjustment for covariates.
* Data must fit in memory.
* Datetime columns are excluded rather than converted to features.
* Measurement uncertainties and censored values (upper and lower limits) are not
  modelled.
* Heatmaps are static images (matplotlib).

## Roadmap

* Sentinel-value detection (`-99`, `9999`, …) with review
* Partial correlation (control for chosen covariates)
* `methods=` option to force or add tests
* Datetime feature extraction (year, month, weekday, elapsed time)
* Interactive HTML heatmaps with hover details
* Chunked / Dask back end for out-of-memory data
* Uncertainty-aware correlation for measurement errors; survival-analysis
  methods for censored data
