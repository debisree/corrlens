# Outputs

`corrlens.analyze()` returns a `Report`. Everything below is a property or
method of that object.

```python
report = corrlens.analyze(df, schema)
```

## Summary

```python
print(report.summary())        # or just: report
print(report.summary(top=20))  # list more findings
```

The summary has these sections:

1. **Header:** rows (and how many were sampled), columns analysed, pairs tested,
   correction method, missing-value strategy, excluded columns, and a warning if
   any column types were never confirmed (or values were imputed).
2. **Counts:** how many pairs are significant, and how many of those have at
   least a weak effect.
3. **Key findings:** interpretation sentences for the strongest significant,
   non-negligible pairs.
4. **Possible redundancy:** pairs with |effect| ≥ 0.95.
5. **Significant but negligible:** how many results are probably artefacts of
   large n.
6. **Assumption warnings:** from individual tests.
7. **Data preparation notes:** sampling, rare-level merging and similar changes.

## Findings table

```python
report.findings      # every tested pair
report.significant   # only significant pairs
```

A pandas DataFrame, sorted with significant pairs first, then by effect size.

| Column | Meaning |
|---|---|
| `var1`, `var2` | the pair. For categorical ↔ numeric pairs, `var1` is the categorical one |
| `types` | semantic types, e.g. `binary–numeric` |
| `test` | primary test used |
| `statistic` | test statistic (r, ρ, τ, χ², t, U, F, H, or the odds ratio for Fisher) |
| `effect_measure` | name of the effect size |
| `effect` | effect size; signed for correlations, otherwise ≥ 0 |
| `strength` | negligible / weak / moderate / strong / very strong |
| `p_value` | raw p-value |
| `p_adj` | p-value after multiple-testing correction |
| `significant` | `p_adj < alpha` |
| `n` | rows used for this pair (complete cases) |
| `why_this_test` | reason the test was chosen |
| `warnings` | assumption warnings, `;`-separated |
| `interpretation` | plain-language sentence |

Secondary statistics (Pearson r, Spearman ρ, Kendall τ, Theil's U, Cohen's d,
η², χ² and so on) are in the raw results:

```python
for r in report.results:
    print(r.var1, r.var2, r.secondary)
```

## p-value matrix

```python
report.pvalue_matrix()                 # adjusted p-values, square, symmetric
report.pvalue_matrix(adjusted=False)   # raw p-values
```

Cells for pairs that could not be tested (for example, too few complete rows)
are `NaN`.

## Effect-size matrices

```python
mats = report.matrices()
effect, padj = mats["numeric"]       # numeric × numeric (signed coefficients)
effect, padj = mats["categorical"]   # categorical × categorical (Cramér's V)
effect, padj = mats["mixed"]         # categorical rows × numeric columns (|r| / η / ε)
```

A family is missing if the data has fewer than two columns of that kind.

## Heatmaps

```python
figs = report.plot()              # dict of matplotlib Figures
fig = report.plot("numeric")      # one Figure
report.save_plots("myprefix")     # myprefix_numeric_heatmap.png, ...
```

Design choices:

* **Three separate heatmaps.** A correlation coefficient, Cramér's V and η are
  on different scales, so putting them on one colour scale would mislead.
* **Numeric:** diverging blue ← grey → red from −1 to +1, lower triangle only.
* **Categorical and mixed:** single-hue blue from 0 to 1.
* **Non-significant cells are hatched and faded.** Stars mark adjusted
  p < .05 / .01 / .001.
* Values are printed in cells when the matrix has ≤ 400 cells.

The figures are ordinary matplotlib objects, so you can restyle or resave them:

```python
fig = report.plot("numeric")
fig.savefig("numeric.pdf")
```

## Exports

```python
report.to_html("report.html")   # self-contained file (images embedded); opens in a browser tab in notebooks
report.show()                   # just look at it: temp file, opened in a browser tab
report.to_csv("findings.csv")   # the findings table
report.schema.to_json("schema.json")
```

The HTML report contains the summary, all heatmaps, the full findings table
(significant rows highlighted), the adjusted p-value matrix and the
column-type table. It is a single file with no external dependencies, so you can
email it or attach it to a ticket.

In a Jupyter notebook (classic, JupyterLab or VS Code), `to_html()` opens the
written file in a new tab of your default browser and the cell shows a one-line
summary instead of the raw HTML. Pass `open_browser=False` (or set the
environment variable `CORRLENS_NO_BROWSER=1`) to turn this off, or
`open_browser=True` to open it from a script. If Jupyter runs on a remote
server, the browser would open on that server, so download the file instead.

## Cleaned data

```python
report.clean_df     # full input converted to proper dtypes (not imputed)
```

It is computed on first access and cached. See [Cleaned data & missing values](cleaning.md).

## Report attributes

| Attribute | Meaning |
|---|---|
| `results` | list of `PairResult` objects (all details, including `secondary`) |
| `schema` | the `Schema` used |
| `alpha`, `correction` | settings used |
| `n_rows` | rows in the input |
| `n_rows_used` | rows after sampling |
| `notes` | data-preparation notes (sampling, merged levels, missing-value handling) |
| `missing` | missing-value strategy actually used |
| `missing_requested` | strategy you asked for (differs if listwise fell back) |
| `clean_df` | typed copy of the input |
