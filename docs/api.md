# API reference

```python
import corrlens
corrlens.detect      # -> Schema
corrlens.convert     # -> DataFrame (typed copy)
corrlens.analyze     # -> Report
corrlens.Schema
corrlens.ColumnInfo
corrlens.Report
```

---

## `corrlens.detect(df)`

Infer a semantic type for every column.

| Parameter | Type | Description |
|---|---|---|
| `df` | DataFrame, or any object with `to_pandas()` | the data |

**Returns** a [`Schema`](#schema).

---

## `corrlens.convert(df, schema=None, *, drop_excluded=False, report=False)`

Return a copy of `df` with each column converted to the pandas dtype for its
semantic type (see the [conversion table](cleaning.md#get-your-data-back-with-the-right-dtypes)).
Missing values are kept; nothing is imputed.

| Parameter | Default | Description |
|---|---|---|
| `df` | — | DataFrame, or any object with `to_pandas()` |
| `schema` | `None` | reviewed `Schema`; detected automatically if omitted |
| `drop_excluded` | `False` | drop identifier, datetime, text, constant and empty columns |
| `report` | `False` | also return a DataFrame of changes (`column`, `from_dtype`, `to_dtype`, `semantic_type`, `values_made_missing`) |

**Returns** a DataFrame, or `(DataFrame, changes)` when `report=True`.
**Warns** (`UserWarning`) if any value could not be converted and became missing.

---

## `corrlens.analyze(data, schema=None, *, ...)`

Detect types (or use `schema`), run all pairwise tests, and return a [`Report`](#report).

| Parameter | Default | Description |
|---|---|---|
| `data` | — | DataFrame, or any object with `to_pandas()` (astropy Table, polars, pyarrow) |
| `schema` | `None` | a reviewed `Schema`. If `None`, types are detected and a `UserWarning` lists unconfirmed flagged columns |
| `missing` | `"pairwise"` | `"pairwise"`, `"listwise"` or `"impute"` ([details](cleaning.md#missing-values-in-the-tests)) |
| `min_rows` | `30` | for `listwise`: if fewer complete rows remain, fall back to `pairwise` |
| `alpha` | `0.05` | significance level for adjusted p-values |
| `correction` | `"fdr_bh"` | `"fdr_bh"`, `"bonferroni"` or `"none"` |
| `max_rows` | `500_000` | randomly sample down to this many rows before testing; `None` = all |
| `random_state` | `0` | seed for sampling |
| `max_levels` | `50` | categorical columns keep at most this many levels (the rest become `"__other__"`) |
| `min_level_count` | `5` | levels with fewer rows are merged into `"__other__"` |
| `interactive` | `False` | prompt for each flagged column (only when `schema` is `None`) |
| `columns` | `None` | analyse only these columns |

---

## Schema

Editable result of `detect()`. Holds a `ColumnInfo` for each column in
`schema.columns` (a dict).

| Member | Description |
|---|---|
| `schema[col]` | the `ColumnInfo` for `col` |
| `review()` | DataFrame of all columns, flagged and least-confident first |
| `to_frame()` | the same table in column order |
| `flagged` | list of flagged columns not yet confirmed |
| `analyzable()` | list of columns that will be tested |
| `set(col, semantic, levels=None)` | override a type (marks it confirmed); `levels` gives the order for ordinal text. Raises `ValueError` for unknown types |
| `drop(*cols)` | exclude columns (sets them to `identifier`, confirmed) |
| `confirm(*cols)` | accept the inferred type; with no arguments, accepts every flagged column |
| `interactive_review(input_fn=input, print_fn=print)` | prompt for each flagged column |
| `to_json(path=None)` | serialise to JSON; writes to `path` if given; returns the text |
| `Schema.from_json(path_or_text)` | load from a file path or a JSON string |

`set`, `drop`, `confirm` and `interactive_review` return the schema, so they can
be chained.

Valid semantic types: `numeric`, `ordinal`, `binary`, `categorical`,
`identifier`, `datetime`, `text`, `constant`, `empty`.

---

## ColumnInfo

| Field | Description |
|---|---|
| `name` | column name |
| `dtype` | pandas dtype as a string |
| `semantic` | inferred or user-set type |
| `confidence` | 0–1 |
| `reason` | explanation |
| `n_unique` | distinct non-missing values |
| `missing_frac` | fraction missing (empty strings count as missing) |
| `parse` | `"numeric_text"` if text must be cleaned into numbers |
| `needs_review` | flagged by the detector |
| `confirmed` | accepted or overridden by the user |
| `levels` | explicit order for ordinal columns |
| `analyzable` | property: whether the column will be tested |

---

## Report

| Member | Description |
|---|---|
| `summary(top=10)` | plain-language summary string; also `repr(report)` |
| `findings` | DataFrame, one row per tested pair (see [Outputs](outputs.md#findings-table)) |
| `significant` | `findings` filtered to significant rows |
| `pvalue_matrix(adjusted=True)` | square DataFrame of p-values |
| `matrices()` | `{"numeric" / "categorical" / "mixed": (effect DataFrame, p_adj DataFrame)}` |
| `plot(which=None)` | dict of matplotlib Figures, or one Figure if `which` is given |
| `save_plots(prefix="corrlens")` | write PNGs; returns the paths |
| `to_html(path=None, open_browser=None)` | self-contained HTML report; writes it to `path` and, in a notebook, opens it in a new browser tab. Returns the HTML string (an `HTMLReport`, with `.path` and `.open()`) |
| `show()` | write the report to a temporary file and open it in a browser tab |
| `to_csv(path)` | write the findings table |
| `clean_df` | typed copy of the full input (cached) |
| `missing`, `missing_requested` | missing-value strategy used / requested |
| `results` | list of `PairResult` |
| `schema`, `alpha`, `correction`, `n_rows`, `n_rows_used`, `notes` | settings and metadata |

---

## PairResult

The full result for one pair (`report.results[i]`).

| Field | Description |
|---|---|
| `var1`, `var2`, `type1`, `type2` | the pair and its types |
| `test` | primary test |
| `statistic`, `p_value`, `p_adj`, `significant` | test outcome |
| `effect_measure`, `effect`, `strength`, `strength_label` | effect size, its 0–1 strength and label |
| `n` | complete-case rows |
| `secondary` | dict of extra statistics (`pearson_r`, `spearman_rho`, `kendall_tau`, `chi2`, `dof`, `cramers_v`, `theils_u_1given2`, `theils_u_2given1`, `cohens_d`, `eta_squared`, `epsilon_squared`, `odds_ratio`, …, depending on the test) |
| `warnings` | list of strings |
| `reason` | why this test was chosen |
| `interpretation` | sentence |

---

## Lower-level helpers

These are importable from their modules for advanced use:

| Function | Description |
|---|---|
| `corrlens.detect.detect_column(series, name=None)` | detect one column → `ColumnInfo` |
| `corrlens.detect.clean_numeric_text(series)` | `"$1,200"`, `"12%"`, `"(45)"` → floats |
| `corrlens.detect.prepare(df, schema, max_levels=50, min_level_count=5)` | apply a schema → `(prepared_df, notes)` |
| `corrlens.api.handle_missing(data, types, missing="pairwise", min_rows=30)` | apply a missing-value strategy to prepared data → `(data, notes, strategy_used)` |
| `corrlens.stats.run_all(data, types, alpha, correction)` | run tests on prepared data → `list[PairResult]` |
| `corrlens.stats.adjust_pvalues(p, method="fdr_bh")` | BH / Bonferroni correction |
| `corrlens.stats.cramers_v_corrected(table, chi2)` | bias-corrected Cramér's V |
| `corrlens.stats.theils_u(x, y)` | uncertainty coefficient U(x \| y) |
| `corrlens.plots.heatmap(values, padj, title, measure, signed, alpha=0.05, triangle=True, ax=None)` | draw one heatmap |
