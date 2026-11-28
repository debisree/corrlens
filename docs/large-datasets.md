# Large datasets and astronomy

## Sampling

By default `analyze()` randomly samples **500,000 rows** before testing:

```python
report = corrlens.analyze(df, schema)                    # sample 500k (default)
report = corrlens.analyze(df, schema, max_rows=2_000_000)
report = corrlens.analyze(df, schema, max_rows=None)     # use every row
report = corrlens.analyze(df, schema, random_state=42)   # a different sample
```

Why sampling is the right default: at 500,000 rows the standard error of a
correlation is about 0.0014. Any relationship strong enough to matter is already
detected with p-values far below any threshold, so more rows only make the run
slower. Effect sizes barely move. The summary always reports when sampling
happened.

Type **detection** always uses every row. It is cheap, and rare values matter
there.

## Benchmark

Measured on a synthetic 3,000,000-row × 20-column star catalogue (float32
photometry, 64-bit source IDs, a bitmask flag column, a spectral class column,
70 % missing radial velocities), on a single CPU core:

| Step | Time |
|---|---|
| `detect()` (all rows) | 12 s |
| `analyze()` with default 500k sample (171 pairs) | 40 s |
| `analyze(max_rows=None)` (all 3M rows) | 4.5 min |
| Peak memory | 2.3 GB |

Run time grows roughly with *rows × pairs*. For 100 columns (4,950 pairs), restrict
the analysis with `columns=[...]` or sample more aggressively.

## Astronomy catalogues

corrlens accepts anything with a `.to_pandas()` method, including astropy
`Table`, polars and pyarrow objects:

```python
from astropy.table import Table
import corrlens

t = Table.read("gaia_subset.fits")
t = t[[c for c in t.colnames if t[c].ndim == 1]]   # keep scalar columns
report = corrlens.analyze(t)
```

or from the terminal: `corrlens gaia_subset.fits --out report.html`
(requires `pip install "corrlens[astro]"`).

What is already handled:

* **Source IDs** (`source_id`, `objid`, `*_id`) are recognised as identifiers,
  including 19-digit integers.
* **Quality and bitmask flags** (0, 1, 2, 4, 8, … or names containing
  `flag`/`mask`) become categorical, not quantities.
* **Sparse columns** (for example, radial velocity measured for only 30 % of
  sources) are tested on complete pairs only, with the `n` shown, and flagged if
  more than 50 % is missing.
* **Skewed quantities** (parallax, fluxes) fail the normality check and
  automatically get Spearman.

What to handle yourself for now (on the [roadmap](faq.md#roadmap)):

* **Sentinel values.** Replace placeholders such as `-99`, `99.99` or `-9999` with
  `NaN` before analysing, or they will distort every correlation:
  ```python
  df = df.replace([-99, -999, -9999, 99.99], float("nan"))
  ```
* **Measurement uncertainties.** corrlens ignores `*_error` columns. Exclude them
  with `schema.drop()` unless you want to see how the errors themselves correlate.
* **Censored data** (upper and lower limits) are treated as exact values.
* **Selection effects.** Flux-limited samples create correlations (Malmquist
  bias). The tests cannot know this.
* **Billion-row surveys.** Data must fit in memory. Query or sample the
  catalogue first (for example, a random subset from the archive).

## Memory tips

* Load only the columns you need: `pd.read_csv(path, usecols=[...])` or
  `pd.read_parquet(path, columns=[...])`.
* Use float32 for measurement columns.
* Parquet loads much faster than CSV for large tables.
