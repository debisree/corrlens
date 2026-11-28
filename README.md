# corrlens

**Automated, assumption-aware correlation and association analysis for mixed-type data.**

Point it at any table. corrlens works out what each column *means* (not just how
it is stored), asks you to confirm the doubtful ones, picks the right test for
every pair of variables, corrects for multiple testing, and gives you heatmaps,
a p-value matrix, a findings table and a plain-language summary.

```python
import corrlens

schema = corrlens.detect(df)          # infer semantic types
schema.review()                       # flagged columns first, with reasons
schema.set("store_zip", "categorical").drop("customer_id").confirm()

clean_df = corrlens.convert(df, schema)   # your data with proper dtypes (copy)

report = corrlens.analyze(df, schema)     # missing="pairwise" | "listwise" | "impute"
print(report.summary())               # key findings in plain language
report.findings                       # one row per pair: test, effect, p, adjusted p, warnings
report.pvalue_matrix()                # adjusted p-values
report.plot()                         # heatmaps (numeric / categorical / mixed)
report.to_html("report.html")         # self-contained report
```

Command line:

```bash
corrlens data.csv --out report.html --csv findings.csv
corrlens data.csv --save-schema schema.json     # detect, edit the JSON, then:
corrlens data.csv --schema schema.json
corrlens catalogue.fits --max-rows 1000000      # needs: pip install corrlens[astro]
```

## Why not just `df.corr()`?

| | `df.corr()` | corrlens |
|---|---|---|
| Numbers stored as text (`"$1,200"`, `"12%"`) | dropped | parsed |
| Zip codes, IDs, rating scales stored as int | correlated as quantities | detected, flagged for review |
| Gives back a correctly typed DataFrame | – | `convert()` / `report.clean_df` |
| Missing values | silently pairwise | pairwise, listwise (with fallback) or impute — always reported |
| Categorical variables | dropped | chi-square / Fisher, Cramér's V, Theil's U |
| Categorical ↔ numeric | – | t-test / Mann-Whitney / ANOVA / Kruskal-Wallis |
| p-values | – | per pair, with FDR or Bonferroni correction |
| Test choice | you decide | chosen from normality, outliers, sample size, cell counts — and explained |
| Large-n honesty | – | effect sizes lead; "significant but negligible" called out |

## Semantic types

`numeric`, `ordinal`, `binary`, `categorical` are analysed; `identifier`, `datetime`,
`text`, `constant`, `empty` are excluded. Every decision has a confidence and a
reason. Reinterpretations (an int column treated as categorical, text parsed as
numbers) and low-confidence calls are flagged until you `confirm()` or override them.

## Test selection

| Pair | Primary test | Effect size |
|---|---|---|
| numeric–numeric | Pearson if both roughly normal and few outliers, else Spearman; Kendall if n < 30 | r / ρ / τ |
| ordinal involved | Spearman (Kendall if n < 30) | ρ / τ |
| categorical–categorical | chi-square; Fisher exact for sparse 2×2; Monte Carlo p for sparse larger tables | bias-corrected Cramér's V (+ Theil's U) |
| binary–numeric | Welch's t-test (normal or large groups) else Mann-Whitney U | point-biserial / rank-biserial r |
| k-level–numeric | ANOVA (normal, equal variance) else Kruskal-Wallis | η / ε |

All effect sizes sit on a 0–1 strength scale (negligible < .1 < weak < .3 < moderate < .5 < strong < .7 < very strong).

## Large datasets

`analyze` samples to `max_rows=500_000` by default (set `None` for all rows).
At that size every p-value is tiny, so the effect size is what matters. Anything
with `to_pandas()` (astropy `Table`, polars, pyarrow) is accepted.
Benchmark: 3 M rows × 20 columns — detection 12 s, analysis 40 s (sampled) / 4.5 min (full), 2.3 GB peak.

## Documentation

Full documentation is in [`docs/`](docs/index.md) (published with Read the Docs via `mkdocs.yml`):

- [Getting started](docs/getting-started.md) — full walkthrough on a messy dataset
- [Type detection](docs/type-detection.md) — every rule, and how to review and override
- [Statistical tests](docs/statistical-tests.md) — which test, when, and why
- [Cleaned data & missing values](docs/cleaning.md) — typed DataFrame back, missing-value strategies
- [Outputs](docs/outputs.md) — summary, findings table, p-values, heatmaps, HTML
- [Command line](docs/cli.md) · [Large datasets & astronomy](docs/large-datasets.md)
- [API reference](docs/api.md) · [FAQ & limitations](docs/faq.md)

Preview locally: `pip install -r docs/requirements.txt && mkdocs serve`

## Install (development)

```bash
pip install -e ".[dev]"
pytest
```

## Limitations

Associations are not causal. Type detection is heuristic — review flagged columns.
Pairwise tests do not control for confounders (partial correlation is on the roadmap).

## Author

**Debisree Ray, Ph.D.**
[GitHub](https://github.com/debisree) · [LinkedIn](https://www.linkedin.com/in/debisree-ray-ph-d-82241355/) · [ORCID 0000-0001-7932-3846](https://orcid.org/0000-0001-7932-3846)

## Citation

If you use corrlens in your research, please cite it. GitHub's **"Cite this repository"** button (from `CITATION.cff`) gives the reference in APA and BibTeX.

## License

BSD-3-Clause © 2026 Debisree Ray
