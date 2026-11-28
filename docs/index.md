# corrlens

**Automated, assumption-aware correlation and association analysis for mixed-type data.**

corrlens takes any table — clean or messy, small or millions of rows — and answers
the question *"which variables are related, how strongly, and can I trust it?"*

It does five things that `df.corr()` and most EDA tools don't:

1. **Works out what each column means, not how it is stored.**
   `"$1,200"` is a number. `90210` is a zip code, not a quantity. `1–5` is a rating
   scale. `customer_id` is an identifier. `"yes"/"no"` is binary.
2. **Asks before it guesses.** Every type decision has a confidence and a reason;
   doubtful ones are flagged for you to confirm or override.
3. **Chooses the right test for every pair** — Pearson, Spearman, Kendall,
   chi-square, Fisher, t-test, Mann-Whitney, ANOVA, Kruskal-Wallis — based on
   the variable types and on checked assumptions, and tells you why.
4. **Gives your data back cleaned.** A copy of your DataFrame with every column
   converted to the right pandas dtype (`float64`, `category`, ordered
   `category`, `boolean`, `datetime64`, `string`). You review and override
   anything first.
5. **Reports honestly.** p-values are corrected for multiple testing, effect sizes
   lead, and "significant but negligible" results are called out.

## Install

```bash
pip install corrlens            # core
pip install "corrlens[astro]"   # + FITS / astropy support
pip install "corrlens[parquet]" # + Parquet support
```

Requires Python ≥ 3.10, numpy, pandas ≥ 2.0, scipy ≥ 1.15, matplotlib.

## Thirty-second tour

```python
import pandas as pd
import corrlens

df = pd.read_csv("my_data.csv")

schema = corrlens.detect(df)      # 1. infer semantic types
schema.review()                   # 2. look at flagged columns first
schema.confirm()                  #    accept the rest (or fix with set()/drop())

clean_df = corrlens.convert(df, schema) # 3. your data with proper dtypes

report = corrlens.analyze(df, schema)   # 4. run every pairwise test
print(report.summary())                 # 5. read the findings
report.to_html("report.html")           #    or share the full report
```

Or from the terminal:

```bash
corrlens my_data.csv --out report.html
```

![Numeric correlation heatmap](images/demo_numeric_heatmap.png)

## Where to go next

| If you want to… | Read |
|---|---|
| Walk through a full example | [Getting started](getting-started.md) |
| Understand how column types are decided | [Type detection](type-detection.md) |
| Get a typed DataFrame back / handle missing values | [Cleaned data & missing values](cleaning.md) |
| Know which test is used and why | [Statistical tests](statistical-tests.md) |
| Use the heatmaps, tables and HTML report | [Outputs](outputs.md) |
| Run it without writing Python | [Command line](cli.md) |
| Analyse millions of rows / astronomy catalogues | [Large datasets](large-datasets.md) |
| Look up a function or parameter | [API reference](api.md) |
| Common questions and known limits | [FAQ & limitations](faq.md) |
