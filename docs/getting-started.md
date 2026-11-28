# Getting started

This walkthrough uses the messy demo dataset that ships in `examples/`. It has
1,500 customers and 16 columns with every common data-quality problem: numbers
stored as text, IDs and zip codes stored as integers, a rating scale, yes/no
answers, dates, free-text notes, a constant column, a duplicated measurement,
and missing values.

## 1. Load the data

```python
import sys
sys.path.insert(0, "examples")           # the demo generator lives here
from make_messy_data import make

import corrlens

df = make()
print(df.dtypes)
```

pandas sees `annual_income` and `discount_rate` as text, and `customer_id`,
`store_zip` and `satisfaction` as ordinary integers. Running `df.corr()` on this
would silently drop the first two and happily correlate the last three as if
they were quantities.

## 2. Detect column types

```python
schema = corrlens.detect(df)
print(schema.review()[["column", "inferred_type", "confidence", "needs_review", "reason"]])
```

```text
           column inferred_type  confidence  needs_review  reason
0    satisfaction       ordinal        0.60          True  5 distinct small integers (1..5) - rating/scale or category?
1   annual_income       numeric        0.80          True  100% of text values parse as numbers; 99% unique, widely spread integers - treated as a quantity
2        home_zip   categorical        0.80          True  numeric-looking text with leading zeros
3       store_zip   categorical        0.85          True  integer codes: name 'store_zip' suggests zip/postal/code
4     customer_id    identifier        0.90          True  integer column named like an ID ('customer_id')
5   discount_rate       numeric        0.95          True  100% of text values parse as numbers; continuous numeric values
6             age       numeric        0.85         False  integer quantity
7     signup_date      datetime        0.85         False  text values parse as dates
8           notes          text        0.85         False  free text (avg 7.5 words)
9          region   categorical        0.90         False  text with 4 levels
10           plan        binary        0.90         False  text with exactly two levels
11  monthly_spend       numeric        0.95         False  continuous numeric values
12        churned        binary        0.95         False  two boolean-like text values ['no', 'yes']
13      height_cm       numeric        0.95         False  continuous numeric values
14      height_in       numeric        0.95         False  continuous numeric values
15        country      constant        1.00         False  single value 'US'
```

`review()` puts flagged rows first. A column is flagged when the guess is
uncertain **or** when corrlens is reinterpreting the stored dtype (an integer
treated as a category, text parsed as numbers). See
[Type detection](type-detection.md) for every rule.

## 3. Validate the flagged columns

You have three tools:

```python
schema.set("satisfaction", "ordinal")   # override a type (here: keep it, but mark confirmed)
schema.drop("height_in")                # exclude a column from the analysis
schema.confirm()                        # accept every remaining flagged guess
print(schema.flagged)                   # [] - nothing left to review
```

Prefer answering at a prompt? Use `schema.interactive_review()` — press Enter to
accept each guess, or type a new type or `drop`.

Save the decisions so you never have to repeat them:

```python
schema.to_json("customers_schema.json")
# later:  schema = corrlens.Schema.from_json("customers_schema.json")
```

!!! tip
    If you call `corrlens.analyze(df)` without a schema, detection runs
    automatically and a warning lists any unconfirmed columns. That is fine for
    a quick look; for results you will report, review the schema first.

## 4. Get your data back with proper dtypes

```python
clean_df = corrlens.convert(df, schema)
print(clean_df.dtypes)
```

`annual_income` and `discount_rate` are now `float64`, `satisfaction` is an
ordered category (1 < 2 < 3 < 4 < 5), `churned` is `boolean`, `store_zip` and
`home_zip` are categories (the leading zero in `"02134"` is kept), and
`signup_date` is `datetime64`. Missing values stay missing. See
[Cleaned data & missing values](cleaning.md).

## 5. Run the analysis

```python
report = corrlens.analyze(df, schema)
print(report.summary())
```

```text
CORRLENS ANALYSIS SUMMARY
=========================
Rows: 1,500
Columns analysed: 11 of 16  |  pairs tested: 55
Multiple-testing correction: fdr_bh, alpha=0.05
Missing values: pairwise
Excluded: customer_id (identifier), signup_date (datetime), notes (text), country (constant), height_in (identifier)

21 of 55 pairs are significant after correction; 18 of those have at least a weak effect.

KEY FINDINGS
 1. annual_income and monthly_spend have a very strong positive linear relationship (Pearson r=0.93, adjusted p=<1e-300, n=1452): as annual_income increases, monthly_spend tends to rise.
 2. age and annual_income have a very strong positive linear relationship (Pearson r=0.74, adjusted p=1.18e-254, n=1446): as age increases, annual_income tends to rise.
 ...
 6. annual_income differs across plan groups: strong effect (Welch's t-test, point-biserial |r|=0.58, adjusted p=3.59e-134, n=1500).
 ...
```

(`height_in` shows as `identifier` because `drop()` marks a column as excluded.)

By default each pair uses every row where both of its values are present.
For one common set of complete rows, use `missing="listwise"`. To fill gaps with
the median or mode, use `missing="impute"`. Read
[the trade-offs](cleaning.md#missing-values-in-the-tests) first.

## 6. Explore the results

```python
report.findings.head()            # one row per pair, strongest significant first
report.significant                # only the significant rows
report.pvalue_matrix()            # square matrix of adjusted p-values
figs = report.plot()              # {"numeric": Figure, "categorical": Figure, "mixed": Figure}
report.save_plots("customers")    # customers_numeric_heatmap.png, ...
report.to_html("customers_report.html")
report.to_csv("customers_findings.csv")
report.clean_df                   # the typed DataFrame again (full data)
```

The three heatmaps:

| Numeric ↔ numeric | Categorical ↔ categorical | Categorical ↔ numeric |
|---|---|---|
| ![](images/demo_numeric_heatmap.png) | ![](images/demo_categorical_heatmap.png) | ![](images/demo_mixed_heatmap.png) |

Hatched cells are **not** significant after correction. Stars mark adjusted
p < .05 / .01 / .001.

## 7. Read the findings like a statistician

* **Start from effect size, not the p-value.** With thousands of rows almost
  everything is "significant". The `strength` column (negligible → very strong)
  is what tells you whether a relationship matters.
* **Read the `warnings` column.** It tells you when a test's assumptions were
  shaky, when Pearson and Spearman disagree (non-linearity or outliers), and
  when a sample is small.
* **Check the redundancy line.** Pairs with |effect| ≥ 0.95 are probably the
  same thing measured twice — drop one before modelling.
* **Association is not causation.** Every result is pairwise and unadjusted for
  other variables.

Next: [how types are detected](type-detection.md).
