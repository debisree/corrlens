# Cleaned data & missing values

## Get your data back with the right dtypes

Once types are detected (and reviewed), `corrlens.convert()` returns a **copy**
of your DataFrame with every column converted to the matching pandas dtype. You
can use it for anything: modelling, plotting, saving.

```python
import corrlens

schema = corrlens.detect(df)
schema.interactive_review()        # or schema.set(...) / drop(...) / confirm()

clean_df = corrlens.convert(df, schema)
clean_df.dtypes
```

Your original `df` is never modified.

| Semantic type | Converted to | Example |
|---|---|---|
| `numeric` | `float64` (text cleaned: `$`, `,`, `%`, `(45)` → −45) | `"$1,200"` → `1200.0` |
| `ordinal` | ordered `category` (your `levels` order, or sorted numeric levels) | `1 < 2 < 3 < 4 < 5` |
| `binary` | `boolean` if the values are true/false-like (`yes/no`, `y/n`, `true/false`, `t/f`, `1/0`, `on/off`, `pass/fail`, `positive/negative`), otherwise `category` | `"Yes"` → `True`; `"Basic"/"Premium"` stay labels |
| `categorical` | `category` (integer codes become labels; leading zeros kept) | `90210` → `"90210"`, `"02134"` stays `"02134"` |
| `datetime` | `datetime64` | `"2022-01-01"` → `Timestamp` |
| `identifier`, `text` | `string` | `100001` → `"100001"` |
| `constant`, `empty` | unchanged | |

### See what changed

```python
clean_df, changes = corrlens.convert(df, schema, report=True)
print(changes)
```

```text
           column from_dtype        to_dtype semantic_type  values_made_missing
0     customer_id      int64          string    identifier                    0
2   annual_income        str         float64       numeric                    0
5    satisfaction      int64        category       ordinal                    0
8         churned        str         boolean        binary                    0
10      store_zip      int64        category   categorical                    0
11    signup_date        str  datetime64[us]      datetime                    0
...
```

`values_made_missing` counts values that could not be converted, such as `"oops"`
in a price column. Those become missing, and `convert()` raises a warning so
the change is never silent.

### Keep only the analysable columns

```python
model_df = corrlens.convert(df, schema, drop_excluded=True)   # drops IDs, text, dates, constants
```

### From a report

If you already ran `analyze()`, the converted data is available on the report.
It covers the full input, not the sample used for testing:

```python
report = corrlens.analyze(df, schema)
report.clean_df
```

### Overriding a decision

Change the schema and convert again:

```python
schema.set("satisfaction", "numeric")          # treat the 1–5 rating as a number
schema.set("size", "ordinal", levels=["S", "M", "L", "XL"])
schema.drop("notes")
clean_df = corrlens.convert(df, schema)
```

!!! note
    `convert()` never fills missing values. Imputation is a modelling decision, so
    it only happens inside `analyze(missing="impute")`, and only for testing.

## Missing values in the tests

`analyze()` has three strategies:

```python
corrlens.analyze(df, schema)                       # missing="pairwise" (default)
corrlens.analyze(df, schema, missing="listwise")
corrlens.analyze(df, schema, missing="impute")
```

| Strategy | What happens | Good | Bad |
|---|---|---|---|
| `pairwise` (default) | each pair uses every row where **both** of its values are present | uses the most data; one sparse column doesn't affect other pairs | each pair can have a different `n` |
| `listwise` | drop every row with **any** missing value, then test | every test uses exactly the same rows | can throw away most of the data |
| `impute` | fill numeric with the median, ordinal with the median level, categorical/binary with the mode | keeps every row | shrinks correlations toward zero; p-values overconfident |

### The listwise safety net

If dropping incomplete rows would leave fewer than `min_rows` rows (default 30),
corrlens **falls back to pairwise**. It does **not** impute automatically. The
summary shows this, and the notes name the emptiest columns:

```text
Missing values: pairwise (requested 'listwise', see notes)
...
 - missing values: listwise deletion would leave only 15 of 1,500 rows (< 30); fell back to
   pairwise deletion. Use missing='impute' to fill values instead, or drop the emptiest columns.
 - emptiest columns: sparse (99% missing), age (4% missing), monthly_spend (3% missing)
```

Usually the fix is to drop the near-empty column (`schema.drop("sparse")`), not
to impute it.

### Why imputation isn't automatic

Filling a missing value with the median adds a point that has no relationship
with anything else. On the demo dataset, with only 3–4 % of values missing:

| Strategy | n for age ~ income | Pearson r |
|---|---|---|
| pairwise | 1,446 | 0.745 |
| listwise | 1,356 | 0.745 |
| impute | 1,500 | **0.735** |

The more values you fill, the stronger this bias. The p-value also treats the
filled points as real observations, so it is overconfident. Use `impute` when
you understand the trade-off, for example when missingness is small and you need
one consistent set of rows. Compare the result with `pairwise` before
trusting borderline findings.

The summary always states which strategy was used and, for imputation, how many
values were filled in each column and with what value.
