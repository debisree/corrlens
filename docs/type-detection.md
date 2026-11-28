# Type detection

The pandas dtype records how values are *stored*. Correct statistics depend on
what they *mean*. `corrlens.detect()` looks at the values (and the column name)
and assigns every column one **semantic type**.

## Semantic types

| Type | Meaning | Analysed? | Tested with |
|---|---|---|---|
| `numeric` | a quantity or measurement | yes | correlation, group comparisons |
| `ordinal` | ordered levels (ratings, scales, grades) | yes | rank methods |
| `binary` | exactly two levels | yes | contingency tests, two-group tests |
| `categorical` | unordered levels (region, zip code, class) | yes | contingency tests, k-group tests |
| `identifier` | IDs, keys, row numbers — or anything you `drop()` | no | — |
| `datetime` | dates and timestamps | no | — |
| `text` | free text | no | — |
| `constant` | a single value | no | — |
| `empty` | all values missing | no | — |

Dates are excluded because correlating raw timestamps is rarely meaningful.
Derive the feature you care about (year, month, days since signup) as a new
column, and it will be detected and tested like any other.

## Every decision is explained

Each column gets a `ColumnInfo` with:

| Field | Meaning |
|---|---|
| `semantic` | the inferred type |
| `confidence` | 0–1; how sure the rule is |
| `reason` | plain-language explanation of the rule that fired |
| `needs_review` | `True` when flagged (see below) |
| `confirmed` | `True` once you accept or override it |
| `parse` | `"numeric_text"` when values must be cleaned before use |
| `levels` | explicit level order for ordinal text columns |
| `n_unique`, `missing_frac` | basic profile |

A column is **flagged for review** when any of these is true:

* confidence is below 0.75;
* corrlens is *reinterpreting* the stored dtype — text parsed as numbers, an
  integer treated as categorical, ordinal or an identifier;
* more than 50 % of values are missing.

## Rules for text (`object` / `string`) columns

Applied in this order; the first match wins.

| Rule | Result | Confidence |
|---|---|---|
| Two values that form a boolean pair (`yes/no`, `y/n`, `true/false`, `t/f`, `0/1`, `on/off`, `pass/fail`, `positive/negative`, `male/female`, `m/f`) | `binary` | 0.95 |
| ≥ 95 % of values look numeric **and** have leading zeros (`"02134"`) or the name suggests a code | `categorical` (or `identifier` if > 95 % unique) | 0.80 / 0.75 |
| ≥ 95 % of values look numeric after removing `$ € £ ¥ ₹ % ,` and spaces; `(45)` is read as −45 | re-detected with the **numeric** rules below, values cleaned | from numeric rule |
| ≥ 95 % of a 500-value sample parses as dates | `datetime` | 0.85 |
| Average ≥ 4 words, or long strings that are mostly unique | `text` | 0.85 |
| > 95 % unique short strings (≥ 20 rows) | `identifier` | 0.80 |
| Exactly two levels | `binary` | 0.90 |
| Otherwise | `categorical` | 0.90 (or 0.65 if more than half the values are unique) |

## Rules for numeric columns

Applied in this order; the first match wins. "Integer" means every value is a
whole number, even if stored as float.

| Rule | Result | Confidence |
|---|---|---|
| Exactly two distinct values | `binary` | 0.90 |
| Integer, name looks like an ID (`id`, `*_id`, `uuid`, `key`, `index`, `record`, …) | `identifier` | 0.90 |
| Integer, name looks like a code (`zip`, `postal`, `fips`, `phone`, `sku`, `account`, `code`, …) | `categorical` (`identifier` if > 95 % unique) | 0.85 / 0.80 |
| Integer, > 95 % unique, consecutive values | `identifier` | 0.90 |
| Integer, > 95 % unique, filling a dense range (span ≤ 2 × unique count) | `identifier` | 0.70 |
| Integer, > 95 % unique, widely spread | `numeric` (e.g. income in whole dollars) | 0.80 |
| Integer, name contains `flag`/`mask`, **or** 4–64 distinct non-negative values that are all 0 or powers of two with max ≥ 8 | `categorical` (bitmask/quality flag) | 0.70 |
| Integer, all values between 1800 and 2100 | `numeric` (looks like a year) | 0.70 |
| Integer, fixed width of ≥ 4 digits, many repeats | `categorical` (looks like a code) | 0.55 |
| Integer, ≤ 10 distinct values within a span of ≤ 11 (e.g. 1–5, 0–10) | `ordinal` | 0.60 |
| Other integers | `numeric` | 0.85 |
| Non-integer values | `numeric` | 0.95 |

## Rules for other pandas dtypes

| dtype | Result |
|---|---|
| `bool` | `binary` |
| `datetime64`, `timedelta64` | `datetime` |
| `category` (unordered) | `categorical` (`binary` if two levels) |
| `category` (ordered) | `ordinal`, with the category order kept |

## Reviewing and correcting

```python
schema = corrlens.detect(df)

schema.review()                 # DataFrame, flagged rows first
schema.flagged                  # list of unconfirmed flagged column names
schema["store_zip"]             # the ColumnInfo for one column

schema.set("store_zip", "categorical")     # override (also marks confirmed)
schema.set("size", "ordinal", levels=["S", "M", "L", "XL"])  # ordered text
schema.drop("customer_id", "notes")        # exclude columns
schema.confirm("satisfaction")             # accept one guess
schema.confirm()                           # accept all remaining guesses
```

Methods return the schema, so they chain:

```python
schema.set("store_zip", "categorical").drop("customer_id").confirm()
```

### Ordinal text columns

An ordinal column stored as text (`"low"`, `"medium"`, `"high"`) needs its order.
Pass it with `levels=`. Values not in the list become missing. Without `levels`,
an ordinal text column is analysed as categorical and a note is added to the
report.

### Interactive review

```python
schema.interactive_review()
```

For each flagged column it prints the guess and reason, then waits:
press **Enter** to accept, type a type name to override, or `drop` to exclude.
`analyze(df, interactive=True)` does the same before analysing.

### Saving and reusing a schema

```python
schema.to_json("schema.json")
schema = corrlens.Schema.from_json("schema.json")
```

The JSON is human-editable — change a column's `"semantic"` value and set
`"confirmed": true`. This is also how the [command line](cli.md) workflow works.

## What happens before testing

`analyze()` calls `corrlens.detect.prepare()` to apply the schema:

* `numeric` columns are converted to floats (text cleaned if `parse` is set).
* `ordinal` columns become numeric ranks (using `levels` when given).
* `categorical` and `binary` columns become string labels; integer codes like
  `3.0` and `3` are unified.
* Levels with fewer than `min_level_count` rows (default 5) are merged into
  `"__other__"`, provided at least two real levels remain.
* Columns with more than `max_levels` levels (default 50) keep the most
  frequent 49 and merge the rest into `"__other__"`.
* Excluded types are dropped.

Every change is recorded in `report.notes` and shown in the summary.
