# Command line

Installing corrlens adds a `corrlens` command.

## Quick run

```bash
corrlens data.csv
```

This detects types, runs every test, prints the summary and writes
`corrlens_report.html`.

## Recommended workflow: review the types first

```bash
# 1. detect types and save them to an editable file (no analysis yet)
corrlens data.csv --save-schema schema.json

# 2. open schema.json, change any "semantic" value, set "confirmed": true

# 3. analyse with your validated schema
corrlens data.csv --schema schema.json --out report.html --csv findings.csv --clean-out clean.parquet
```

A column entry in `schema.json` looks like this:

```json
"store_zip": {
  "name": "store_zip",
  "dtype": "int64",
  "semantic": "categorical",
  "confidence": 0.85,
  "reason": "integer codes: name 'store_zip' suggests zip/postal/code",
  "n_unique": 4,
  "missing_frac": 0.0,
  "parse": null,
  "needs_review": true,
  "confirmed": false,
  "levels": null
}
```

To exclude a column, set `"semantic": "identifier"`.

Or confirm each type at the prompt:

```bash
corrlens data.csv --interactive
```

## Options

| Option | Default | Meaning |
|---|---|---|
| `path` | — | input file (see formats below) |
| `--out` | `corrlens_report.html` | HTML report path |
| `--csv` | — | also write the findings table as CSV |
| `--schema` | — | use a saved schema JSON |
| `--save-schema` | — | write the detected schema and stop |
| `--interactive` | off | confirm flagged types at the prompt |
| `--alpha` | `0.05` | significance level (for adjusted p-values) |
| `--correction` | `fdr_bh` | `fdr_bh`, `bonferroni` or `none` |
| `--max-rows` | `500000` | randomly sample down to this many rows |
| `--missing` | `pairwise` | `pairwise`, `listwise` or `impute` ([details](cleaning.md#missing-values-in-the-tests)) |
| `--clean-out` | — | write the type-converted data to `.csv` or `.parquet` |

## Input formats

| Extension | Reader | Extra install |
|---|---|---|
| `.csv` (and anything not listed) | `pandas.read_csv` | — |
| `.tsv`, `.tab` | `pandas.read_csv(sep="\t")` | — |
| `.parquet`, `.pq` | `pandas.read_parquet` | `corrlens[parquet]` |
| `.xlsx`, `.xls` | `pandas.read_excel` | `openpyxl` / `xlrd` |
| `.fits`, `.fit`, `.fits.gz` | `astropy.table.Table.read` | `corrlens[astro]` |

For FITS tables, multidimensional columns (vectors per row) are skipped.

You can also run it as a module: `python -m corrlens.cli data.csv`.
