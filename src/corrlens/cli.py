"""Command line: ``corrlens data.csv --out report.html``"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from . import analyze, convert, detect
from .detect import Schema


def _read(path: str) -> pd.DataFrame:
    p = path.lower()
    if p.endswith((".parquet", ".pq")):
        try:
            return pd.read_parquet(path)
        except ImportError:
            sys.exit("Reading Parquet needs pyarrow: pip install corrlens[parquet]")
    if p.endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    if p.endswith((".fits", ".fit", ".fits.gz")):
        try:
            from astropy.table import Table
        except ImportError:
            sys.exit("Reading FITS needs astropy: pip install corrlens[astro]")
        t = Table.read(path)
        t = t[[c for c in t.colnames if t[c].ndim == 1]]   # drop multidimensional columns
        return t.to_pandas()
    if p.endswith((".tsv", ".tab")):
        return pd.read_csv(path, sep="\t")
    return pd.read_csv(path)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="corrlens", description="Automated correlation/association analysis")
    ap.add_argument("path", help="CSV, TSV, Parquet, Excel or FITS file")
    ap.add_argument("--out", default="corrlens_report.html", help="HTML report path")
    ap.add_argument("--csv", help="also write the findings table to this CSV")
    ap.add_argument("--schema", help="JSON schema to use (from a previous --save-schema)")
    ap.add_argument("--save-schema", help="write detected schema JSON here and stop, so you can edit it")
    ap.add_argument("--interactive", action="store_true", help="confirm flagged column types at the prompt")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--correction", default="fdr_bh", choices=["fdr_bh", "bonferroni", "none"])
    ap.add_argument("--max-rows", type=int, default=500_000)
    ap.add_argument("--missing", default="pairwise", choices=["pairwise", "listwise", "impute"],
                    help="missing-value strategy for the tests (default: pairwise)")
    ap.add_argument("--clean-out", help="write the type-converted data here (.csv or .parquet)")
    a = ap.parse_args(argv)

    df = _read(a.path)
    if a.save_schema:
        s = detect(df)
        s.to_json(a.save_schema)
        print(s.review().to_string(index=False))
        print(f"\nSchema written to {a.save_schema}. Edit 'semantic' values, then rerun with --schema.")
        return
    schema = Schema.from_json(a.schema) if a.schema else None
    rep = analyze(df, schema, missing=a.missing, alpha=a.alpha, correction=a.correction,
                  max_rows=a.max_rows, interactive=a.interactive)
    if a.clean_out:
        clean = rep.clean_df
        if a.clean_out.lower().endswith((".parquet", ".pq")):
            try:
                clean.to_parquet(a.clean_out)
            except ImportError:
                sys.exit("Writing Parquet needs pyarrow: pip install corrlens[parquet] "
                         "(or use a .csv path for --clean-out)")
        else:
            clean.to_csv(a.clean_out, index=False)
        print(f"Converted data written to {a.clean_out}")
    rep.to_html(a.out)
    if a.csv:
        rep.to_csv(a.csv)
    print(rep.summary())
    print(f"\nReport written to {a.out}")


if __name__ == "__main__":
    main()
