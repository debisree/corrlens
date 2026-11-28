from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .detect import NUMERIC, ORDINAL, Schema, _as_frame, detect, prepare
from .report import Report
from .stats import run_all

MISSING_MODES = ("pairwise", "listwise", "impute")


def handle_missing(data: pd.DataFrame, types: dict[str, str], missing: str = "pairwise",
                   min_rows: int = 30) -> tuple[pd.DataFrame, list[str], str]:
    """Apply a missing-value strategy to prepared data.

    Returns (data, notes, strategy actually used).

    * ``pairwise`` - leave missing values; each pair uses rows where both values exist.
    * ``listwise`` - drop every row with any missing value. If fewer than ``min_rows``
      remain, fall back to ``pairwise`` (never silently impute).
    * ``impute``  - fill numeric with the median, ordinal with the (rounded) median,
      categorical/binary with the mode. Correlations are biased toward zero and
      p-values are overconfident; the report says so.
    """
    if missing not in MISSING_MODES:
        raise ValueError(f"missing must be one of {MISSING_MODES}")
    notes: list[str] = []
    n_missing = int(data.isna().any(axis=1).sum())
    if missing == "pairwise" or n_missing == 0:
        if n_missing:
            notes.append(f"missing values: pairwise deletion ({n_missing:,} of {len(data):,} rows have at least "
                         "one gap; each pair uses its own complete rows - see n per pair)")
        return data, notes, "pairwise"
    if missing == "listwise":
        kept = data.dropna()
        if len(kept) < min_rows:
            notes.append(f"missing values: listwise deletion would leave only {len(kept):,} of {len(data):,} rows "
                         f"(< {min_rows}); fell back to pairwise deletion. Use missing='impute' to fill "
                         "values instead, or drop the emptiest columns.")
            worst = data.isna().mean().sort_values(ascending=False).head(3)
            notes.append("emptiest columns: " + ", ".join(f"{c} ({v:.0%} missing)" for c, v in worst.items()))
            return data, notes, "pairwise"
        notes.append(f"missing values: listwise deletion dropped {len(data) - len(kept):,} rows; "
                     f"{len(kept):,} complete rows used for every test")
        return kept, notes, "listwise"
    # impute
    filled = data.copy()
    parts = []
    for col in data.columns:
        k = int(data[col].isna().sum())
        if not k:
            continue
        t = types[col]
        if t == NUMERIC:
            val = data[col].median()
            how = f"median {val:.4g}"
        elif t == ORDINAL:
            val = float(np.round(data[col].median()))
            how = "median level"
        else:
            val = data[col].mode(dropna=True).iloc[0]
            how = f"mode '{val}'"
        filled[col] = data[col].fillna(val)
        parts.append(f"{col}: {k:,} ({k / len(data):.0%}) with {how}")
    notes.append("missing values IMPUTED - " + "; ".join(parts))
    notes.append("imputation shrinks correlations toward zero and makes p-values overconfident; "
                 "compare with the default missing='pairwise' before trusting borderline results")
    return filled, notes, "impute"


def analyze(data, schema: Schema | None = None, *, missing: str = "pairwise", alpha: float = 0.05,
            correction: str = "fdr_bh", max_rows: int | None = 500_000, random_state: int = 0,
            max_levels: int = 50, min_level_count: int = 5, min_rows: int = 30,
            interactive: bool = False, columns: list[str] | None = None) -> Report:
    """Detect types (or use ``schema``), run pairwise tests, return a :class:`Report`.

    Parameters
    ----------
    data : DataFrame, or anything with ``to_pandas()`` (astropy Table, polars, pyarrow)
    schema : a reviewed :class:`Schema`. If omitted, types are detected automatically
        and a warning lists columns whose types should be confirmed.
    missing : 'pairwise' (default), 'listwise' (drop incomplete rows; falls back to
        pairwise if fewer than ``min_rows`` remain) or 'impute' (median / mode).
    alpha : significance level applied to corrected p-values.
    correction : 'fdr_bh' (Benjamini-Hochberg, default), 'bonferroni' or 'none'.
    max_rows : rows are randomly sampled down to this many before testing (None = all).
    interactive : prompt in the console for each flagged column.
    columns : restrict analysis to these columns.
    """
    df = _as_frame(data)
    if columns is not None:
        df = df[columns]
    if schema is None:
        schema = detect(df)
        if interactive:
            schema.interactive_review()
        elif schema.flagged:
            warnings.warn(
                f"corrlens: {len(schema.flagged)} column type(s) need review: {schema.flagged}. "
                "Run `schema = corrlens.detect(df); schema.review()`, fix with schema.set()/drop()/confirm(), "
                "then `corrlens.analyze(df, schema)`.", UserWarning, stacklevel=2)
    source = df
    n_rows = len(df)
    notes = []
    if max_rows is not None and n_rows > max_rows:
        df = df.sample(max_rows, random_state=random_state)
        notes.append(f"randomly sampled {max_rows:,} of {n_rows:,} rows (random_state={random_state})")
    prepared, prep_notes = prepare(df, schema, max_levels=max_levels, min_level_count=min_level_count)
    notes += prep_notes
    types = {c: schema[c].semantic for c in prepared.columns}
    prepared, miss_notes, used = handle_missing(prepared, types, missing, min_rows)
    notes += miss_notes
    results = run_all(prepared, types, alpha=alpha, correction=correction)
    return Report(results, schema, alpha, correction, n_rows, len(df), notes,
                  missing=used, missing_requested=missing, _source=source)
