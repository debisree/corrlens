"""Turn a DataFrame into one whose pandas dtypes match the (reviewed) semantic types."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .detect import (BINARY, CATEGORICAL, CONSTANT, DATETIME, EMPTY, IDENTIFIER, NUMERIC, ORDINAL, TEXT,
                     Schema, _as_category, _as_frame, _match_col, clean_numeric_text, detect)

_TRUE = {"yes", "y", "true", "t", "1", "1.0", "on", "pass", "positive"}
_FALSE = {"no", "n", "false", "f", "0", "0.0", "off", "fail", "negative"}

# pandas dtype each semantic type is converted to
TARGET_DTYPE = {
    NUMERIC: "float64",
    ORDINAL: "category (ordered)",
    BINARY: "boolean, or category if the two values are not true/false-like",
    CATEGORICAL: "category",
    DATETIME: "datetime64[ns]",
    IDENTIFIER: "string",
    TEXT: "string",
    CONSTANT: "unchanged",
    EMPTY: "unchanged",
}


def _to_numeric(s: pd.Series, parse: str | None) -> pd.Series:
    if parse == "numeric_text" or not pd.api.types.is_numeric_dtype(s):
        return clean_numeric_text(s)
    return pd.to_numeric(s, errors="coerce").astype("float64")


def _to_binary(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.astype("boolean")
    labels = _as_category(s)
    low = labels.dropna().astype(str).str.strip().str.lower()
    vals = set(low.unique())
    if vals and vals <= (_TRUE | _FALSE) and vals & _TRUE and vals & _FALSE:
        mapped = labels.astype(str).str.strip().str.lower().map(
            lambda v: True if v in _TRUE else (False if v in _FALSE else pd.NA))
        return mapped.where(labels.notna(), pd.NA).astype("boolean")
    return labels.astype("category")


def _to_ordinal(s: pd.Series, levels: list | None, parse: str | None) -> pd.Series:
    if levels:
        return pd.Series(pd.Categorical(s.astype("string").str.strip(), categories=levels, ordered=True),
                         index=s.index)
    if pd.api.types.is_numeric_dtype(s) or parse == "numeric_text":
        num = clean_numeric_text(s) if parse else s.astype("float64")
        cats = sorted(num.dropna().unique())
        if all(float(c).is_integer() for c in cats):
            num = num.astype("Int64")
            cats = [int(c) for c in cats]
        return pd.Series(pd.Categorical(num, categories=cats, ordered=True), index=s.index)
    # text without an order: keep as unordered category
    return _as_category(s).astype("category")


def _to_datetime(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(s, errors="coerce", format="mixed")


def _to_string(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return _as_category(s).astype("string")      # 1234.0 -> "1234"
    return s.astype("string")


def convert(df, schema: Schema | None = None, *, drop_excluded: bool = False,
            report: bool = False):
    """Return a copy of ``df`` with each column converted to the pandas dtype matching its semantic type.

    Parameters
    ----------
    df : DataFrame, or anything with ``to_pandas()``
    schema : reviewed :class:`Schema`; detected automatically if omitted.
    drop_excluded : drop identifier / datetime / text / constant / empty columns.
    report : also return a DataFrame describing every change.

    Missing values are kept as missing (NaN / NA / NaT) - nothing is imputed.
    Values that cannot be converted (e.g. "abc" in a numeric column) become missing,
    and the number of such values is shown in the change report.
    """
    src = _as_frame(df)
    schema = schema if schema is not None else detect(src)
    out, changes = {}, []
    for col in src.columns:
        name = str(col)
        c = schema.columns.get(name)
        s = src[col]
        if c is None:
            out[col] = s
            continue
        if drop_excluded and not c.analyzable:
            changes.append((name, str(s.dtype), "(dropped)", c.semantic, 0))
            continue
        if c.semantic == NUMERIC:
            new = _to_numeric(s, c.parse)
        elif c.semantic == ORDINAL:
            new = _to_ordinal(s, c.levels, c.parse)
        elif c.semantic == BINARY:
            new = _to_binary(s)
        elif c.semantic == CATEGORICAL:
            new = s.astype("category") if isinstance(s.dtype, pd.CategoricalDtype) else \
                _as_category(s).astype("category")
        elif c.semantic == DATETIME:
            new = _to_datetime(s)
        elif c.semantic in (IDENTIFIER, TEXT):
            new = _to_string(s)
        else:   # constant / empty: leave alone
            new = s
        was_missing = s.isna() | (s.astype("string").str.strip() == "").fillna(False)
        lost = int((new.isna() & ~was_missing).sum())
        out[col] = new
        changes.append((name, str(s.dtype), str(new.dtype), c.semantic, lost))
    result = pd.DataFrame(out, index=src.index)
    if lost_total := sum(ch[4] for ch in changes):
        warnings.warn(f"corrlens.convert: {lost_total} value(s) could not be converted and became missing; "
                      "see convert(..., report=True).", UserWarning, stacklevel=2)
    if report:
        rep = pd.DataFrame(changes, columns=["column", "from_dtype", "to_dtype", "semantic_type",
                                             "values_made_missing"])
        return result, rep
    return result
