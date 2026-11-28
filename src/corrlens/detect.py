"""Semantic type detection.

The pandas dtype says how values are *stored*; this module works out what they
*mean*. Every decision carries a confidence score and a human-readable reason,
and low-confidence or reinterpreting decisions are flagged for user review.
"""

from __future__ import annotations

import json
import re
import warnings
from dataclasses import asdict, dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd

# Semantic types -------------------------------------------------------------
NUMERIC = "numeric"          # continuous / count quantity -> correlation
ORDINAL = "ordinal"          # ordered levels (ratings, scales) -> rank methods
BINARY = "binary"            # exactly two levels
CATEGORICAL = "categorical"  # unordered levels -> contingency methods
IDENTIFIER = "identifier"    # IDs / keys -> excluded
DATETIME = "datetime"        # excluded (derive features yourself)
TEXT = "text"                # free text -> excluded
CONSTANT = "constant"        # one value -> excluded
EMPTY = "empty"              # all missing -> excluded

ANALYZABLE = {NUMERIC, ORDINAL, BINARY, CATEGORICAL}
ALL_TYPES = ANALYZABLE | {IDENTIFIER, DATETIME, TEXT, CONSTANT, EMPTY}

# Column-name hints ----------------------------------------------------------
_ID_NAME = re.compile(r"(^|_|\b)(id|uuid|guid|key|idx|index|row_?num|record)($|_|\b)|id$", re.I)
_CODE_NAME = re.compile(
    r"zip|postal|postcode|pincode|fips|phone|sku|account|acct|ssn|code|"
    r"area_?code|naics|sic|isbn|ean|upc", re.I)
_YEAR_NAME = re.compile(r"year|yr", re.I)
_FLAG_NAME = re.compile(r"flag|mask", re.I)

_BOOL_TOKENS = {
    frozenset({"yes", "no"}), frozenset({"y", "n"}), frozenset({"true", "false"}),
    frozenset({"t", "f"}), frozenset({"0", "1"}), frozenset({"on", "off"}),
    frozenset({"male", "female"}), frozenset({"m", "f"}),
    frozenset({"pass", "fail"}), frozenset({"positive", "negative"}),
}
_NUM_CLEAN = re.compile(r"[\s,$€£¥₹%]")
_NUMBER_LIKE = re.compile(r"^\(?[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?\)?$")


@dataclass
class ColumnInfo:
    name: str
    dtype: str
    semantic: str
    confidence: float
    reason: str
    n_unique: int = 0
    missing_frac: float = 0.0
    parse: str | None = None          # "numeric_text" when values must be cleaned
    needs_review: bool = False
    confirmed: bool = False           # set when the user validates/overrides
    levels: list | None = None        # optional explicit order for ordinal

    @property
    def analyzable(self) -> bool:
        return self.semantic in ANALYZABLE


def clean_numeric_text(s: pd.Series) -> pd.Series:
    """Turn strings like '$1,200', '12%', '(45)' into floats."""
    t = s.astype("string").str.strip()
    neg = t.str.match(r"^\(.*\)$", na=False)
    t = t.str.replace(_NUM_CLEAN, "", regex=True).str.strip("()")
    out = pd.to_numeric(t, errors="coerce")
    out[neg] = -out[neg]
    return out.astype(float)


def _detect_text_column(name: str, s: pd.Series, n: int) -> ColumnInfo:
    st = s.astype("string").str.strip()
    st = st[st != ""]
    nunique = st.nunique()
    lower = set(st.str.lower().unique()[:3])
    dtype = str(s.dtype)

    if nunique == 2 and frozenset(lower) in _BOOL_TOKENS:
        return ColumnInfo(name, dtype, BINARY, 0.95, f"two boolean-like text values {sorted(lower)}",
                          nunique)

    # Leading zeros ("02134") mean a code, not a number.
    has_leading_zero = st.str.match(r"^0\d+$", na=False).mean() > 0.01
    number_like = st.str.replace(_NUM_CLEAN, "", regex=True).str.match(_NUMBER_LIKE, na=False).mean()
    if number_like >= 0.95:
        if has_leading_zero or _CODE_NAME.search(name):
            why = "numeric-looking text with leading zeros" if has_leading_zero else \
                  f"numeric-looking text, name '{name}' suggests a code"
            if nunique / max(n, 1) > 0.95:
                return ColumnInfo(name, dtype, IDENTIFIER, 0.75, why + "; almost all unique", nunique,
                                  needs_review=True)
            return ColumnInfo(name, dtype, CATEGORICAL, 0.8, why, nunique, needs_review=True)
        parsed = clean_numeric_text(s).dropna()
        info = _detect_numeric_column(name, parsed, n, dtype)
        info.parse = "numeric_text"
        info.reason = f"{number_like:.0%} of text values parse as numbers; " + info.reason
        info.needs_review = True
        return info

    # Dates stored as text
    sample = st.sample(min(len(st), 500), random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dt = pd.to_datetime(sample, errors="coerce", format="mixed")
    if dt.notna().mean() >= 0.95:
        return ColumnInfo(name, dtype, DATETIME, 0.85, "text values parse as dates", nunique)

    ratio = nunique / max(n, 1)
    avg_words = sample.str.split().str.len().mean()
    avg_len = sample.str.len().mean()
    if avg_words >= 4 or (avg_len > 40 and ratio > 0.5):
        return ColumnInfo(name, dtype, TEXT, 0.85, f"free text (avg {avg_words:.1f} words)", nunique)
    if ratio > 0.95 and n >= 20:
        return ColumnInfo(name, dtype, IDENTIFIER, 0.8, f"{ratio:.0%} unique short strings", nunique)
    if nunique == 2:
        return ColumnInfo(name, dtype, BINARY, 0.9, "text with exactly two levels", nunique)
    conf = 0.9 if ratio < 0.5 else 0.65
    return ColumnInfo(name, dtype, CATEGORICAL, conf, f"text with {nunique} levels", nunique,
                      needs_review=conf < 0.75)


def _detect_numeric_column(name: str, x: pd.Series, n: int, dtype: str) -> ColumnInfo:
    x = x.astype(float)
    nunique = int(x.nunique())
    ratio = nunique / max(n, 1)
    is_int = bool(np.all(np.isclose(x, np.round(x))))

    if nunique == 2:
        return ColumnInfo(name, dtype, BINARY, 0.9, f"numeric with two values {sorted(x.unique())}",
                          nunique, needs_review=False)
    if is_int:
        if _ID_NAME.search(name) and not _YEAR_NAME.search(name):
            return ColumnInfo(name, dtype, IDENTIFIER, 0.9, f"integer column named like an ID ('{name}')",
                              nunique, needs_review=True)
        if _CODE_NAME.search(name):
            if ratio > 0.95:
                return ColumnInfo(name, dtype, IDENTIFIER, 0.8, f"integer codes ('{name}'), almost all unique",
                                  nunique, needs_review=True)
            return ColumnInfo(name, dtype, CATEGORICAL, 0.85,
                              f"integer codes: name '{name}' suggests zip/postal/code", nunique,
                              needs_review=True)
        if ratio > 0.95 and n >= 20:
            sx = np.sort(x.values)
            step = np.diff(sx)
            if len(step) and np.all(step == 1):
                return ColumnInfo(name, dtype, IDENTIFIER, 0.9, "consecutive unique integers (row index/ID)",
                                  nunique, needs_review=True)
            span = sx[-1] - sx[0] + 1
            if span <= 2 * nunique:   # IDs fill a dense range; quantities are spread out
                return ColumnInfo(name, dtype, IDENTIFIER, 0.7,
                                  f"{ratio:.0%} unique integers in a dense range - probably an ID",
                                  nunique, needs_review=True)
            return ColumnInfo(name, dtype, NUMERIC, 0.8,
                              f"{ratio:.0%} unique, widely spread integers - treated as a quantity", nunique)
        mn, mx = x.min(), x.max()
        xi = x.astype(np.int64)
        if (_FLAG_NAME.search(name) or (mn >= 0 and 4 <= nunique <= 64 and mx >= 8 and
                                        bool(np.all((xi & (xi - 1)) == 0)))):
            return ColumnInfo(name, dtype, CATEGORICAL, 0.7,
                              "flag/bitmask values (0 or powers of two, or name like 'flag'/'mask')",
                              nunique, needs_review=True)
        if 1800 <= mn and mx <= 2100 and (_YEAR_NAME.search(name) or nunique < 250):
            return ColumnInfo(name, dtype, NUMERIC, 0.7, "integers in 1800-2100: looks like a year", nunique,
                              needs_review=True)
        digits = x.abs().astype(np.int64).astype(str).str.len()
        if mn >= 0 and digits.nunique() == 1 and digits.iloc[0] >= 4 and ratio < 0.5:
            return ColumnInfo(name, dtype, CATEGORICAL, 0.55,
                              f"fixed-width {digits.iloc[0]}-digit integers with repeats - looks like a code",
                              nunique, needs_review=True)
        if nunique <= 10 and mn >= -10 and mx - mn + 1 <= 11:
            return ColumnInfo(name, dtype, ORDINAL, 0.6,
                              f"{nunique} distinct small integers ({int(mn)}..{int(mx)}) - rating/scale or category?",
                              nunique, needs_review=True)
        return ColumnInfo(name, dtype, NUMERIC, 0.85, "integer quantity", nunique)
    return ColumnInfo(name, dtype, NUMERIC, 0.95, "continuous numeric values", nunique)


def detect_column(s: pd.Series, name: str | None = None) -> ColumnInfo:
    name = str(name if name is not None else s.name)
    dtype = str(s.dtype)
    n_total = len(s)
    nn = s.dropna()
    if pd.api.types.is_string_dtype(s) or pd.api.types.is_object_dtype(s):
        nn = nn[nn.astype("string").str.strip() != ""]
    missing = 1 - len(nn) / max(n_total, 1)
    n = len(nn)

    if n == 0:
        info = ColumnInfo(name, dtype, EMPTY, 1.0, "all values missing")
    elif nn.nunique() == 1:
        info = ColumnInfo(name, dtype, CONSTANT, 1.0, f"single value {nn.iloc[0]!r}", 1)
    elif pd.api.types.is_bool_dtype(s):
        info = ColumnInfo(name, dtype, BINARY, 1.0, "boolean dtype", 2)
    elif pd.api.types.is_datetime64_any_dtype(s) or pd.api.types.is_timedelta64_dtype(s):
        info = ColumnInfo(name, dtype, DATETIME, 1.0, "datetime dtype", int(nn.nunique()))
    elif isinstance(s.dtype, pd.CategoricalDtype):
        ordered = s.cat.ordered
        info = ColumnInfo(name, dtype, ORDINAL if ordered else CATEGORICAL, 1.0,
                          "ordered categorical dtype" if ordered else "categorical dtype",
                          int(nn.nunique()),
                          levels=[str(c) for c in s.cat.categories] if ordered else None)
        if nn.nunique() == 2 and not ordered:
            info.semantic = BINARY
    elif pd.api.types.is_numeric_dtype(s):
        info = _detect_numeric_column(name, nn, n, dtype)
    else:
        try:
            info = _detect_text_column(name, nn, n)
        except Exception as exc:  # mixed python objects etc.
            info = ColumnInfo(name, dtype, TEXT, 0.4, f"unrecognised values ({exc.__class__.__name__})",
                              needs_review=True)
    info.missing_frac = round(float(missing), 4)
    if not info.n_unique:
        info.n_unique = int(nn.nunique()) if n else 0
    if info.confidence < 0.75:
        info.needs_review = True
    if missing > 0.5 and info.analyzable:
        info.reason += f"; {missing:.0%} missing"
        info.needs_review = True
    return info


@dataclass
class Schema:
    """Editable result of type detection. Review it, fix it, then analyze."""

    columns: dict[str, ColumnInfo] = field(default_factory=dict)

    # -- inspection ---------------------------------------------------------
    def to_frame(self) -> pd.DataFrame:
        rows = [{"column": c.name, "dtype": c.dtype, "inferred_type": c.semantic,
                 "confidence": c.confidence, "needs_review": c.needs_review and not c.confirmed,
                 "n_unique": c.n_unique, "missing": c.missing_frac, "reason": c.reason}
                for c in self.columns.values()]
        return pd.DataFrame(rows)

    def review(self) -> pd.DataFrame:
        """Return the detection table, flagged rows first."""
        return self.to_frame().sort_values(["needs_review", "confidence"], ascending=[False, True]) \
                              .reset_index(drop=True)

    @property
    def flagged(self) -> list[str]:
        return [c.name for c in self.columns.values() if c.needs_review and not c.confirmed]

    def analyzable(self) -> list[str]:
        return [c.name for c in self.columns.values() if c.analyzable]

    def __getitem__(self, col: str) -> ColumnInfo:
        return self.columns[col]

    def __repr__(self) -> str:
        df = self.to_frame()
        return f"Schema({len(df)} columns, {len(self.analyzable())} analyzable, " \
               f"{len(self.flagged)} need review)\n" + df.to_string(index=False)

    # -- editing ------------------------------------------------------------
    def set(self, col: str, semantic: str, levels: Iterable | None = None) -> "Schema":
        if semantic not in ALL_TYPES:
            raise ValueError(f"unknown type {semantic!r}; choose from {sorted(ALL_TYPES)}")
        c = self.columns[col]
        c.semantic, c.confirmed, c.confidence = semantic, True, 1.0
        c.reason = f"set by user (was: {c.reason})"
        if levels is not None:
            c.levels = [str(v) for v in levels]
        if semantic in (CATEGORICAL, BINARY, ORDINAL, IDENTIFIER):
            if c.parse == "numeric_text" and semantic != ORDINAL:
                c.parse = None
        return self

    def drop(self, *cols: str) -> "Schema":
        for col in cols:
            c = self.columns[col]
            c.semantic, c.confirmed = IDENTIFIER, True
            c.reason = "excluded by user"
        return self

    def confirm(self, *cols: str) -> "Schema":
        """Accept the inferred type for the given columns (all flagged if none given)."""
        for col in cols or self.flagged:
            self.columns[col].confirmed = True
        return self

    def interactive_review(self, input_fn=input, print_fn=print) -> "Schema":
        """Prompt for each flagged column. Enter accepts, or type a new type."""
        for col in self.flagged:
            c = self.columns[col]
            print_fn(f"\n{col!r}: inferred {c.semantic} ({c.confidence:.0%}) - {c.reason}")
            ans = input_fn(f"  Enter = accept, or type one of {sorted(ALL_TYPES)} / 'drop': ").strip().lower()
            if not ans:
                c.confirmed = True
            elif ans == "drop":
                self.drop(col)
            else:
                self.set(col, ans)
        return self

    # -- persistence --------------------------------------------------------
    def to_json(self, path: str | None = None) -> str:
        text = json.dumps({k: asdict(v) for k, v in self.columns.items()}, indent=2)
        if path:
            with open(path, "w") as f:
                f.write(text)
        return text

    @classmethod
    def from_json(cls, path_or_text: str) -> "Schema":
        text = path_or_text
        if not path_or_text.lstrip().startswith("{"):
            with open(path_or_text) as f:
                text = f.read()
        return cls({k: ColumnInfo(**v) for k, v in json.loads(text).items()})


def detect(df: pd.DataFrame) -> Schema:
    """Infer a semantic type for every column of ``df``."""
    df = _as_frame(df)
    return Schema({str(c): detect_column(df[c], str(c)) for c in df.columns})


def _as_frame(data) -> pd.DataFrame:
    """Accept pandas DataFrames and anything with ``to_pandas`` (astropy, polars, pyarrow)."""
    if isinstance(data, pd.DataFrame):
        return data
    if hasattr(data, "to_pandas"):
        return data.to_pandas()
    return pd.DataFrame(data)


def prepare(df: pd.DataFrame, schema: Schema, max_levels: int = 50,
            min_level_count: int = 5) -> tuple[pd.DataFrame, list[str]]:
    """Apply the schema: clean/convert columns, lump rare levels, drop the rest.

    Returns the prepared frame (analyzable columns only) and a list of notes.
    """
    df = _as_frame(df)
    out, notes = {}, []
    for name, c in schema.columns.items():
        if not c.analyzable:
            continue
        s = df[name] if name in df.columns else df[_match_col(df, name)]
        if c.semantic == NUMERIC:
            v = clean_numeric_text(s) if c.parse == "numeric_text" or not pd.api.types.is_numeric_dtype(s) \
                else pd.to_numeric(s, errors="coerce").astype(float)
            out[name] = v
        elif c.semantic == ORDINAL:
            if c.levels:
                cat = pd.Categorical(s.astype("string"), categories=c.levels, ordered=True)
                out[name] = pd.Series(cat.codes, index=s.index).replace(-1, np.nan).astype(float)
            elif pd.api.types.is_numeric_dtype(s) or c.parse == "numeric_text":
                out[name] = clean_numeric_text(s) if c.parse else s.astype(float)
            else:
                notes.append(f"'{name}': ordinal text without level order; treated as categorical")
                c.semantic = CATEGORICAL
                out[name] = _as_category(s)
        else:
            cat = _as_category(s)
            counts = cat.value_counts()
            rare = counts[counts < min_level_count].index
            if len(rare) and len(counts) - len(rare) >= 2:
                cat = cat.where(~cat.isin(rare), "__other__")
                notes.append(f"'{name}': lumped {len(rare)} rare levels (<{min_level_count} rows) into '__other__'")
            if cat.nunique() > max_levels:
                top = cat.value_counts().index[:max_levels - 1]
                cat = cat.where(cat.isin(top) | cat.isna(), "__other__")
                notes.append(f"'{name}': kept top {max_levels - 1} levels, rest -> '__other__'")
            out[name] = cat
    return pd.DataFrame(out, index=df.index), notes


def _as_category(s: pd.Series) -> pd.Series:
    t = s.astype("string").str.strip()
    t = t.mask(t == "")
    if pd.api.types.is_numeric_dtype(s):
        # 3.0 and 3 are the same code
        t = s.map(lambda v: np.nan if pd.isna(v) else (str(int(v)) if float(v).is_integer() else str(v)))
    return t.astype(object).where(t.notna(), np.nan)


def _match_col(df: pd.DataFrame, name: str):
    for c in df.columns:
        if str(c) == name:
            return c
    raise KeyError(name)
