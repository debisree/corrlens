"""corrlens - automated, assumption-aware correlation and association analysis.

    >>> import corrlens
    >>> schema = corrlens.detect(df)      # infer semantic types
    >>> schema.review()                   # see what needs confirming
    >>> schema.set("zip", "categorical").drop("customer_id").confirm()
    >>> clean_df = corrlens.convert(df, schema)   # typed copy of your data
    >>> report = corrlens.analyze(df, schema)    # missing="pairwise" | "listwise" | "impute"
    >>> print(report.summary()); report.findings; report.plot(); report.to_html("report.html")
"""

from .api import analyze
from .convert import convert
from .detect import ColumnInfo, Schema, detect
from .report import Report

__all__ = ["analyze", "convert", "detect", "Schema", "ColumnInfo", "Report"]
__version__ = "0.2.0"
