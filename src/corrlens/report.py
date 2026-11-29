"""Report object: findings table, p-value matrices, heatmaps, narrative, export."""

from __future__ import annotations

import base64
import html
import io
import os
import webbrowser
from pathlib import Path
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import pandas as pd

from .detect import BINARY, CATEGORICAL, NUMERIC, ORDINAL, Schema
from .stats import PairResult


def _in_notebook() -> bool:
    """True when running in a Jupyter kernel (notebook, JupyterLab, VS Code)."""
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    shell = get_ipython()
    return shell is not None and type(shell).__name__ == "ZMQInteractiveShell"


class HTMLReport(str):
    """HTML text returned by :meth:`Report.to_html`.

    Behaves exactly like ``str`` but shows a short summary in notebooks and
    the REPL instead of dumping the whole document.
    """

    path: Path | None = None

    def __repr__(self) -> str:
        size = f"{len(self.encode()) / 1024:.0f} KB"
        where = f" written to {self.path}" if self.path else " (not written; pass a path)"
        return f"<corrlens HTML report, {size}{where}>"

    def _repr_pretty_(self, p, cycle):
        p.text(repr(self))

    def open(self) -> None:
        """Open the written report in a new browser tab."""
        if self.path is None:
            raise ValueError("report was not written to a file")
        webbrowser.open_new_tab(self.path.as_uri())


_NUMLIKE = {NUMERIC, ORDINAL}
_CATLIKE = {CATEGORICAL, BINARY}


@dataclass
class Report:
    results: list[PairResult]
    schema: Schema
    alpha: float
    correction: str
    n_rows: int
    n_rows_used: int
    notes: list[str] = field(default_factory=list)
    missing: str = "pairwise"              # strategy actually used
    missing_requested: str = "pairwise"    # strategy asked for
    _source: pd.DataFrame | None = field(default=None, repr=False)

    @cached_property
    def clean_df(self) -> pd.DataFrame:
        """The full input converted to proper dtypes (see :func:`corrlens.convert`). Not imputed."""
        if self._source is None:
            raise ValueError("no source data attached to this report")
        from .convert import convert
        return convert(self._source, self.schema)

    # -- tables -----------------------------------------------------------
    @property
    def findings(self) -> pd.DataFrame:
        """One row per tested pair, strongest significant first."""
        rows = []
        for r in self.results:
            rows.append({
                "var1": r.var1, "var2": r.var2, "types": f"{r.type1}–{r.type2}", "test": r.test,
                "statistic": r.statistic, "effect_measure": r.effect_measure, "effect": r.effect,
                "strength": r.strength_label, "p_value": r.p_value, "p_adj": r.p_adj,
                "significant": r.significant, "n": r.n, "why_this_test": r.reason,
                "warnings": "; ".join(r.warnings), "interpretation": r.interpretation,
            })
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        df["_abs"] = df["effect"].abs()
        df = df.sort_values(["significant", "_abs"], ascending=[False, False]).drop(columns="_abs")
        return df.reset_index(drop=True)

    @property
    def significant(self) -> pd.DataFrame:
        f = self.findings
        return f[f["significant"]].reset_index(drop=True) if not f.empty else f

    def _matrix(self, field_: str, kinds=None) -> pd.DataFrame:
        cols = self.schema.analyzable()
        m = pd.DataFrame(np.nan, index=cols, columns=cols)
        for r in self.results:
            v = getattr(r, field_)
            m.loc[r.var1, r.var2] = v
            m.loc[r.var2, r.var1] = v
        return m

    def pvalue_matrix(self, adjusted: bool = True) -> pd.DataFrame:
        """Square matrix of (adjusted) p-values for every tested pair."""
        m = self._matrix("p_adj" if adjusted else "p_value")
        used = [c for c in m.columns if m[c].notna().any()]
        return m.loc[used, used]

    def _types(self):
        return {c: self.schema[c].semantic for c in self.schema.analyzable()}

    def matrices(self) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
        """{family: (effect matrix, adjusted p matrix)} for numeric, categorical, mixed."""
        t = self._types()
        eff, padj = self._matrix("effect"), self._matrix("p_adj")
        num = [c for c, k in t.items() if k in _NUMLIKE and eff[c].notna().any()]
        cat = [c for c, k in t.items() if k in _CATLIKE and eff[c].notna().any()]
        out = {}
        if len(num) >= 2:
            out["numeric"] = (eff.loc[num, num], padj.loc[num, num])
        if len(cat) >= 2:
            out["categorical"] = (eff.loc[cat, cat], padj.loc[cat, cat])
        if num and cat:
            out["mixed"] = (eff.loc[cat, num], padj.loc[cat, num])
        return out

    # -- plots ------------------------------------------------------------
    def plot(self, which: str | None = None):
        """Return {family: matplotlib Figure} (or one Figure if ``which`` given)."""
        from .plots import heatmap
        titles = {
            "numeric": ("Numeric ↔ numeric correlation", "coefficient (Pearson / Spearman / Kendall)", True, True),
            "categorical": ("Categorical ↔ categorical association", "Cramér's V (bias-corrected)", False, True),
            "mixed": ("Categorical ↔ numeric effect size", "|r| / η / ε  (group-difference strength)", False, False),
        }
        figs = {}
        for fam, (e, p) in self.matrices().items():
            if which and fam != which:
                continue
            title, measure, signed, tri = titles[fam]
            vals = e if signed else e.abs()
            figs[fam] = heatmap(vals, p, title, measure, signed, self.alpha, triangle=tri)
        return figs[which] if which else figs

    def save_plots(self, prefix: str = "corrlens") -> list[str]:
        paths = []
        for fam, fig in self.plot().items():
            path = f"{prefix}_{fam}_heatmap.png"
            fig.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
            paths.append(path)
        return paths

    # -- narrative --------------------------------------------------------
    def summary(self, top: int = 10) -> str:
        f = self.findings
        sch = self.schema
        excluded = [c for c in sch.columns.values() if not c.analyzable]
        lines = [
            "CORRLENS ANALYSIS SUMMARY",
            "=" * 25,
            f"Rows: {self.n_rows:,}" + (f" (sampled {self.n_rows_used:,} for testing)"
                                        if self.n_rows_used < self.n_rows else ""),
            f"Columns analysed: {len(sch.analyzable())} of {len(sch.columns)}  |  pairs tested: {len(f)}",
            f"Multiple-testing correction: {self.correction}, alpha={self.alpha}",
            f"Missing values: {self.missing}" + (f" (requested '{self.missing_requested}', see notes)"
                                                 if self.missing != self.missing_requested else ""),
        ]
        if self.missing == "impute":
            lines.append("!! Values were IMPUTED (median/mode): correlations may be understated.")
        if excluded:
            lines.append("Excluded: " + ", ".join(f"{c.name} ({c.semantic})" for c in excluded))
        if sch.flagged:
            lines.append(f"!! {len(sch.flagged)} column type(s) were NOT confirmed by you: "
                         f"{', '.join(sch.flagged)}. Review with schema.review().")
        lines.append("")
        if f.empty:
            lines.append("No pairs could be tested.")
            return "\n".join(lines)
        sig = f[f["significant"]]
        meaningful = sig[sig["strength"] != "negligible"]
        lines.append(f"{len(sig)} of {len(f)} pairs are significant after correction; "
                     f"{len(meaningful)} of those have at least a weak effect.")
        lines.append("")
        if len(meaningful):
            lines.append("KEY FINDINGS")
            for i, row in enumerate(meaningful.head(top).itertuples(), 1):
                lines.append(f" {i}. {row.interpretation}")
        dup = f[(f["effect"].abs() >= 0.95) & f["significant"]]
        if len(dup):
            lines.append("")
            lines.append("POSSIBLE REDUNDANCY (|effect| >= 0.95): " +
                         ", ".join(f"{a}~{b}" for a, b in zip(dup.var1, dup.var2)) +
                         " - consider dropping one of each pair before modelling.")
        trivial = sig[sig["strength"] == "negligible"]
        if len(trivial):
            lines.append("")
            lines.append(f"{len(trivial)} significant pair(s) have negligible effect size - "
                         "likely an artefact of large n, not a practical relationship.")
        warned = f[f["warnings"] != ""]
        if len(warned):
            lines.append("")
            lines.append("ASSUMPTION WARNINGS")
            for row in warned.head(top).itertuples():
                lines.append(f" - {row.var1} / {row.var2}: {row.warnings}")
        if self.notes:
            lines.append("")
            lines.append("DATA PREPARATION NOTES")
            lines += [f" - {n}" for n in self.notes]
        lines.append("")
        lines.append("Reminder: association is not causation; confounders can create or hide relationships.")
        return "\n".join(lines)

    def __repr__(self):
        return self.summary()

    # -- export -----------------------------------------------------------
    def to_csv(self, path: str) -> None:
        self.findings.to_csv(path, index=False)

    def to_html(self, path: str | os.PathLike | None = None, open_browser: bool | None = None) -> "HTMLReport":
        """Build the self-contained HTML report and optionally write it to ``path``.

        Parameters
        ----------
        path : str or path-like, optional
            File to write. If omitted, nothing is written.
        open_browser : bool, optional
            Open the written file in a new tab of the default web browser.
            ``None`` (default) opens it when running inside a Jupyter notebook
            and a ``path`` was given. Set the environment variable
            ``CORRLENS_NO_BROWSER=1`` to disable the automatic opening.

        Returns
        -------
        HTMLReport
            The HTML text (a ``str`` subclass, so existing code keeps working).
            Its ``.path`` attribute holds the written file; in a notebook it
            displays as a one-line summary instead of the raw markup.
        """
        def fig_b64(fig):
            buf = io.BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight", facecolor=fig.get_facecolor())
            return base64.b64encode(buf.getvalue()).decode()

        imgs = "".join(f'<figure><img alt="{fam} heatmap" src="data:image/png;base64,{fig_b64(fig)}"></figure>'
                       for fam, fig in self.plot().items())
        f = self.findings.copy()
        for c in ("statistic", "effect"):
            f[c] = f[c].map(lambda v: f"{v:.3f}")
        for c in ("p_value", "p_adj"):
            f[c] = f[c].map(lambda v: f"{v:.2e}" if v < 0.001 else f"{v:.3f}")
        pm = self.pvalue_matrix().map(lambda v: "" if pd.isna(v) else (f"{v:.1e}" if v < 0.001 else f"{v:.3f}"))
        doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>corrlens report</title>
<style>
body{{font-family:system-ui,-apple-system,Segoe UI,sans-serif;color:#0b0b0b;background:#fcfcfb;
max-width:1200px;margin:2rem auto;padding:0 1rem;line-height:1.45}}
h1{{font-size:1.6rem}} h2{{font-size:1.15rem;margin-top:2rem;border-bottom:1px solid #e5e4df;padding-bottom:.3rem}}
pre{{background:#f4f3ef;padding:1rem;border-radius:6px;white-space:pre-wrap;font-size:.85rem}}
table{{border-collapse:collapse;font-size:.78rem;width:100%}} th,td{{padding:4px 6px;border-bottom:1px solid #e5e4df;
text-align:left;vertical-align:top}} th{{color:#52514e;position:sticky;top:0;background:#fcfcfb}}
tr.sig td{{background:#f2f7fe}} figure{{display:inline-block;margin:0 1rem 1rem 0}} img{{max-width:100%}}
.scroll{{overflow:auto;max-height:600px}}
</style></head><body>
<h1>Correlation &amp; association report</h1>
<h2>Summary</h2><pre>{html.escape(self.summary())}</pre>
<h2>Heatmaps</h2>{imgs}
<h2>Findings</h2><div class="scroll">{self._html_table(f)}</div>
<h2>Adjusted p-value matrix</h2><div class="scroll">{pm.to_html(border=0)}</div>
<h2>Column types</h2><div class="scroll">{self.schema.review().to_html(index=False, border=0)}</div>
<p style="color:#898781;font-size:.75rem">Generated by corrlens.</p>
</body></html>"""
        out = None
        if path:
            out = Path(path).expanduser().resolve()
            out.write_text(doc, encoding="utf-8")
        result = HTMLReport(doc)
        result.path = out
        if open_browser is None:
            open_browser = out is not None and _in_notebook() and not os.environ.get("CORRLENS_NO_BROWSER")
        if open_browser:
            if out is None:
                raise ValueError("open_browser=True needs a path to write the report to")
            webbrowser.open_new_tab(out.as_uri())
        return result

    def show(self) -> "HTMLReport":
        """Write the report to a temporary file and open it in a browser tab."""
        import tempfile
        tmp = Path(tempfile.gettempdir()) / f"corrlens_report_{id(self):x}.html"
        return self.to_html(tmp, open_browser=True)

    @staticmethod
    def _html_table(f: pd.DataFrame) -> str:
        head = "".join(f"<th>{html.escape(str(c))}</th>" for c in f.columns)
        body = []
        for _, row in f.iterrows():
            cls = ' class="sig"' if row["significant"] else ""
            body.append(f"<tr{cls}>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in row) + "</tr>")
        return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"
