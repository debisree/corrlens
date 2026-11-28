"""Heatmaps. One matrix per measure family so different scales are never mixed."""

from __future__ import annotations

import numpy as np
import pandas as pd

# Palette: diverging blue <-> gray <-> red, sequential single-hue blue.
_INK, _INK2, _MUTED = "#0b0b0b", "#52514e", "#898781"
_SURFACE, _NEUTRAL = "#fcfcfb", "#f0efec"
_DIVERGING = ["#104281", "#256abf", "#6da7ec", "#b7d3f6", _NEUTRAL, "#f6c1bd", "#ec8a87", "#e34948", "#a12b2b"]
_SEQUENTIAL = ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def _cmap(colors, name):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(name, colors)


def _stars(p):
    if not np.isfinite(p):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def heatmap(values: pd.DataFrame, padj: pd.DataFrame, title: str, measure: str, signed: bool,
            alpha: float = 0.05, triangle: bool = True, ax=None):
    """Draw one annotated heatmap; non-significant cells are faded and hatched."""
    import matplotlib.pyplot as plt

    rows, cols = list(values.index), list(values.columns)
    nr, nc = len(rows), len(cols)
    if ax is None:
        w = max(4.5, 0.62 * nc + 2.8)
        h = max(3.2, 0.5 * nr + 1.8)
        fig, ax = plt.subplots(figsize=(w, h), dpi=130)
    fig = ax.figure
    fig.patch.set_facecolor(_SURFACE)
    ax.set_facecolor(_SURFACE)
    v = values.to_numpy(float)
    mask = np.zeros_like(v, dtype=bool)
    if triangle and rows == cols:
        mask = np.triu(np.ones_like(v, dtype=bool), k=0)
    show = np.ma.array(v, mask=mask | ~np.isfinite(v))
    cmap = _cmap(_DIVERGING if signed else _SEQUENTIAL, "corrlens").with_extremes(bad=_SURFACE)
    im = ax.imshow(show, cmap=cmap, vmin=-1 if signed else 0, vmax=1, aspect="auto")

    annotate = nr * nc <= 400
    pa = padj.reindex(index=rows, columns=cols).to_numpy(float)
    for i in range(nr):
        for j in range(nc):
            if mask[i, j] or not np.isfinite(v[i, j]):
                continue
            sig = np.isfinite(pa[i, j]) and pa[i, j] < alpha
            if not sig:
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, facecolor=_SURFACE, alpha=.72,
                                           edgecolor="none"))
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, hatch="////",
                                           edgecolor="#d9d8d3", linewidth=0))
            if annotate:
                dark_bg = sig and abs(v[i, j]) > 0.55
                ax.text(j, i, f"{v[i, j]:.2f}{_stars(pa[i, j])}", ha="center", va="center",
                        fontsize=7.5 if nc > 10 else 8.5,
                        color="#ffffff" if dark_bg else (_INK if sig else _MUTED))
    # 2px-ish surface gaps between cells
    ax.set_xticks(np.arange(-.5, nc, 1), minor=True)
    ax.set_yticks(np.arange(-.5, nr, 1), minor=True)
    ax.grid(which="minor", color=_SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_xticks(range(nc), cols, rotation=40, ha="right", fontsize=8.5, color=_INK2)
    ax.set_yticks(range(nr), rows, fontsize=8.5, color=_INK2)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    if triangle and rows == cols and nr > 1:
        ax.set_xlim(-.5, nc - 1.5)
        ax.set_ylim(nr - .5, .5)
    ax.set_title(title, loc="left", fontsize=11, color=_INK, pad=10, fontweight="bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7.5, colors=_INK2, length=0)
    cb.set_label(measure, fontsize=8, color=_INK2)
    fig.text(0.01, 0.005, f"Hatched = not significant after correction (α={alpha}).  * <.05  ** <.01  *** <.001",
             fontsize=7, color=_MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig
