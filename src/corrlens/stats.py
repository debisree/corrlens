"""Pairwise association tests chosen by the semantic types of each pair.

Every pair yields one *primary* test (used for the p-value and the conclusion),
an effect size on a 0-1 strength scale (for comparability and heatmaps), the
signed coefficient where direction exists, secondary statistics, and warnings
about assumptions that were checked.
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from .detect import BINARY, CATEGORICAL, NUMERIC, ORDINAL

KENDALL_MAX_N = 5000
SHAPIRO_MAX_N = 5000


@dataclass
class PairResult:
    var1: str
    var2: str
    type1: str
    type2: str
    test: str
    statistic: float
    p_value: float
    effect_measure: str
    effect: float               # signed where meaningful (r, rho), else >= 0
    strength: float             # |effect| mapped to 0..1
    n: int
    secondary: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    reason: str = ""            # why this test was chosen
    p_adj: float = np.nan
    significant: bool = False
    strength_label: str = ""
    interpretation: str = ""


# -- helpers ----------------------------------------------------------------
def _looks_normal(x: np.ndarray) -> bool:
    """Approximate normality check that does not collapse at large n.

    For small samples a Shapiro-Wilk test is used; for large samples tests
    reject trivial deviations, so shape (skew / excess kurtosis) is used.
    """
    x = x[np.isfinite(x)]
    if len(x) < 8 or np.ptp(x) == 0:
        return False
    if len(x) <= 300:
        return stats.shapiro(x).pvalue > 0.05
    return abs(stats.skew(x)) < 1.0 and abs(stats.kurtosis(x)) < 3.0


def _outlier_frac(x: np.ndarray) -> float:
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    if iqr == 0:
        return 0.0
    return float(np.mean((x < q1 - 3 * iqr) | (x > q3 + 3 * iqr)))


def strength_label(s: float) -> str:
    if not np.isfinite(s):
        return "n/a"
    s = abs(s)
    if s < 0.1:
        return "negligible"
    if s < 0.3:
        return "weak"
    if s < 0.5:
        return "moderate"
    if s < 0.7:
        return "strong"
    return "very strong"


def cramers_v_corrected(table: np.ndarray, chi2: float) -> float:
    """Bias-corrected Cramér's V (Bergsma 2013)."""
    n = table.sum()
    r, k = table.shape
    phi2 = chi2 / n
    phi2c = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    rc = r - (r - 1) ** 2 / (n - 1)
    kc = k - (k - 1) ** 2 / (n - 1)
    denom = min(kc - 1, rc - 1)
    return float(np.sqrt(phi2c / denom)) if denom > 0 else 0.0


def theils_u(x: pd.Series, y: pd.Series) -> float:
    """Uncertainty coefficient U(x|y): fraction of x's entropy explained by y."""
    def entropy(p):
        p = p[p > 0]
        return -np.sum(p * np.log(p))
    px = x.value_counts(normalize=True).values
    hx = entropy(px)
    if hx == 0:
        return 1.0
    joint = pd.crosstab(x, y, normalize=True).values
    py = joint.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        cond = joint / py
        hxy = -np.nansum(joint * np.where(joint > 0, np.log(cond), 0))
    return float((hx - hxy) / hx)


# -- tests per pair type ------------------------------------------------------
def num_num(a: str, b: str, x: pd.Series, y: pd.Series, ta: str, tb: str) -> PairResult | None:
    m = x.notna() & y.notna()
    xv, yv = x[m].to_numpy(float), y[m].to_numpy(float)
    n = len(xv)
    if n < 5 or np.ptp(xv) == 0 or np.ptp(yv) == 0:
        return None
    warns = []
    rho, p_s = stats.spearmanr(xv, yv)
    r, p_p = stats.pearsonr(xv, yv)
    sec = {"pearson_r": float(r), "pearson_p": float(p_p), "spearman_rho": float(rho), "spearman_p": float(p_s)}
    if n <= KENDALL_MAX_N:
        tau, p_k = stats.kendalltau(xv, yv)
        sec.update(kendall_tau=float(tau), kendall_p=float(p_k))

    ordinal = ORDINAL in (ta, tb)
    normal = _looks_normal(xv) and _looks_normal(yv)
    outl = max(_outlier_frac(xv), _outlier_frac(yv))
    if ordinal:
        use, why = "spearman", "ordinal variable -> rank correlation"
    elif normal and outl < 0.01:
        use, why = "pearson", "both roughly normal, few outliers -> Pearson"
    else:
        bits = [] if normal else ["non-normal distribution"]
        if outl >= 0.01:
            bits.append(f"{outl:.1%} extreme outliers")
        use, why = "spearman", " and ".join(bits) + " -> Spearman (rank-based, robust)"
    if n < 30 and "kendall_tau" in sec:
        use, why = "kendall", f"small sample (n={n}) -> Kendall's tau"
    if abs(r - rho) > 0.2:
        warns.append(f"Pearson ({r:.2f}) and Spearman ({rho:.2f}) disagree: relationship may be "
                     "non-linear or driven by outliers - inspect a scatter plot")
    if use == "pearson":
        eff, p, stat, name = r, p_p, r, "Pearson r"
    elif use == "kendall":
        eff, p, stat, name = sec["kendall_tau"], sec["kendall_p"], sec["kendall_tau"], "Kendall tau"
    else:
        eff, p, stat, name = rho, p_s, rho, "Spearman rho"
    return PairResult(a, b, ta, tb, {"pearson": "Pearson correlation", "spearman": "Spearman correlation",
                                     "kendall": "Kendall correlation"}[use],
                      float(stat), float(p), name, float(eff), float(abs(eff)), n, sec, warns, why)


def cat_cat(a: str, b: str, x: pd.Series, y: pd.Series, ta: str, tb: str) -> PairResult | None:
    m = x.notna() & y.notna()
    xs, ys = x[m], y[m]
    if xs.nunique() < 2 or ys.nunique() < 2:
        return None
    ct = pd.crosstab(xs, ys)
    table = ct.to_numpy()
    n = int(table.sum())
    warns = []
    chi2, p, dof, expected = stats.chi2_contingency(table, correction=False)
    v = cramers_v_corrected(table, chi2)
    low = float(np.mean(expected < 5))
    sec = {"chi2": float(chi2), "dof": int(dof), "cramers_v": v,
           "theils_u_1given2": theils_u(xs, ys), "theils_u_2given1": theils_u(ys, xs),
           "pct_cells_expected_lt5": round(low * 100, 1)}
    if table.shape == (2, 2) and expected.min() < 5:
        odds, p_f = stats.fisher_exact(table)
        sec["odds_ratio"] = float(odds)
        return PairResult(a, b, ta, tb, "Fisher's exact test", float(odds), float(p_f), "Cramér's V (corrected)",
                          v, v, n, sec, warns, "2x2 table with expected counts < 5 -> Fisher's exact")
    test, why = "Chi-square test of independence", "two categorical variables -> chi-square"
    if low > 0.2:
        try:
            res = stats.chi2_contingency(table, correction=False,
                                         method=stats.MonteCarloMethod(n_resamples=2999,
                                                                       rng=np.random.default_rng(0)))
            p = float(res.pvalue)
            test = "Chi-square (Monte Carlo p-value)"
            why = f"{low:.0%} of cells have expected count < 5 -> Monte Carlo p-value"
        except Exception:
            warns.append(f"{low:.0%} of cells have expected count < 5; chi-square p-value may be unreliable")
    if table.shape == (2, 2):
        sec["phi"] = float(np.sqrt(chi2 / n))
    return PairResult(a, b, ta, tb, test, float(chi2), float(p), "Cramér's V (corrected)", v, v, n, sec, warns, why)


def cat_num(a: str, b: str, cat: pd.Series, num: pd.Series, ta: str, tb: str) -> PairResult | None:
    """``a``/``cat`` is the categorical variable, ``b``/``num`` the numeric one."""
    m = cat.notna() & num.notna()
    c, v = cat[m], num[m].astype(float)
    groups = [g.to_numpy() for _, g in v.groupby(c, observed=True) if len(g) >= 2]
    k = len(groups)
    n = int(sum(len(g) for g in groups))
    if k < 2 or np.ptp(v) == 0:
        return None
    warns = []
    normal = all(_looks_normal(g) for g in groups if len(g) >= 8) and min(len(g) for g in groups) >= 8
    large = min(len(g) for g in groups) >= 30
    # eta (correlation ratio) always reported
    allv = np.concatenate(groups)
    grand = allv.mean()
    ss_b = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ss_t = ((allv - grand) ** 2).sum()
    eta2 = float(ss_b / ss_t) if ss_t > 0 else 0.0
    sec = {"eta_squared": eta2, "eta": float(np.sqrt(eta2)), "n_groups": k}
    if ORDINAL == tb:
        normal = False
    if k == 2:
        g1, g2 = groups
        if normal or (large and tb != ORDINAL):
            t, p = stats.ttest_ind(g1, g2, equal_var=False)
            pooled = np.sqrt((g1.var(ddof=1) + g2.var(ddof=1)) / 2)
            d = (g1.mean() - g2.mean()) / pooled if pooled > 0 else 0.0
            r_pb = stats.pearsonr(np.r_[np.zeros(len(g1)), np.ones(len(g2))], np.r_[g1, g2])[0]
            sec.update(cohens_d=float(d), point_biserial_r=float(r_pb))
            return PairResult(a, b, ta, tb, "Welch's t-test", float(t), float(p), "point-biserial |r|",
                              float(abs(r_pb)), float(abs(r_pb)), n, sec, warns,
                              "2 groups, roughly normal or large -> Welch's t-test")
        u, p = stats.mannwhitneyu(g1, g2, alternative="two-sided")
        rbc = 1 - 2 * u / (len(g1) * len(g2))
        sec["rank_biserial"] = float(rbc)
        return PairResult(a, b, ta, tb, "Mann-Whitney U", float(u), float(p), "rank-biserial |r|",
                          float(abs(rbc)), float(abs(rbc)), n, sec, warns,
                          "2 groups, non-normal or ordinal -> Mann-Whitney U")
    if normal:
        if n > 5000:   # Levene rejects trivial differences at large n; use the variance ratio
            vars_ = [g.var(ddof=1) for g in groups]
            equal_var = max(vars_) / max(min(vars_), 1e-300) < 4
            why_unequal = "group variances differ more than 4x"
        else:
            equal_var = stats.levene(*groups).pvalue > 0.05
            why_unequal = "unequal group variances (Levene p<0.05)"
        if equal_var:
            f, p = stats.f_oneway(*groups)
            return PairResult(a, b, ta, tb, "One-way ANOVA", float(f), float(p), "eta (sqrt eta²)",
                              float(np.sqrt(eta2)), float(np.sqrt(eta2)), n, sec, warns,
                              f"{k} groups, normal, equal variances -> ANOVA")
        warns.append(f"{why_unequal}; used Kruskal-Wallis")
    h, p = stats.kruskal(*groups)
    eps2 = float(max(0.0, (h - k + 1) / (n - k))) if n > k else 0.0
    sec["epsilon_squared"] = eps2
    return PairResult(a, b, ta, tb, "Kruskal-Wallis H", float(h), float(p), "epsilon (sqrt ε²)",
                      float(np.sqrt(eps2)), float(np.sqrt(eps2)), n, sec, warns,
                      f"{k} groups, non-normal/unequal variance/ordinal -> Kruskal-Wallis")


# -- correction -------------------------------------------------------------
def adjust_pvalues(p: np.ndarray, method: str = "fdr_bh") -> np.ndarray:
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    m = len(pv)
    if m == 0:
        return out
    if method == "bonferroni":
        out[ok] = np.minimum(pv * m, 1.0)
    elif method == "fdr_bh":
        order = np.argsort(pv)
        ranked = pv[order] * m / np.arange(1, m + 1)
        ranked = np.minimum.accumulate(ranked[::-1])[::-1]
        adj = np.empty(m)
        adj[order] = np.minimum(ranked, 1.0)
        out[ok] = adj
    elif method in (None, "none"):
        out[ok] = pv
    else:
        raise ValueError("correction must be 'fdr_bh', 'bonferroni' or 'none'")
    return out


def fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "n/a"
    if p < 1e-300:
        return "<1e-300"
    return f"{p:.3g}"


def _interpret(r: PairResult, alpha: float) -> str:
    lab = r.strength_label
    if not r.significant:
        return (f"No reliable association between {r.var1} and {r.var2} "
                f"(adjusted p={fmt_p(r.p_adj)}, {r.effect_measure}={r.effect:.2f}, n={r.n}).")
    if r.type1 in (NUMERIC, ORDINAL) and r.type2 in (NUMERIC, ORDINAL):
        direction = "positive" if r.effect > 0 else "negative"
        kind = "linear" if r.test.startswith("Pearson") else "monotonic"
        trend = "rises" if r.effect > 0 else "falls"
        s = (f"{r.var1} and {r.var2} have a {lab} {direction} {kind} relationship "
             f"({r.effect_measure}={r.effect:.2f}, adjusted p={fmt_p(r.p_adj)}, n={r.n}): "
             f"as {r.var1} increases, {r.var2} tends to {trend[:-1]}.")
    elif r.type1 in (CATEGORICAL, BINARY) and r.type2 in (CATEGORICAL, BINARY):
        s = (f"{r.var1} and {r.var2} are not independent: {lab} association "
             f"({r.effect_measure}={r.effect:.2f}, adjusted p={fmt_p(r.p_adj)}, n={r.n}).")
    else:
        s = (f"{r.var2} differs across {r.var1} groups: {lab} effect "
             f"({r.test}, {r.effect_measure}={r.effect:.2f}, adjusted p={fmt_p(r.p_adj)}, n={r.n}).")
    if lab == "negligible":
        s += " Statistically significant but too small to matter in practice (large n)."
    return s


def run_all(data: pd.DataFrame, types: dict[str, str], alpha: float = 0.05,
            correction: str = "fdr_bh", min_strength: float = 0.1) -> list[PairResult]:
    results: list[PairResult] = []
    cols = list(data.columns)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for a, b in itertools.combinations(cols, 2):
            ta, tb = types[a], types[b]
            numlike = {NUMERIC, ORDINAL}
            catlike = {CATEGORICAL, BINARY}
            if ta in numlike and tb in numlike:
                r = num_num(a, b, data[a], data[b], ta, tb)
            elif ta in catlike and tb in catlike:
                r = cat_cat(a, b, data[a], data[b], ta, tb)
            elif ta in catlike:
                r = cat_num(a, b, data[a], data[b], ta, tb)
            else:
                r = cat_num(b, a, data[b], data[a], tb, ta)
            if r is not None:
                if r.n < 30:
                    r.warnings.append(f"small sample (n={r.n}); low power")
                results.append(r)
    padj = adjust_pvalues(np.array([r.p_value for r in results]), correction)
    for r, pa in zip(results, padj):
        r.p_adj = float(pa)
        r.significant = bool(pa < alpha)
        r.strength_label = strength_label(r.strength)
        r.interpretation = _interpret(r, alpha)
    return results
