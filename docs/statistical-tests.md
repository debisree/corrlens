# Statistical tests

For every pair of analysed columns, corrlens chooses **one primary test**. Its
p-value drives significance and its effect size drives the conclusion.
Secondary statistics are computed too, so you can check the choice.
The reason for each choice is in the `why_this_test` column of the findings.

## Choosing the test

### numeric ↔ numeric

All rows where both values are present are used (pairwise deletion).

| Condition | Primary test | Effect size |
|---|---|---|
| Either variable is `ordinal` | Spearman | ρ |
| Both roughly normal **and** < 1 % extreme outliers | Pearson | r |
| Otherwise | Spearman | ρ |
| n < 30 (overrides the above) | Kendall | τ |

Pearson r and Spearman ρ are always computed. Kendall τ is also computed when
n ≤ 5,000 (it is slow above that). If |r − ρ| > 0.2 a warning is added: the
relationship is probably non-linear or driven by outliers, so look at a scatter
plot.

**Normality check.** For n ≤ 300 a Shapiro–Wilk test is used (p > 0.05 counts as
normal). For larger samples formal tests reject even trivial deviations, so
corrlens checks shape instead: |skewness| < 1 and |excess kurtosis| < 3.

**Extreme outliers** are values more than 3 × IQR beyond the quartiles.

### categorical ↔ categorical (including binary)

| Condition | Primary test |
|---|---|
| 2 × 2 table with any expected count < 5 | Fisher's exact test |
| More than 20 % of cells have expected count < 5 | chi-square with a Monte Carlo p-value (2,999 resamples, fixed seed) |
| Otherwise | Pearson chi-square test of independence (no continuity correction) |

**Effect size:** bias-corrected Cramér's V (Bergsma, 2013), from 0 (independent) to
1 (one determines the other). The plain version overstates association in small
or sparse tables.

**Secondary statistics:** χ², degrees of freedom, Theil's U in both directions
(how much knowing one variable reduces uncertainty about the other; it is
asymmetric, so it shows which variable predicts which), the percentage of sparse
cells, φ for 2 × 2 tables and the odds ratio when Fisher is used.

### categorical ↔ numeric

Groups with fewer than 2 observations are dropped. "Normal" means every group
has ≥ 8 observations and passes the normality check above.

| Groups | Condition | Primary test | Effect size |
|---|---|---|---|
| 2 | normal, **or** every group ≥ 30 (and the numeric side is not ordinal) | Welch's t-test | point-biserial \|r\| (also Cohen's d) |
| 2 | otherwise | Mann-Whitney U | rank-biserial \|r\| |
| ≥ 3 | normal **and** equal variances | one-way ANOVA | η (√η²) |
| ≥ 3 | otherwise | Kruskal-Wallis H | ε (√ε²) |

Welch's t-test does not assume equal variances. Equal variances for ANOVA are
checked with Levene's test when n ≤ 5,000. For larger n, Levene flags even tiny
differences, so a ratio of largest to smallest group variance < 4 is used instead.
η² (correlation ratio) is always reported as a secondary statistic.

## One scale for strength

To compare different tests, every effect size is converted to a 0–1 **strength**
(the absolute value of r, ρ, τ, V, rank-biserial r, η or ε) and labelled:

| Strength | Label |
|---|---|
| < 0.10 | negligible |
| 0.10 – 0.29 | weak |
| 0.30 – 0.49 | moderate |
| 0.50 – 0.69 | strong |
| ≥ 0.70 | very strong |

These are conventional rules of thumb, not laws. In some fields (genetics,
cosmology) a "weak" r = 0.2 can be important. Judge by the context.

## Multiple-testing correction

Testing *k* columns means *k(k−1)/2* tests: 20 columns give 190. At α = 0.05 you
would expect about 10 "significant" results from pure noise. corrlens corrects for
this:

| `correction=` | Method | Controls | Use when |
|---|---|---|---|
| `"fdr_bh"` (default) | Benjamini–Hochberg | the false discovery rate: on average ≤ 5 % of reported findings are false | exploring; you want power |
| `"bonferroni"` | Bonferroni | the chance of *any* false positive | few tests, or a false positive is costly |
| `"none"` | no correction | nothing | you have pre-registered a single pair |

`p_value` is the raw value; `p_adj` is corrected; `significant` means `p_adj < alpha`.

## Warnings you may see

| Warning | Meaning | What to do |
|---|---|---|
| Pearson and Spearman disagree | non-linear or outlier-driven relationship | scatter-plot the pair |
| x % of cells have expected count < 5 | sparse contingency table | merge rare levels; the Monte Carlo p-value is already used |
| unequal group variances / group variances differ more than 4× | ANOVA assumption fails | already switched to Kruskal-Wallis |
| small sample (n < 30) | low power, unstable estimates | treat with caution; non-significance ≠ no effect |

The summary also points out **significant but negligible** pairs. These are
real but tiny effects that only reach significance because n is large.

## Interpretation sentences

Each pair gets a sentence in the `interpretation` column, for example:

* *age and annual_income have a very strong positive linear relationship
  (Pearson r=0.74, adjusted p=1.18e-254, n=1446): as age increases,
  annual_income tends to rise.*
* *annual_income differs across plan groups: strong effect (Welch's t-test,
  point-biserial |r|=0.58, adjusted p=3.59e-134, n=1500).*
* *No reliable association between home_zip and monthly_spend (adjusted
  p=0.127, eta (sqrt eta²)=0.08, n=1452).*

p-values below 1e-300 are shown as `<1e-300` (they underflow to zero in floating
point).

## References

* Bergsma, W. (2013). A bias-correction for Cramér's V and Tschuprow's T.
  *Journal of the Korean Statistical Society*, 42(3), 323–328.
* Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate.
  *Journal of the Royal Statistical Society B*, 57(1), 289–300.
* Cohen, J. (1988). *Statistical Power Analysis for the Behavioral Sciences* (2nd ed.).
* Tomczak, M., & Tomczak, E. (2014). The need to report effect size estimates
  revisited. *Trends in Sport Sciences*, 21(1), 19–25. (ε² for Kruskal-Wallis)
