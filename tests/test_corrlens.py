import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import corrlens
from corrlens.detect import detect_column, clean_numeric_text
from corrlens.stats import adjust_pvalues, cramers_v_corrected

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from make_messy_data import make  # noqa: E402


@pytest.fixture(scope="module")
def df():
    return make(n=800, seed=1)


# -- detection ---------------------------------------------------------------
@pytest.mark.parametrize("col,expected", [
    ("customer_id", "identifier"), ("age", "numeric"), ("annual_income", "numeric"),
    ("discount_rate", "numeric"), ("satisfaction", "ordinal"), ("region", "categorical"),
    ("plan", "binary"), ("churned", "binary"), ("home_zip", "categorical"),
    ("store_zip", "categorical"), ("signup_date", "datetime"), ("notes", "text"),
    ("country", "constant"), ("height_cm", "numeric"),
])
def test_detect_demo_columns(df, col, expected):
    assert corrlens.detect(df)[col].semantic == expected


def test_flags_reinterpretations(df):
    flagged = corrlens.detect(df).flagged
    for col in ["customer_id", "annual_income", "satisfaction", "home_zip", "store_zip"]:
        assert col in flagged


def test_clean_numeric_text():
    s = pd.Series(["$1,200", "12%", "(45)", " 3.5 ", None])
    out = clean_numeric_text(s)
    assert out.tolist()[:4] == [1200.0, 12.0, -45.0, 3.5] and np.isnan(out.iloc[4])


def test_dense_ids_vs_spread_quantities():
    rng = np.random.default_rng(0)
    ids = pd.Series(rng.permutation(np.arange(5000, 6000)))
    money = pd.Series(rng.integers(20_000, 200_000, 1000))
    assert detect_column(ids, "x").semantic == "identifier"
    assert detect_column(money, "x").semantic == "numeric"


def test_empty_and_float_codes():
    assert detect_column(pd.Series([np.nan] * 5), "e").semantic == "empty"
    assert detect_column(pd.Series([0.0, 1.0, 1.0, 0.0]), "b").semantic == "binary"


def test_schema_edit_and_roundtrip(df, tmp_path):
    s = corrlens.detect(df)
    s.set("satisfaction", "categorical").drop("height_in").confirm()
    assert s.flagged == []
    p = tmp_path / "schema.json"
    s.to_json(str(p))
    s2 = corrlens.Schema.from_json(str(p))
    assert s2["satisfaction"].semantic == "categorical"
    assert s2["height_in"].semantic == "identifier"
    with pytest.raises(ValueError):
        s.set("age", "nonsense")


def test_interactive_review(df):
    s = corrlens.detect(df)
    answers = iter(["", "drop"] + [""] * 20)
    s.interactive_review(input_fn=lambda _: next(answers), print_fn=lambda *_: None)
    assert s.flagged == []


# -- statistics --------------------------------------------------------------
def test_bh_matches_reference():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    # reference values computed by hand: sorted 0.005,.01,.03,.04 -> .02,.02,.04,.04
    np.testing.assert_allclose(adjust_pvalues(p), [0.02, 0.04, 0.04, 0.02])
    np.testing.assert_allclose(adjust_pvalues(p, "bonferroni"), [0.04, 0.16, 0.12, 0.02])


def test_cramers_v_perfect_and_null():
    perfect = np.array([[50, 0], [0, 50]])
    from scipy.stats import chi2_contingency
    assert cramers_v_corrected(perfect, chi2_contingency(perfect, correction=False)[0]) > 0.95
    null = np.array([[25, 25], [25, 25]])
    assert cramers_v_corrected(null, 0.0) == 0.0


def test_recovers_planted_relationships(df):
    rep = corrlens.analyze(df, corrlens.detect(df).confirm())
    f = rep.findings.set_index(["var1", "var2"])
    sig = {frozenset(k) for k, row in f.iterrows() if row.significant}
    for pair in [("age", "annual_income"), ("annual_income", "monthly_spend"),
                 ("monthly_spend", "satisfaction"), ("churned", "satisfaction"),
                 ("plan", "annual_income"), ("region", "annual_income")]:
        assert frozenset(pair) in sig, pair
    # unrelated pairs may occasionally pass FDR by chance, but never with a real effect size
    meaningful = {frozenset(k) for k, row in f.iterrows() if row.significant and row.strength != "negligible"}
    for pair in [("home_zip", "monthly_spend"), ("discount_rate", "age"), ("height_cm", "annual_income")]:
        assert frozenset(pair) not in meaningful, pair


def test_false_positive_rate_on_noise():
    rng = np.random.default_rng(7)
    noise = pd.DataFrame(rng.normal(size=(500, 15)), columns=[f"x{i}" for i in range(15)])
    noise["c"] = rng.choice(list("abc"), 500)
    rep = corrlens.analyze(noise)
    assert rep.findings["significant"].sum() <= 1     # 120 pairs, FDR-controlled


def test_test_selection():
    rng = np.random.default_rng(3)
    n = 400
    x = rng.normal(size=n)
    d = pd.DataFrame({"x": x, "y": x + rng.normal(size=n), "skew": np.exp(2 * x),
                      "g2": rng.choice(["a", "b"], n), "g4": rng.choice(list("abcd"), n)})
    f = corrlens.analyze(d).findings.set_index(["var1", "var2"])
    assert f.loc[("x", "y"), "test"] == "Pearson correlation"
    assert f.loc[("x", "skew"), "test"] == "Spearman correlation"
    assert f.loc[("g2", "x"), "test"] in ("Welch's t-test", "Mann-Whitney U")
    assert f.loc[("g4", "x"), "test"] in ("One-way ANOVA", "Kruskal-Wallis H")
    assert f.loc[("g2", "g4"), "test"].startswith("Chi-square")


def test_sparse_2x2_uses_fisher():
    d = pd.DataFrame({"a": ["x"] * 18 + ["y"] * 4, "b": ["p"] * 16 + ["q"] * 2 + ["p"] + ["q"] * 3})
    f = corrlens.analyze(d, min_level_count=1).findings
    assert f.loc[0, "test"] == "Fisher's exact test"


# -- outputs -----------------------------------------------------------------
def test_outputs(df, tmp_path):
    rep = corrlens.analyze(df, corrlens.detect(df).confirm())
    assert set(rep.plot()) == {"numeric", "categorical", "mixed"}
    pm = rep.pvalue_matrix()
    assert (pm.values[np.isfinite(pm.values)] <= 1).all()
    html = rep.to_html(str(tmp_path / "r.html"))
    assert "Findings" in html and "data:image/png;base64" in html
    rep.to_csv(str(tmp_path / "f.csv"))
    assert "KEY FINDINGS" in rep.summary()


def test_to_html_returns_path_and_opens_browser(df, tmp_path, monkeypatch):
    import webbrowser
    opened = []
    monkeypatch.setattr(webbrowser, "open_new_tab", lambda url: opened.append(url))
    rep = corrlens.analyze(df, corrlens.detect(df).confirm())
    out = rep.to_html(tmp_path / "r.html")              # not a notebook: no browser
    assert isinstance(out, str) and out.path.exists() and opened == []
    assert "<html" not in repr(out) and "r.html" in repr(out)   # short display, no raw markup
    rep.to_html(tmp_path / "r2.html", open_browser=True)
    assert opened == [(tmp_path / "r2.html").resolve().as_uri()]
    with pytest.raises(ValueError):
        rep.to_html(open_browser=True)


def test_sampling_note():
    rng = np.random.default_rng(0)
    d = pd.DataFrame(rng.normal(size=(5000, 3)), columns=list("abc"))
    rep = corrlens.analyze(d, max_rows=1000)
    assert rep.n_rows_used == 1000 and "sampled" in rep.summary()


def test_accepts_to_pandas_objects(df):
    class Fake:
        def to_pandas(self):
            return df[["age", "monthly_spend"]]
    assert len(corrlens.analyze(Fake()).findings) == 1


def test_cli(tmp_path, df):
    from corrlens.cli import main
    p = tmp_path / "d.csv"
    df.to_csv(p, index=False)
    main([str(p), "--out", str(tmp_path / "r.html"), "--csv", str(tmp_path / "f.csv")])
    assert (tmp_path / "r.html").exists() and (tmp_path / "f.csv").exists()


def test_bitmask_flags_and_small_counts():
    rng = np.random.default_rng(0)
    flags = pd.Series(rng.choice([0, 1, 2, 4, 8, 16], 1000))
    counts = pd.Series(rng.choice([0, 1, 2], 1000))
    assert detect_column(flags, "qf").semantic == "categorical"
    assert detect_column(counts, "n_children").semantic != "categorical"


# -- convert -----------------------------------------------------------------
def test_convert_dtypes(df):
    s = corrlens.detect(df).confirm()
    clean, rep = corrlens.convert(df, s, report=True)
    assert clean["annual_income"].dtype == "float64"
    assert clean["discount_rate"].dtype == "float64"
    assert clean["satisfaction"].cat.ordered
    assert clean["churned"].dtype == "boolean"
    assert clean["plan"].dtype == "category"
    assert clean["store_zip"].dtype == "category"
    assert "02134" in clean["home_zip"].cat.categories           # leading zero kept
    assert pd.api.types.is_datetime64_any_dtype(clean["signup_date"])
    assert clean["customer_id"].dtype == "string"
    assert rep["values_made_missing"].sum() == 0
    assert df["annual_income"].dtype != "float64"                 # original untouched
    assert clean["age"].isna().sum() == df["age"].isna().sum()    # no imputation


def test_convert_respects_overrides_and_drop(df):
    s = corrlens.detect(df).set("satisfaction", "numeric").confirm()
    clean = corrlens.convert(df, s, drop_excluded=True)
    assert clean["satisfaction"].dtype == "float64"
    assert "notes" not in clean and "customer_id" not in clean


def test_convert_ordinal_levels_and_bad_values():
    d = pd.DataFrame({"size": ["S", "M", "L", "M", "XL"] * 5,
                      "price": ["$1", "$2", "oops", "$4", "$5"] * 5})
    s = corrlens.detect(d).set("size", "ordinal", levels=["S", "M", "L", "XL"]).set("price", "numeric")
    s["price"].parse = "numeric_text"
    with pytest.warns(UserWarning):
        clean, rep = corrlens.convert(d, s, report=True)
    assert clean["size"].cat.categories.tolist() == ["S", "M", "L", "XL"]
    assert rep.set_index("column").loc["price", "values_made_missing"] == 5


def test_report_clean_df(df):
    rep = corrlens.analyze(df, corrlens.detect(df).confirm())
    assert rep.clean_df["annual_income"].dtype == "float64" and len(rep.clean_df) == len(df)


# -- missing values ----------------------------------------------------------
def test_missing_modes(df):
    s = corrlens.detect(df).confirm()
    pw = corrlens.analyze(df, s).findings.set_index(["var1", "var2"])
    lw = corrlens.analyze(df, s, missing="listwise")
    im = corrlens.analyze(df, s, missing="impute")
    assert lw.missing == "listwise" and im.missing == "impute"
    ns = set(lw.findings["n"])
    assert len(ns) == 1                                    # same rows for every test
    assert set(im.findings["n"]) == {len(df)}              # nothing dropped
    assert pw["n"].nunique() > 1                           # pairwise uses per-pair rows
    assert "IMPUTED" in im.summary()


def test_listwise_falls_back_instead_of_imputing(df):
    d = df.copy()
    d["sparse"] = np.where(np.arange(len(d)) < 10, np.arange(len(d)) * 0.5, np.nan)
    rep = corrlens.analyze(d, missing="listwise")
    assert rep.missing == "pairwise" and rep.missing_requested == "listwise"
    assert any("fell back" in n for n in rep.notes)


def test_bad_missing_mode(df):
    with pytest.raises(ValueError):
        corrlens.analyze(df, missing="zero")


def test_cli_clean_out(tmp_path, df):
    from corrlens.cli import main
    p = tmp_path / "d.csv"
    df.to_csv(p, index=False)
    main([str(p), "--out", str(tmp_path / "r.html"), "--missing", "listwise",
          "--clean-out", str(tmp_path / "clean.csv")])
    back = pd.read_csv(tmp_path / "clean.csv")
    assert back["annual_income"].dtype == "float64"
