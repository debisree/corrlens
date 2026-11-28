# Contributing to corrlens

Thanks for helping! Bug reports, misdetected columns, new tests and docs fixes
are all welcome.

## Reporting a misdetected column

Type detection improves through real examples. Please open an issue with:

* the column name and pandas dtype;
* about 20 example values (anonymised is fine);
* what corrlens inferred (`schema.review()` row) and what it should be.

## Development setup

```bash
git clone https://github.com/debisree/corrlens
cd corrlens
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

## Making a change

1. Create a branch: `git checkout -b fix-zipcode-detection`.
2. Add or update a test in `tests/` that fails without your change.
3. Make the change; keep functions small and add docstrings.
4. Run `pytest`. All tests must pass.
5. Update the docs (`docs/`) and `CHANGELOG.md` if behaviour changes.
6. Open a pull request describing *what* and *why*.

## Statistical changes

Changes to test selection or effect sizes need a reference (paper or textbook)
in the pull request, and a test that checks the result against a known value
(for example, from R or a published example).

## Building the docs locally

```bash
pip install -r docs/requirements.txt
mkdocs serve        # http://127.0.0.1:8000
```

## Releasing (maintainers)

1. Bump `version` in `pyproject.toml`, `src/corrlens/__init__.py` and `CITATION.cff`.
2. Update `CHANGELOG.md`.
3. Tag and create a GitHub Release. The `publish.yml` workflow uploads to PyPI.

## Code of conduct

Be kind and constructive. Harassment of any kind is not tolerated.
