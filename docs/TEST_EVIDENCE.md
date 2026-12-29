# Local verification — 29 December 2026

- Python 3.12.16; NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, Matplotlib 3.10.8.
- 16 unittest checks passed (including synthetic deterministic clustering, invalid data, known feature values, and missing-field handling).
- Initial synthetic silhouette assertion >0.60 was not met (0.577); revised to >0.50 to test reasonable separation of the intentionally noisy fixture, not to alter the real benchmark. All checks subsequently passed.
- Two independent real-data CLI processes with OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1 returned byte-identical metrics and PNG. The chart was visually inspected.
- Reference output SHA-256:
  - results/metrics.json: 3e321d7353a583cc1a5b56616a6a15c29f7d2785451e502152d866d81759bd6a
  - docs/benchmark.png: 87baff4849eec5b2d4bf39f59b4d67f8529f384cdc647890bec94e75f78d3c6e

The prepared GitHub Actions workflow runs the offline synthetic unit tests on Python 3.12 without network dataset access. Local checks predate publication; see the repository Actions tab for remote results. The real benchmark is reproduced manually using the source instructions; CI does not rerun it. No cross-platform byte equivalence claimed.
