# Validation

This directory contains optional reference-based validation scripts for Canapes.jl.
They are **not part of the test suite** — they compare Canapes against the R
`rsparse` package and the Python `implicit`/scikit-learn/scipy implementations to
answer "is my implementation numerically equivalent to a known-good reference?".

By default, R fixtures are stored in `/tmp/canapes_fixtures`
(override with `CANAPES_R_FIXTURE_DIR`); Python fixtures in
`/tmp/canapes_fixtures/python` (override with `CANAPES_PY_FIXTURE_DIR`).

## Quick Start

Run everything (generate fixtures + compare against both references):

```bash
julia --project=. validation/run.jl --all
```

Run only one reference:

```bash
julia --project=. validation/run.jl --r
julia --project=. validation/run.jl --python
```

Generate fixtures only:

```bash
julia --project=. validation/run.jl --prepare
```

`--prepare` implies both fixture sets unless `--r` / `--python` is given.
The runner exits with a non-zero status if any requested step fails or cannot
run (missing `uvr`/`Rscript`, `python3`, or Python `implicit`), and prints a summary
table of every step.

## Structure

- **`run.jl`** — single entrypoint: prepares fixtures and runs each comparison
  in its own subprocess (exit codes propagate; one failure does not stop the rest)
- **`validate_r.jl`** — compares against R `rsparse`
- **`validate_py.jl`** — compares against Python `implicit` / sklearn / scipy
- **`common.jl`** — shared helpers (fixture readers, correlation, top-k overlap,
  metric parity) and centralized thresholds
- **`fixtures_r.R`** — R fixture generator
- **`fixtures_py.py`** — Python fixture generator

## What Is Compared

### R (rsparse)

| Model | Check | Criterion |
|---|---|---|
| WeightedMF (Cholesky) | converged loss, warm-start loss | ≤ 1.05× R |
| WeightedMF (CG) | converged loss | ≤ 1.05× R |
| FTRL | weight + prediction correlation | ≥ 0.9995 |
| FactorizationMachine (XOR) | solution agreement across 5 seeds | ≥ 4/5 agree |
| FactorizationMachine (sparse high-dim) | independent dense-reference forward pass + held-out recovery of a known rank-2 latent interaction + prediction agreement with R (rsparse FactorizationMachine init is nondeterministic, so gate with margin) | rel. err < 1e-3, cor ≥ 0.95, cor(jl,R) ≥ 0.95 |
| GlobalVectors | final cost (same ½·Σ f·diff² convention as rsparse) | ≤ R × 1.15 |
| SoftImpute / SoftSVD | singular values, Frobenius norm, reconstruction correlation | relative thresholds |
| Ranking metrics | AP@k / NDCG@k | exact (atol 1e-6) |

### Python (implicit / sklearn / scipy)

| Model | Check | Criterion (default) |
|---|---|---|
| WeightedMF-Cholesky vs ALS | score correlation + top-k overlap | ≥ 0.45 / 0.20 |
| PairwiseRanking | score correlation + top-k overlap + NDCG/Recall@10 parity | ≥ 0.20 / 0.10, Δ ≤ 0.05 / 0.07 |
| CachedALS | same as PairwiseRanking | ≥ 0.35 / 0.15, Δ ≤ 0.06 / 0.06 |
| ElementwiseALS | surrogate parity (ALS with α=10 — no native EALS in implicit; independent paper reference is enforced in test_elementwiseals.jl) | ≥ 0.15 / 0.10, Δ ≤ 0.06 / 0.06 |
| LogisticMF | correlation + overlap (meaningful bounds, was -1.0/0.08); NDCG/Recall parity diagnostic by design | ≥ 0.40 / 0.40 |
| ShallowAutoencoder | relative Frobenius error of the closed-form B matrix | ≤ 1e-6 (exact) |
| SparseLinearModel | weight-matrix correlation + metric parity (needs sklearn) | ≥ 0.6, Δ ≤ 0.08 |
| SoftImpute | reconstruction correlation + singular-value error (diagnostic by default) | ≥ 0.75, ≤ 0.40 |
| PureSVD | singular values + reconstruction vs scipy `svds` | rel. err < 0.05, cor ≥ 0.99 |
| ItemKNN | W / score correlation + top-k overlap (fixture uses optional `normalize=true`; default is `false`) | ≥ 0.95 / 0.95 / 0.70 |
| SparseLinearADMM | W Frobenius error + W/score correlation + overlap | < 0.05, ≥ 0.99 / 0.99 / 0.85 |

All thresholds can be overridden via `CANAPES_PY_*` environment variables
(see `validate_py.jl` for the full list). Diagnostic-only comparisons are
enforced by setting `CANAPES_PY_LMF_STRICT=1` or `CANAPES_PY_SOFT_STRICT=1`.

### Explicit rating prediction (scikit-surprise)

`validation/validate_surprise.jl` + `validation/surprise_ref.py` compare the
explicit models against `scikit-surprise` on a deterministic integer-rating
fixture: `SlopeOne` exact, `BaselineOnly` and `PearsonKNN` (overlap-centered
Pearson + per-item top-k neighborhood, strict parity: cor ≥ 0.995 and
ΔRMSE ≤ 0.02), and `BiasedMF` vs `SVD` as a diagnostic (ALS vs SGD).

## Requirements

- R with the `rsparse` package for `--r` (so `Rscript` is on `PATH`); if
  [uvr](https://github.com/astral-sh/uvr) is installed the runner prefers
  `uvr run validation/fixtures_r.R` from a local uvr environment, otherwise it
  falls back to `Rscript`. Fixture generation takes 2–5 minutes.
- Python 3 with `numpy`, `scipy`, and `implicit` for `--python` (e.g. via
  `uv run` or the repo's `.venv`); `scikit-learn` for the SparseLinearModel and ItemKNN fixtures only.

## Behavior on Missing Pieces

- **Missing core fixtures** (e.g. never prepared): the comparison scripts fail
  loudly with a non-zero exit code — a validation run never silently passes
  with zero assertions.
- **Optional fixtures** (FactorizationMachine, FTRL, GlobalVectors, SparseLinearModel, metrics, SoftImpute, PureSVD,
  ItemKNN, SparseLinearADMM — generated only when the underlying R/Python model is
  available): skipped with an explicit `@info` message.
- **Missing tooling** (`uvr`/`Rscript`, `python3`, `implicit`): the runner marks the
  affected step as skipped/failed and exits non-zero.

## Notes

- Fixtures are **NOT** stored in git — generate locally when validating
- Each comparison runs in its own Julia subprocess, so a failure in R validation
  does not prevent Python validation from running
- `validation/` is not wired into CI; run it before releases and after any
  change to an algorithm's math or training loop
