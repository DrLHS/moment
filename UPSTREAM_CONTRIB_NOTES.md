# MOMENT upstream contributions — push instructions + issue/PR text

Three contributions staged. All work is on branch
`lhs/ci-and-sklearn-adapter` (commit `937351d`).

## How to push

```sh
cd ~/repos/moment-fork
git remote add fork https://github.com/DrLHS/moment.git     # one-time
git push -u fork lhs/ci-and-sklearn-adapter
```

(or pick any remote name you like; the upstream `origin` already points
at the canonical repo.)

After pushing, open the three artefacts in this order: **issue first,
then PR-A (CI), then PR-B (sklearn adapter)**.  Splitting the two PRs
makes them reviewable independently — the CI PR is small and uncontroversial;
the adapter PR is larger.

If you prefer one combined PR for simplicity, the current single commit
`937351d` carries both changes; just open one PR with the title and body
from "Combined PR" below.

---

## Issue: request release of v0.1.5 to PyPI

**Title**

```
Request: cut v0.1.5 release to PyPI
```

**Body**

```
Hi Auton Lab team — first, thank you for MOMENT.

I noticed `main` already has the loose dependency pins that fix the
numpy 2.x and transformers 5.x compatibility issues (PR #81), but the
last PyPI release is `0.1.4` from March 2025, which still pins
`numpy==1.25.2`, `huggingface-hub==0.24.0`, and `transformers==4.33.3`.
That makes the PyPI install incompatible with any environment that has
moved to numpy 2.x, and downstream users have to install from `main`
via `pip install git+https://github.com/moment-timeseries-foundation-model/moment.git`
to get a working momentfm.

Would you be open to cutting `v0.1.5` to PyPI based on the current
`main`?  The `pyproject.toml` already has `version = "0.1.5"`, so it
looks like a release was anticipated but not pushed.

To make a release easier to land with confidence, I've also opened
PR #<NN> which adds a GitHub Actions CI workflow that tests momentfm
against the numpy 2.x / transformers 5.x frontier on every push.
Green CI on that matrix cell is the signal that v0.1.5 is safe to ship.

Happy to help with the release mechanics if useful.  Thanks again.
```

---

## PR-A: CI workflow

**Title**

```
Add GitHub Actions CI testing numpy 1.x + 2.x and transformers 4.x + 5.x
```

**Body**

```
This PR adds a CI workflow that tests momentfm against three dependency
combinations on every push:

| Cell | python | numpy | transformers | torch |
|---|---|---|---|---|
| Lower bound | 3.10 | ==1.26.4 | ==4.54.1 | ==2.0.1 |
| Mid-range  | 3.11 | ==1.26.4 | >=4.54.1,<5.0 | >=2.0.1 |
| Frontier   | 3.12 | >=2.0 | >=5.0 | >=2.4 |

The frontier cell is the load-bearing one for any downstream user who
has already migrated to numpy 2.x.  Today, the PyPI release `v0.1.4`
strictly pins `numpy==1.25.2` and `transformers==4.33.3` and so
silently breaks in numpy-2 environments.  `main` already has the loose
pins (PR #81), but there's no automated signal that they actually
work together end-to-end.  This workflow provides that signal.

Each cell installs the matrix-pinned versions explicitly, then installs
momentfm from source, then runs the existing pytest suite (only the
sklearn-adapter unit tests are added by a companion PR; the existing
`tests/test_inference.py` is unaffected and continues to skip when
weights are not downloaded).

Green CI on the frontier cell is the prerequisite for cutting `v0.1.5`
to PyPI — see #<issue-NN>.

Files changed: `.github/workflows/ci.yml` (new, 56 lines).
```

---

## PR-B: sklearn-compatible adapter

**Title**

```
Add sklearn-compatible adapter (anomaly, forecasting, embedding)
```

**Body**

```
This PR adds `momentfm.sklearn_adapter`, three sklearn estimator-API
adapters that let MOMENT drop into `sklearn.pipeline.Pipeline`,
`ColumnTransformer`, `GridSearchCV`, and any other tooling that follows
the sklearn contract.

## Adapters

- `MOMENTAnomalyDetector(TransformerMixin)`
  Reconstruction-MSE per-sample anomaly score.  `transform(X)` returns
  shape `(n_samples,)`; `score_samples(X)` returns the negated score
  in the sklearn outlier-detector convention (higher = more normal).

- `MOMENTForecaster(RegressorMixin)`
  `predict(X)` returns the forecast horizon as a flat 2D array of
  shape `(n_samples, n_channels * forecast_horizon)` so it slots into
  sklearn pipelines without a custom reshape step.  Construct with
  `MOMENTForecaster(forecast_horizon=H)`.

- `MOMENTEmbedder(TransformerMixin)`
  `transform(X)` returns the encoder embedding as a 2D feature matrix
  `(n_samples, embedding_dim)` so downstream sklearn estimators
  (LogisticRegression, KMeans, t-SNE) can consume them directly.

## Input shape

All three adapters accept either 2D `(n_samples, n_channels *
context_length)` input (sklearn pipeline convention) or 3D
`(n_samples, n_channels, context_length)` (MOMENT native).  Shape
coercion is centralised in a `_to_3d` helper with explicit error
messages.

## `fit` contract

`fit` is zero-shot by default — it loads the pretrained weights and
sets the model to `eval()`.  This matches MOMENT's intended
zero-shot-foundation-model usage.  Calling `predict` or `transform`
before `fit` is equivalent to calling `fit` first.

## Tests

`tests/test_sklearn_adapter.py` adds 18 tests:

- 6 shape-coercion tests (2D passthrough, 2D → 3D, multichannel,
  rejection of 4D, rejection of wrong 2D width, rejection of wrong
  3D shape)
- 6 sklearn API conformance tests (`get_params` and `set_params`
  parametrised across all three adapters)
- 1 `MOMENTForecaster` validation test (must set
  `forecast_horizon` before `fit`)
- 5 integration tests covering the real forward pass for each adapter
  plus a sklearn-Pipeline integration test.  Marked `skip` by default
  so CI doesn't need network access; flip the `skipif` to `False` to
  enable when weights are cached locally.

13 unit tests pass on the current branch; 5 integration tests
correctly skip.

## README

A new `## 🧩 scikit-learn Integration` section just before the
tutorials section shows the three usage idioms.

## What this enables

- Drop-in MOMENT for anyone with an existing sklearn-pipeline-based
  feature engineering or model stack
- Reproducible grid search over MOMENT model sizes via standard
  sklearn `GridSearchCV`
- Mixed pipelines that pre-process tabular features upstream and feed
  MOMENT downstream
- A natural integration target for tabular ML practitioners who don't
  want to write a custom PyTorch loop

## Files changed

- `momentfm/sklearn_adapter.py`  (new, ~250 lines)
- `tests/test_sklearn_adapter.py` (new, 18 tests)
- `README.md` (one new section, 35 lines)
```

---

## Combined PR (alternative — if you don't want to split)

**Title**

```
Add CI workflow and sklearn-compatible adapter
```

**Body** — see the commit message for `937351d` (a clean condensed
version of both PRs above; copy-paste either as-is or trim to taste).

---

## Push checklist

- [ ] `gh auth status` — confirm you're logged in as DrLHS
- [ ] Create your fork on github.com (if you haven't already)
- [ ] `git remote add fork https://github.com/DrLHS/moment.git`
- [ ] `git push -u fork lhs/ci-and-sklearn-adapter`
- [ ] Open the issue first (URL in clipboard after `gh issue create`)
- [ ] Open PR-A pointing at upstream `main`
- [ ] Open PR-B pointing at upstream `main`
- [ ] Cross-reference the issue in both PR bodies (`see #<NN>`)
- [ ] Add a comment on the issue once PR-A merges nominating it as the
      basis for v0.1.5

That's about 20-30 minutes of actual github-UI work; the code is in
place.
