# SegmentIQ

Author: Karthikeyan

Customer **segmentation** + **probabilistic customer lifetime value**. RFM features →
KMeans/GMM clustering (model-selected) and interpretable RFM tiers, plus a **BG/NBD +
Gamma-Gamma** CLV model with the likelihoods **implemented from scratch** (no black-box
library) and validated on a holdout period. Ships a FastAPI service and a Next.js App
Router dashboard. Runs fully offline on synthetic transactions — no network, no API keys.

## Why this exists

The CLV layer is the differentiator. Instead of calling a fitter, SegmentIQ implements:

- **BG/NBD** purchase-frequency likelihood (Fader, Hardie & Lee 2005) in log-space with a
  stable log-sum-exp, fit by MLE with random restarts; conditional expected transactions
  `E[Y(t) | x, t_x, T]` via the Gaussian hypergeometric `₂F₁`.
- **Gamma-Gamma** monetary-value model (Fader & Hardie 2013) with the per-customer log
  density derived from first principles, plus the Bayesian shrinkage estimate of average
  transaction value.
- **Discounted CLV** over a configurable horizon: monthly expected transactions × expected
  average profit, discounted at a rate derived from the annual discount rate.

Every piece is unit-tested by **parameter recovery** (simulate from known parameters → fit
→ recover) and a **predicted-vs-actual holdout** calibration check.

## Quick start

```bash
make install-dev          # numpy/pandas/scipy/sklearn/pydantic (+ fastapi for the API)
make test                 # 14 tests: closed-form, parameter recovery, holdout calibration
make run                  # transactions -> RFM -> clusters -> CLV -> SQLite
make serve                # FastAPI on http://127.0.0.1:8000  (/segments, /scatter, /customer)
make dashboard            # Next.js dev server on http://127.0.0.1:3000
```

With no `csv_path` in `config.yaml`, a 2000-customer transaction log is generated from a
known BG/NBD + Gamma-Gamma world, so the model has real structure to recover.

## Results (synthetic, seed 42)

Pipeline output (2000 customers, 365 days, 75/25 calibration/holdout split):

| segment | name               | customers | recency (d) | repeat purch. | monetary | median CLV |
|---------|--------------------|-----------|-------------|---------------|----------|------------|
| 1       | High-Value Active  | 256       | 18          | 9             | $381     | $124.6     |
| 0       | Lapsed / Low-Value | 1744      | 256         | 2             | $82      | $6.6       |

**CLV holdout calibration** (91-day holdout): predicted total repeat purchases **1112** vs
actual **1094**, per-customer correlation **0.81**, MAE **0.48**. KMeans selected **k=2** by
silhouette; 2D projection falls back to PCA when UMAP is not installed.

> Reproducible under the fixed seed. `cluster.method: gmm` selects k by BIC instead.

## Architecture

```
src/segmentiq/
├── config.py            # pydantic AppConfig + YAML loader
├── data/                # synthetic transaction generator + CSV ingest
├── rfm.py               # BTYD calibration summary + classic RFM quintile tiers + scaling
├── clv/
│   ├── bgnbd.py         # BG/NBD likelihood, MLE, E[X(t)], E[Y(t)|·]  (from scratch)
│   ├── gamma_gamma.py   # Gamma-Gamma likelihood, MLE, conditional avg profit (from scratch)
│   ├── simulate.py      # generative simulators (synthetic data + recovery tests)
│   └── fit.py           # combine into discounted CLV over a horizon
├── segment/             # KMeans (silhouette) / GMM (BIC) selection + auto-named profiles
├── projection.py        # UMAP (guarded) -> PCA fallback
├── persona.py           # optional Ollama persona text (off by default; no Anthropic API)
├── pipeline.py          # orchestrator: RFM -> CLV -> cluster -> project -> profile -> store
├── store.py             # SQLite (runs, segments, customers)
├── api/main.py          # FastAPI service
└── cli.py               # run | serve | show
dashboard/               # Next.js App Router: segment cards, projection scatter, lookup
```

## Tests (the correctness gate)

`make test` runs 14 tests:

- **`test_bgnbd`** — log-likelihood matches the direct (non-logspace) Beta-function formula;
  `E[X(t)]` is monotone; **parameter recovery** reproduces the observed mean purchase count
  within 10%.
- **`test_gamma_gamma`** — shrinkage behaves correctly (low-frequency → population mean,
  high-frequency → own mean); population-mean formula `pγ/(q-1)`; **parameter recovery** of
  the population mean within 10%.
- **`test_clv_holdout`** — fit on a calibration window, predict the holdout window from one
  shared event trajectory; aggregate error < 25%, per-customer correlation > 0.3.
- **`test_cluster`** — silhouette (KMeans) and BIC (GMM) recover the true k on well-separated
  blobs.
- **`test_rfm`** — RFM/BTYD summary math on a hand-built transaction log.

## Optional dependencies & fallbacks

| dependency    | used for                    | if missing                          |
|---------------|-----------------------------|-------------------------------------|
| `umap-learn`  | 2D projection for the scatter | falls back to PCA automatically     |
| `fastapi`/`uvicorn` | `serve` command         | only needed for the web API         |
| `requests` + Ollama | persona text per segment | template-based blurb (default off)  |

UMAP/numba can be heavy on Apple Silicon — PCA fallback keeps the pipeline working
everywhere. The optional persona layer uses a **local Ollama** server only; no Anthropic API.

## Configuration

`config.yaml` (pydantic-validated) controls `data` (synthetic size or CSV columns/path,
calibration split), `rfm` (scaling), `cluster` (kmeans|gmm, k range), `clv` (horizon,
discount rate, penalizer), `projection` (umap|pca), and `persona` (off by default).

## License

MIT
