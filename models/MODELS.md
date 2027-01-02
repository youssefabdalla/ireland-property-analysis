# Saved anomaly detection artifacts

[`models.joblib`](./models.joblib) is a joblib dictionary containing the
context baseline, preprocessing objects, and fitted anomaly detectors used for
the cleaned Ireland property dataset.

The training implementation is
[`training.py`](../src/ireland_property_analysis/anomaly/training.py). Run
`poetry run train-anomaly-models` to fit and save the artifacts from
`data/cleaned/cleaned_properties.parquet`.

Source hashes, fitted row counts, detector thresholds, the training year range,
and the feature schema version are written to `models/model_metadata.json`
whenever models are trained. This JSON file is the generated source of truth
for those changing values; this document describes the stable model
configuration.

Override the input snapshot and destination with `--file` and `--models-file`:

```bash
poetry run train-anomaly-models \
  --file data/cleaned/cleaned_properties.parquet \
  --models-file models/models.joblib
```

## Contents

| Key | Type | Purpose |
|---|---|---|
| `context_baseline` | `dict` | Ridge baseline predicting `expected_log_price_per_sq_m` from county, sale year, month, and full-market-price flag. |
| `county_residual_scale` | `dict[str, float]` | Per-county robust (MAD) residual scale with a floor and global fallback. |
| `global_residual_scale` | `float` | Global robust residual scale used as the fallback. |
| `global_log_price_scaler` | `sklearn.preprocessing.StandardScaler` | Standardizes `log(price_per_sq_m)` for the `global_log_price_z` feature. |
| `train_year_min` / `train_year_max` | `int` | Training snapshot year range used to clamp unseen/future years. |
| `county_feature_names` | `list[str]` | Ordered county dummy-column names used by the baseline. |
| `cohort_stats` | `dict` | Precomputed county-year and county-level log-price cohorts for reference context. |
| `ecod_probe` | `dict` | Sorted training columns and moments so ECOD can be probed in O(log n). |
| `feature_schema_version` | `str` | Version tag for the feature representation (`contextual-price-residual-v2`). |
| `KNN_estimator` | `pyod.models.knn.KNN` | K-nearest-neighbour anomaly detector. |
| `LOF_estimator` | `pyod.models.lof.LOF` | Local Outlier Factor anomaly detector, fitted on deduplicated rows. |
| `Isolation_Forest_estimator` | `pyod.models.iforest.IForest` | Isolation Forest anomaly detector. |
| `ECOD_estimator` | `pyod.models.ecod.ECOD` | Empirical-CDF-based anomaly detector. |

## Context baseline

The baseline is a plain ridge regression (`alpha=1.0`) fitted on every usable
training row. Its inputs are one-hot county indicators, a centred sale year,
cyclic month terms, and the full-market-price flag. It answers "what is typical
for this county and year?" and is kept separate from the anomaly detectors.

For a record whose sale year falls outside `[train_year_min, train_year_max]`,
the year is clamped to the nearest training year before the baseline is
queried. The original `date_of_sale` is preserved in all cited evidence fields,
and the result records `year_clamped` and `reference_year_used`.

## Detector feature matrix

All four detectors are fitted on the same three price-centered numeric
features:

1. `price_residual` — `log_price_per_sq_m - expected_log_price_per_sq_m`
2. `contextual_robust_z` — `price_residual / county_residual_scale`
3. `global_log_price_z` — standardized `log_price_per_sq_m`

County dummies, raw `sale_year`, and the full-market-price flag are **not**
passed to the detectors. They only enter through the baseline, so a rare county
or an unseen year cannot flag a record on its own.

## Model configuration

All four detectors use a contamination setting of `0.01`, representing the
configured top 1% of observations for anomaly scoring.

| Artifact key | Class | Configuration |
|---|---|---|
| `KNN_estimator` | `pyod.models.knn.KNN` | `n_neighbors=20`, `contamination=0.01` |
| `LOF_estimator` | `pyod.models.lof.LOF` | `n_neighbors=100` (capped for tiny snapshots), `contamination=0.01` |
| `Isolation_Forest_estimator` | `pyod.models.iforest.IForest` | `n_estimators=200`, `contamination=0.01`, `random_state=42` |
| `ECOD_estimator` | `pyod.models.ecod.ECOD` | `contamination=0.01` |

### LOF deduplication

LOF is fitted on `model_features.drop_duplicates()`. Repeated feature rows
collapse k-distances to zero and previously blew the fitted threshold up to
about `6.2e7`, which made LOF ignore extreme prices. The neighbour count is
capped at `len(unique_rows) - 1` so a tiny or fully duplicated snapshot still
fits. Training raises if the fitted LOF threshold is non-finite or above
`1e3`.

The baseline, cohort stats, KNN, Isolation Forest, and ECOD still use the full
row multiplicity.

## Fitted thresholds

Thresholds depend on the fitted data and PyOD implementation. Retraining can
change them if the cleaned snapshot or package versions change; see
`models/model_metadata.json` for the thresholds associated with the current
artifact.

## Loading the artifact

```python
from ireland_property_analysis.anomaly.features import get_features
from ireland_property_analysis.anomaly.models import load_model_artifacts
from ireland_property_analysis.anomaly.scoring import score_features

artifacts = load_model_artifacts("models/models.joblib")
features = get_features("data/cleaned/cleaned_properties.parquet", artifacts)
scored = score_features(features, artifacts)
```

`score_features` selects the three detector columns itself, so pass the full
feature frame returned by `get_features`. Records with a county outside
`county_feature_names` should be rejected or handled explicitly rather than
silently added to the model input.

`score_features` uses each detector's `decision_function` and `predict` methods.
For KNN and LOF, inference scores on the training rows can differ from the
stored fit-time `decision_scores_`; scoring uses inference methods so the CLI
output columns are consistent.

## Scoring a single record

`score_record` scores one property against the fitted detectors and returns a
`scored`, `unscorable`, or `insufficient_evidence` result instead of raising. It
accepts a `PropertyRecordInput`, a mapping, or a Series, in either cleaned or raw
PPR column naming, and checks the cleaned snapshot hash before scoring.

```python
from ireland_property_analysis.anomaly.models import load_model_artifacts
from ireland_property_analysis.anomaly.scoring import score_record

artifacts = load_model_artifacts("models/models.joblib")
result = score_record(
    {"date_of_sale": "2015-06-15", "county": "Dublin", "price_per_sq_m": 14800.0},
    artifacts=artifacts,
)
```

A scored result includes:

- `scores`, `thresholds`, `flags`, and `models_flagging` for the four detectors.
- `reference_context`: `typical_reference_price_per_sq_m`,
  `unflagged_price_range_per_sq_m`, `direction`,
  `percent_diff_from_typical`, `multiple_of_typical`, `reference_year_used`,
  `year_clamped`, `training_year_range`, and comparable PPR cohort stats.
- `review_summary`: `checks_flagged`, `checks_total`, `agreement_band`,
  `year_clamped`, `reference_year_used`, `training_year_range`,
  `not_full_market_price`, `price_derivation_caveats`, and
  `missing_property_factors`.

`typical_reference_price_per_sq_m` and `unflagged_price_range_per_sq_m` are
model reference values relative to the cleaned PPR snapshot, not a property
valuation. The unflagged range is found by a bounded 1D bisection in log-price
space holding county, clamped year, month, and full-market-price flag fixed; it
is `None` when even the baseline midpoint is flagged.

Records with a missing field, an unknown county, or a `price_per_sq_m` that is
zero, `NaN`, or infinite return `unscorable` with a `reason_code` and `reason`.

Detector flags and vote counts match batch scoring. Raw detector scores are only
approximately comparable: pyod's ECOD and LOF recompute neighbourhood statistics
over the rows passed to `decision_function`, so a single-row query can differ
slightly from the same row scored inside a full batch. A flag can therefore flip
when a score sits within that margin of the fitted threshold.
