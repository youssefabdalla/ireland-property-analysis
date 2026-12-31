# Saved anomaly detection artifacts

[`models.joblib`](./models.joblib) is a joblib dictionary containing the
preprocessing objects and fitted anomaly detectors used for the cleaned
Ireland property dataset.

The training implementation is
[`training.py`](../src/ireland_property_analysis/anomaly/training.py). Run
`poetry run train-anomaly-models` to fit and save the artifacts from
`data/cleaned/cleaned_properties.parquet`.

Source hashes, fitted row counts, and detector thresholds are written to
`models/model_metadata.json` whenever models are trained. This JSON file is
the generated source of truth for those changing values; this document
describes the stable model configuration.

Override the input snapshot and destination with `--file` and `--models-file`:

```bash
poetry run train-anomaly-models \
  --file data/cleaned/cleaned_properties.parquet \
  --models-file models/models.joblib
```

## Contents

| Key | Type | Purpose |
|---|---|---|
| `sale_year_scaler` | `sklearn.preprocessing.StandardScaler` | Standardizes the `sale_year` feature. |
| `log_price_per_sq_m_scaler` | `sklearn.preprocessing.StandardScaler` | Standardizes `log(price_per_sq_m)`. |
| `KNN_estimator` | `pyod.models.knn.KNN` | K-nearest-neighbour anomaly detector. |
| `LOF_estimator` | `pyod.models.lof.LOF` | Local Outlier Factor anomaly detector. |
| `Isolation_Forest_estimator` | `pyod.models.iforest.IForest` | Isolation Forest anomaly detector. |
| `ECOD_estimator` | `pyod.models.ecod.ECOD` | Empirical-CDF-based anomaly detector. |
| `county_feature_names` | `list[str]` | Ordered county dummy-column names used in the model input. |

## Model configuration

All four detectors use a contamination setting of `0.01`, representing the
configured top 1% of observations for anomaly scoring.

| Artifact key | Class | Configuration |
|---|---|---|
| `KNN_estimator` | `pyod.models.knn.KNN` | `n_neighbors=20`, `contamination=0.01` |
| `LOF_estimator` | `pyod.models.lof.LOF` | `n_neighbors=20`, `contamination=0.01` |
| `Isolation_Forest_estimator` | `pyod.models.iforest.IForest` | `n_estimators=200`, `contamination=0.01`, `random_state=42` |
| `ECOD_estimator` | `pyod.models.ecod.ECOD` | `contamination=0.01` |

The detectors were fitted on 31 model features:

1. `sale_year`
2. `is_full_market_price`
3. `month_sin`
4. `month_cos`
5. `log_price_per_sq_m`
6. 26 county dummy variables

The county columns are listed in `county_feature_names`. They cover the
following counties:

Carlow, Cavan, Clare, Cork, Donegal, Dublin, Galway, Kerry, Kildare,
Kilkenny, Laois, Leitrim, Limerick, Longford, Louth, Mayo, Meath, Monaghan,
Offaly, Roscommon, Sligo, Tipperary, Waterford, Westmeath, Wexford, and
Wicklow.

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

Use `sale_year_scaler` and `log_price_per_sq_m_scaler` before calling a
detector to construct the same feature schema used during fitting. Records
with a county outside `county_feature_names` should be rejected or handled
explicitly rather than silently added to the model input.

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

Records with a missing field, an unknown county, or a `price_per_sq_m` that is
zero, `NaN`, or infinite return `unscorable` with a `reason_code` and `reason`.

Detector flags and vote counts match batch scoring. Raw detector scores are only
approximately comparable: pyod's ECOD and LOF recompute neighbourhood statistics
over the rows passed to `decision_function`, so a single-row query can differ
slightly from the same row scored inside a full batch. A flag can therefore flip
when a score sits within that margin of the fitted threshold.
