# PyOD anomaly and review policy

## Status and scope

This document describes the anomaly policy and supported model pipeline for
cleaned Irish property-sale records. It is a human-review aid, not a finding
about the seller, buyer, sale, or property value.

A detector flag means only:

> This record is unusual relative to the cleaned PPR reference dataset and
> feature setup used by the fitted detectors.

It does **not** mean fraud, an incorrect sale, a bad valuation, or a validated
risk. It is also not a probability. The four votes describe overlap in the
detectors' flags for this model configuration; they do not establish
accuracy or risk.

## Use case and reference snapshot

The anomaly pipeline identifies cleaned properties with unusual
`price_per_sq_m` values for human review. It also includes sale timing,
county, and full-market-price status in the model inputs.

The repository's cleaned PPR snapshot is documented in
[`docs/ai/sources.md`](sources.md):

- Cleaned path: `data/cleaned/cleaned_properties.parquet`
- Current cleaned SHA-256: recorded in `models/model_metadata.json`.
- Raw PPR CSV path after extraction: `data/raw/raw_property_data.csv`
- Current raw SHA-256: recorded in `models/model_metadata.json`.
- Data cleaning implementation inspected: package `0.1.0`, Git commit
  `4031ac8aa38d7984d42d6226f4f3f1a3e1e29a10`
- Model training: [`training.py`](../../src/ireland_property_analysis/anomaly/training.py)
- Cleaned row count and trained snapshot hash: recorded in
  `models/model_metadata.json`.

The training module fits all four detectors on the same usable rows. There is
no train/test split.

## Implemented feature and preprocessing specification

The core source fields are:

- `date_of_sale`
- `county`
- `price_per_sq_m`
- `is_full_market_price`

For a record to enter the model matrix, the shared feature-preparation code
first removes rows with a missing value in any of those four fields.

It then derives and combines the following features:

| Feature | Transformation |
|---|---|
| Sale year | `date_of_sale` converted to datetime, extracting year, then `sklearn.preprocessing.StandardScaler` fitted on that year column |
| Sale month | Cyclic sine/cosine encoding: `sin(2*pi*month/12)` and `cos(2*pi*month/12)` |
| Price per square metre | Numeric conversion, natural log, then `StandardScaler` fitted on the log column |
| County | One-hot/dummy encoding of `county`, prefixed with `county`, represented as integers |
| Full market price | Converted with `astype(int)` |

The training matrix contains the listed features and county dummy columns.
The exact county columns from training are saved in the model artifact and
reused during inference.

The shared feature-preparation code also drops rows with missing `sale_year`,
`month_sin`, `month_cos`, or `log_price_per_sq_m`. It preserves source row
indices so scores remain aligned with the cleaned records.

## Library and model versions

Verified dependency versions in [`pyproject.toml`](../../pyproject.toml) and
[`poetry.lock`](../../poetry.lock):

- PyOD: `3.6.10`
- scikit-learn: `1.10.0`
- pandas: `2.3.3`
- NumPy: `2.5.3`
- PyArrow: `26.0.1`
- Project/package: `0.1.0`
- Project-supported Python range: `>=3.12,<3.14`

Exact versions of the execution environment and a run-level package
environment snapshot are **to be confirmed** before reproducing or comparing
results outside this repository state.

## The four detectors

The training module uses these detector classes and settings:

| Detector | Class | Settings |
|---|---|---|
| KNN | `pyod.models.knn.KNN` | `n_neighbors=20`, `contamination=0.01` |
| LOF | `pyod.models.lof.LOF` | `n_neighbors=20`, `contamination=0.01` |
| Isolation Forest | `pyod.models.iforest.IForest` | `n_estimators=200`, `contamination=0.01`, `random_state=42` |
| ECOD | `pyod.models.ecod.ECOD` | `contamination=0.01` |

For every detector, the training module calls `fit(X)` and saves the fitted
estimator. During inference, the scoring module:

1. Calls `decision_function(X)` for `<Detector>_score`.
2. Calls `predict(X)` for `<Detector>_flag`.

Accordingly:

- KNN flag = a record whose PyOD KNN label is `True`.
- LOF flag = a record whose PyOD LOF label is `True`.
- Isolation Forest flag = a record whose PyOD IForest label is `True`.
- ECOD flag = a record whose PyOD ECOD label is `True`.

The configured contamination is `0.01` (1%) for each detector. The fitted
`threshold_` is stored inside each estimator in `models/models.joblib`, but
the scoring JSON does not currently include those thresholds.

## Stable rule IDs

### ANOMALY-REVIEW-001: Detector flags are human-review signals

When at least one detector flags a record, report the result only as a signal
to review the record relative to this model's reference data and feature
setup. The flags are not probabilities and do not establish fraud, an
incorrect sale, a bad valuation, or a validated risk. Explanations citing this
rule must also cite the record fields retrieved from the same cleaned
snapshot.

This is a project interpretation policy for the anomaly detectors, not an
official property-market rule. Its source is the detector configuration and
limitations documented in this file.

## Missing and unusable inputs

- Rows missing `date_of_sale`, `county`, `price_per_sq_m`, or
  `is_full_market_price` are excluded before feature construction.
- Rows with invalid or missing derived `sale_year`, month, or log-price values
  are dropped by the shared feature-preparation function.
- The current cleaned snapshot has no missing values in the four core fields
  and no non-finite price-per-square-metre values, so the verified snapshot
  reaches this filtering step without those core missing cases.
- Excluded records receive no score or flag in the current scoring output.
- Invalid non-missing dates and non-numeric prices raise during feature
  conversion; they are not converted into an `insufficient_evidence` result.

An excluded or unscored record must not be interpreted as "detector says not
unusual." It has no evidence at all under the current run.

## Consensus and review priority

The scoring module defines:

```text
vote_count = sum(
  KNN_flag,
  LOF_flag,
  Isolation Forest_flag,
  ECOD_flag
)
```

It stores this as `models_flagging`. The following bands are the provisional
policy for sorting and review, not detector probability bands or validated
risk levels:

| Vote count | Provisional review priority | Meaning |
|---|---|---|
| 0 | No model flag | Continue normal workflow; do not report this as verified normality |
| 1 | Low | One detector found the record unusual; require a targeted spot review |
| 2 | Moderate | Two detectors found the record unusual; prioritize for secondary review |
| 3 | High | Three detectors found the record unusual; prioritize for manual evidence review |
| 4 | Highest in this system | All four found the record unusual; review first |

These bands are provisional. The model-specific cutoffs, 1% contamination,
direction of each score, and exact vote thresholds have not been calibrated
against reviewed outcomes. If future evidence changes them, update this
document and retain the old policy version.

## Evidence to retain in a future report

The future output/report should retain, at minimum:

1. Stable record ID and the raw/source row reference where available.
2. Cleaned snapshot path, raw snapshot hash, cleaned snapshot hash, cleaning
   commit/package version, and snapshot row count.
3. The feature values used by the run:
   `date_of_sale`, `sale_year`, `month_sin`, `month_cos`, county,
   `is_full_market_price`, raw `price_per_sq_m`, log price, and scaled values.
4. Each detector's raw `decision_scores_`, fitted `threshold_`, and boolean
   `flag`.
5. `vote_count` 0 through 4 and the applied `anomaly-consensus-v1` policy
   band.
6. Library/model versions, detector settings, random seed, feature-schema
   version, and training/package commit.
7. Excluded/unscored status and the reason a record did not enter `X`.
8. Manual-review outcome and label, if reviewed.

The supported training command is `poetry run train-anomaly-models`; it uses
the shared feature preparation and writes the fitted preprocessing objects
and detectors to `models/models.joblib`. The `detect-anomaly` CLI writes Parquet
rows containing the source record, detector scores and flags, snapshot
SHA-256, and a templated explanation with its cited fields and rule IDs.
The `explanation` value is `null` when no detector flags a record; failed
evidence checks return `insufficient_evidence` with a reason instead of
explanation text. Fitted thresholds are stored in the model artifact but are
not included in the scored Parquet file. Generated output is not tracked in the
repository.

## Manual-review plan

Use a small stratified sample rather than treating all votes as equally
diagnostic:

- Review all or a small complete sample of vote-count 4 records, as many as
  operationally practical.
- Review a sample of vote-count 3 records.
- Review a sample of vote-count 2 records.
- Review a sample of vote-count 1 records.
- Include a random sample of vote-count 0 records to estimate false negatives
  and to check whether the unflagged class differs.
- Add a random sample across excluded/unscored records to document missing or
  unusable-input behavior.

A useful first pass is a 10-record sample from each available vote band,
subject to the number of records present. The exact sample size, seed, reviewer
instructions, and label schema are **to be confirmed** before field use.

Each reviewed record should receive a documented reason, source evidence,
reviewer, date, and outcome label such as:

- `confirmed_unusual_for_documented_reason`
- `expected_context_not_unusual`
- `data_or_cleaning_issue`
- `insufficient_evidence`

Only reviewed labels can support false-positive, false-negative, precision,
recall, calibration, or risk claims. Until then, the detector output is a
review queue, not an accuracy result.

## Known limitations

- All four detectors receive the same underlying records and engineered
  features. Their 0--4 votes are correlated, not four independent pieces of
  evidence.
- The detectors fit and score the same in-sample matrix. The implementation
  has no held-out reference/evaluation set.
- `contamination=0.01` and the review bands are configuration choices, not
  statistically validated property-market thresholds.
- County one-hot columns, StandardScaler fitting, and the contamination
  threshold are snapshot-specific. Re-running on refreshed data can change
  every flag.
- The CLI can generate record-level JSON, but no generated scoring output,
  numeric threshold table, or reviewed-label dataset is tracked in the
  repository.
- A cleaned-data `id` is only stable within the specific raw-data snapshot,
  per [`docs/ai/sources.md`](sources.md).
- Score magnitudes are detector-specific and cannot be compared directly or
  converted into probabilities.
- The source and cleaning limitations in
  [`docs/ai/sources.md`](sources.md) apply to every feature and record. Area
  extraction, VAT adjustment, date parsing, and source data quality can affect
  `price_per_sq_m` and therefore all four models.
- The project's own [README](../../README.md) states that unusual values do not
  prove fraud.
