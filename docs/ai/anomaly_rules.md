# PyOD anomaly and review policy

## Status and scope

This document describes the anomaly-detection experiment implemented in
[`notebooks/od.ipynb`](../../notebooks/od.ipynb). It is a human-review aid for
cleaned Irish property-sale records, not a finding about the seller, buyer,
sale, or property value.

A detector flag means only:

> This record is unusual relative to the complete in-sample cleaned PPR
> reference dataset and feature setup used by the notebook.

It does **not** mean fraud, an incorrect sale, a bad valuation, or a validated
risk. It is also not a probability. The four votes describe overlap in the
detectors' flags for this notebook configuration; they do not establish
accuracy or risk.

## Use case and reference snapshot

The notebook is trying to identify cleaned properties with unusual
`price_per_sq_m` values for human review. It also includes sale timing,
county, and full-market-price status in the model inputs.

The repository's cleaned PPR snapshot is documented in
[`docs/ai/sources.md`](sources.md):

- Cleaned path: `processed-data/cleaned_properties.parquet`
- Cleaned SHA-256:
  `52705a6e5cf127175da7028a6c388af2a4cc158a2f199c78ff3d835ade1a2500`
- Raw PPR CSV path after extraction: `data/raw/PPR-ALL.csv`
- Raw SHA-256:
  `9449673de6b7e674909b5afaf386f2086f0f3bcadc6fd6573d25f00026a68b60`
- Cleaning/code version: package `0.1.0`, Git commit
  `e66ebb50001717365a6f501ba7ccbf842035ec31`
- Current cleaned row count recorded in the provenance: 52,838

The cleaned snapshot itself was inspected and contains 52,838 rows. It contains
no missing values in `date_of_sale`, `county`, `price_per_sq_m`, or
`is_full_market_price`, and no non-finite `price_per_sq_m` value. The notebook
reads this snapshot directly and fits all four detectors on the same usable
rows; there is no train/test split.

## Implemented feature and preprocessing specification

The core source fields are:

- `date_of_sale`
- `county`
- `price_per_sq_m`
- `is_full_market_price`

For a record to enter the model matrix, the notebook first removes rows with a
missing value in any of those four fields.

It then derives and combines the following features:

| Feature | Transformation |
|---|---|
| Sale year | `date_of_sale` converted to datetime, extracting year, then `sklearn.preprocessing.StandardScaler` fitted on that year column |
| Sale month | Cyclic sine/cosine encoding: `sin(2*pi*month/12)` and `cos(2*pi*month/12)` |
| Price per square metre | Numeric conversion, natural log, then `StandardScaler` fitted on the log column |
| County | One-hot/dummy encoding of `county`, prefixed with `county`, represented as integers |
| Full market price | Converted with `astype(int)` |

The final matrix is named `X` in the notebook. County dummy columns are
generated from the in-sample usable rows, so the exact county column set is
the set present in that snapshot; it is **to be confirmed** from a future
persisted run or export.

The notebook after feature derivation drops rows with missing `sale_year`,
`month_sin`, `month_cos`, or `log_price_per_sq_m`. It does not save the
excluded-row list or report an excluded-row count. The `X` index is used to
align the scored records.

## Library and model versions

Verified dependency versions in [`pyproject.toml`](../../pyproject.toml) and
[`poetry.lock`](../../poetry.lock):

- PyOD: `3.6.10`
- scikit-learn: `1.10.0`
- pandas: `2.3.3`
- NumPy: `2.5.3`
- PyArrow: `26.0.1`
- Matplotlib: `3.11.2`
- Project/package: `0.1.0`
- Notebook-recorded kernel Python: `3.13.18`
- Project-supported Python range: `>=3.12,<3.14`

Exact versions of the execution environment and a run-level package
environment snapshot are **to be confirmed** before reproducing or comparing
results outside this repository state.

## The four detectors

The exact detector names and settings implemented in the notebook are:

| Detector | Notebook class | Settings |
|---|---|---|
| KNN | `pyod.models.knn.KNN` | `n_neighbors=20`, `contamination=0.01` |
| LOF | `pyod.models.lof.LOF` | `n_neighbors=20`, `contamination=0.01` |
| Isolation Forest | `pyod.models.iforest.IForest` | `n_estimators=200`, `contamination=0.01`, `random_state=42` |
| ECOD | `pyod.models.ecod.ECOD` | `contamination=0.01` |

For every detector, the notebook:

1. Calls `model.fit(X)`.
2. Reads `model.decision_scores_` into `<Detector>_score`.
3. Reads `model.labels_.astype(bool)` into `<Detector>_flag`.
4. Uses PyOD's fitted `model.threshold_` to visualize the flag threshold.

Accordingly:

- KNN flag = a record whose PyOD KNN label is `True`.
- LOF flag = a record whose PyOD LOF label is `True`.
- Isolation Forest flag = a record whose PyOD IForest label is `True`.
- ECOD flag = a record whose PyOD ECOD label is `True`.

The configured contamination is `0.01` (1%) for each detector. The actual
numeric `model.threshold_` value is produced during fit and is not persisted
by the notebook. Its numeric value for the cleaned snapshot is therefore
**to be confirmed** from a rerun that saves thresholds and scores.

## Missing and unusable inputs

- Rows missing `date_of_sale`, `county`, `price_per_sq_m`, or
  `is_full_market_price` are excluded before feature construction.
- Rows with invalid or missing derived `sale_year`, month, or log-price values
  are dropped in the notebook's second `dropna` step.
- The current cleaned snapshot has no missing values in the four core fields
  and no non-finite price-per-square-metre values, so the verified snapshot
  reaches this filtering step without those core missing cases.
- The notebook does not define an explicit row-level error column or a
  score/flag fallback for excluded records.
- Conversion behavior for unexpected non-numeric prices or invalid dates
  outside the current snapshot is **to be confirmed** through a reproducible
  run. In particular, a future implementation should define whether conversion
  errors become excluded records, `NaN`, or retained unusable values.

An excluded or unscored record must not be interpreted as "detector says not
unusual." It has no evidence at all under the current run.

## Consensus and review priority

The notebook defines:

```text
vote_count = sum(
  KNN_flag,
  LOF_flag,
  Isolation_Forest_flag,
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
   version, and notebook/package commit.
7. Excluded/unscored status and the reason a record did not enter `X`.
8. Manual-review outcome and label, if reviewed.

The notebook currently only creates scored in-memory objects and plots; it does
not save a scored CSV/Parquet report or persisted thresholds in a repository
output directory.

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
- There is no persisted record-level output, numeric threshold table, or
  reviewed-label dataset in the repository.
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
