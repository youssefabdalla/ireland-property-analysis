# Ireland Property Analysis

An exploratory project using public Irish property data to identify unusual
records and explain data issues in plain language. Model flags are review
signals, not proof of fraud, an incorrect sale, or a bad valuation.

## Current focus

The project is building a trusted, evidence-based explanation loop so an LLM
can explain property data issues simply without inventing facts. The current
pipeline produces anomaly scores and a templated explanation. Its cited
record fields are retrieved from the cleaned dataset, and its rule IDs and
snapshot hash are checked before the explanation is emitted.

The PPR source and data limitations are documented in
[`docs/ai/sources.md`](docs/ai/sources.md); anomaly interpretation guidance is
in [`docs/ai/anomaly_rules.md`](docs/ai/anomaly_rules.md).

## Anomaly analysis

A separate ridge baseline predicts the expected log price per square metre from
county, sale year, cyclic month terms, and the full-market-price flag. Sale
years outside the training snapshot range are clamped to the nearest training
year, and the result records `year_clamped` and `reference_year_used`.

PyOD fits four detectors—KNN, LOF, Isolation Forest, and ECOD—on three
price-centered features: the price residual, a county-scaled robust z-score,
and a standardized log price. County dummies and raw years are not passed to
the detectors, so a rare county or unseen year cannot flag a record on its own.
LOF is fitted on deduplicated feature rows so repeated rows cannot blow up its
threshold.

The output includes detector scores, thresholds, flags, a combined flag count,
the cleaned-snapshot SHA-256, a checked template explanation, and a
property-friendly reference context: the typical reference price per square
metre, the unflagged price range, direction and percentage difference, and
comparable PPR cohort stats. These are model reference values relative to the
cleaned PPR snapshot, not a property valuation. Detector scores are not
probabilities or validated risk measures.

## Command-line tools

| Command | Purpose |
|---|---|
| `download-raw` | Download the PPR source CSV. |
| `clean-properties` | Create the cleaned property dataset. |
| `train-anomaly-models` | Retrain the detectors and preprocessing objects and save model artifacts. |
| `detect-anomaly` | Score cleaned records and write Parquet with flags and checked explanations. |
| `check-property` | Score one property record from a JSON file and print the result. |
| `run-property-pipeline` | Download, clean, check model freshness, optionally retrain, and detect anomalies end to end. |

Run the pipeline from the repository root:

```bash
poetry run run-property-pipeline
```

The first run trains models if model artifacts or metadata are missing. Later
runs reuse the models when the cleaned snapshot hash matches the training
snapshot. If it changes, the command stops rather than scoring with stale
models; pass `--force-retrain` to fit new models and update the metadata.
Changes to the raw CSV alone do not require retraining when the cleaned
snapshot is byte-for-byte unchanged.

The generated `models/model_metadata.json` stores the latest source hashes,
row count, and fitted `model_thresholds`. Use
`--help` with a command to see all options. Model artifact details are in
[`models/MODELS.md`](models/MODELS.md).

To check one record, pass a JSON object with cleaned or raw PPR field names:

```bash
poetry run check-property --input-json examples/record.json
poetry run check-property --input-json examples/record.json --json
```

The command exits `0` for any completed scoring (flagged or not), `1` when the
record is `unscorable` or `insufficient_evidence`, and `2` for usage or file
errors. Use `--models-file`, `--metadata-file`, and `--cleaned-file` to point
at a different snapshot or model artifact.

## Environment and tests

Use [`scripts/bootstrap.sh`](scripts/bootstrap.sh) to set up the local
environment. It supports Python 3.12 or 3.13 and installs the project and
development dependencies into `.venv`.

```bash
./scripts/bootstrap.sh
poetry run pytest
```

The active property data source is the
[Property Price Register](https://www.propertypriceregister.ie/).
