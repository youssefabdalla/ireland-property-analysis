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

The feature pipeline engineers:

- Sale year, standardized to put it on a comparable scale with other numeric
  inputs.
- Sale month as sine/cosine values, so months near the end and start of the
  year remain close in the model representation.
- The natural log of price per square metre, then standardizes it to reduce
  skew and scale differences.
- County indicator columns and the full-market-price flag.

PyOD fits four detectors—KNN, LOF, Isolation Forest, and ECOD—to identify
unusual records. The output includes detector scores and flags, a combined
flag count, the cleaned-snapshot SHA-256, and a checked template explanation.
Detector scores are not probabilities or validated risk measures.

## Command-line tools

| Command | Purpose |
|---|---|
| `download-raw` | Download the PPR source CSV. |
| `clean-properties` | Create the cleaned property dataset. |
| `train-anomaly-models` | Retrain the detectors and preprocessing objects and save model artifacts. |
| `detect-anomaly` | Score cleaned records and write JSON with flags and checked explanations. |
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

The generated `models/model_metadata.json` stores the latest source hashes and
row count alongside the model's training hash and fitted thresholds. Use
`--help` with a command to see all options. Model artifact details are in
[`models/MODELS.md`](models/MODELS.md).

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
