# Trusted sources and data provenance

**Checked:** 2026-12-27
**Purpose:** Identify the sources the property-issue explainer may rely on, how they become project data, and what must be verified before making claims.

## Source of truth

For property facts, use the project's cleaned PPR dataset and identify the exact snapshot used. The language model is not a source of facts. It may explain a supplied issue, but code must retrieve the record values and validate any evidence references against that same snapshot.

Markdown documents are for source provenance and documented rules; they are not a copy of the property records. Numeric property facts must come from the cleaned dataset.

## Sources

### Property Price Register (PPR) — active property source

- **Publisher/source:** Property Price Register download site.
- **Official download:** [PPR-ALL.zip](https://www.propertypriceregister.ie/website/npsra/ppr/npsra-ppr.nsf/Downloads/PPR-ALL.zip/$FILE/PPR-ALL.zip)
- **Downloaded raw CSV path:** `data/raw/raw_property_data.csv`
- **Archive handling:** `download-raw` extracts the first CSV in the ZIP to the `--file` path by default, then removes the temporary ZIP. Use `--no-is-zip` when the URL returns a CSV directly.
- **Latest raw CSV SHA-256:** Recorded in `models/model_metadata.json` after a pipeline run or when `train-anomaly-models` is given `--raw-file`.
- **Cleaned file path used by `clean-properties` and anomaly detection:** `data/cleaned/cleaned_properties.parquet`
- **Latest cleaned-file SHA-256:** Recorded in `models/model_metadata.json` after a successful training or pipeline run.
- **Data download/cleaning implementation inspected:** Package `0.1.0` at Git commit `4031ac8aa38d7984d42d6226f4f3f1a3e1e29a10`
- **Model training implementation:** [`training.py`](../../src/ireland_property_analysis/anomaly/training.py), invoked with `poetry run train-anomaly-models`
- **Cleaning implementation:** [`clean_properties.py`](../../src/ireland_property_analysis/clean_properties.py), [`ingestion.py`](../../src/ireland_property_analysis/ingestion.py), [`utils.py`](../../src/ireland_property_analysis/utils.py), and [`clean_data.py`](../../src/ireland_property_analysis/cli/clean_data.py)
- **Cleaned row count:** Recorded in `models/model_metadata.json`.
- **Regenerate with:**

  ```bash
  poetry run run-property-pipeline
  ```

  Use `--help` to override file paths or source URL. If the cleaned snapshot
  differs from the one used to train the saved models, the pipeline fails
  unless `--force-retrain` is supplied. The first run trains automatically
  when model artifacts or metadata are missing.

The cleaner reads the PPR CSV and produces the `CleanedPropertyListing` fields defined in [`schema.py`](../../src/ireland_property_analysis/schema.py). The current `id` is assigned from the CSV line number (starting at line 2), so it is only a stable reference within a specific raw-file snapshot. Use the raw-file or cleaned-file hash alongside the ID; do not treat the ID alone as a permanent property identifier.

## Transformations and known limitations

The current cleaning behavior is implemented in [`ingestion.py`](../../src/ireland_property_analysis/ingestion.py) and [`utils.py`](../../src/ireland_property_analysis/utils.py). Treat these as implementation details to verify, not as independently validated property-market rules.

- **Sale date:** The source column is labelled `Date of Sale (dd/mm/yyyy)`, but parsing currently calls `dateutil` without explicitly setting `dayfirst=True`. Verify date interpretation before making time-based claims.
- **Price:** Currency parsing removes characters other than digits and periods. If a record is marked VAT-exclusive, the cleaner multiplies its price by 1.135, based on an assumed 13.5% rate. Treat that adjusted value as a project calculation, not as the unmodified source price or a verified historical tax determination.
- **Area and price per square metre:** The cleaner takes the first number in `Property Size Description` as the area and divides the cleaned price by it. It does not verify units or interpret ranges and qualifiers. Check the source description before relying on `price_per_sq_m`.
- **Failed records:** Invalid records are excluded from the cleaned Parquet output and counted in the CLI's report/error CSVs. An absent record may therefore mean it failed cleaning; it does not establish that the property or source row did not exist.
- **Scope:** The README describes results as exploratory and says an unusual value does not prove fraud. Preserve that limitation in any user-facing explanation.

## Rules and evidence policy

The cleaning code contains validation and conversion behavior, but these are not independently reviewed property-market rules. The anomaly policy has the stable ID `ANOMALY-REVIEW-001`; it documents how to interpret detector flags as review signals, not a domain rule for determining whether a sale is wrong. Do not present a model threshold or heuristic as an official property rule. Add any future rule to the trusted rule set only with its definition, source, scope, and limitations documented.

Every explanation should be traceable to:

1. The cleaned-data snapshot (path and SHA-256).
2. The record ID and field names/values used as evidence.
3. Any applicable documented rule ID and its source.

Retrieve numeric facts by exact record/field lookup, then validate citations and values against the same snapshot. If the record, rule, or supporting evidence is missing or conflicting, report insufficient evidence rather than filling gaps with model-generated claims.

## Snapshot handling

The raw PPR CSV and cleaned Parquet file are generated local inputs and are not tracked in the repository. Obtain source data from its publisher and regenerate the cleaned snapshot with the documented pipeline when those files are unavailable.

Whenever the data is refreshed, record the source download date, raw-file SHA-256, cleaning command/code version, cleaned-file SHA-256, and ingestion totals. Explanations and evaluation cases should identify the snapshot they expect. The cleaner defaults to `data/raw/raw_property_data.csv` and `data/cleaned/cleaned_properties.parquet`; override these paths when processing a different snapshot.