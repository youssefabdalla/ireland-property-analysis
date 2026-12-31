from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import ValidationError

from ireland_property_analysis.anomaly.explanations import (
    DEFAULT_RULES_FILE,
    DETECTOR_FLAG_COLUMNS,
    EVIDENCE_FIELDS,
    ExplanationResult,
    json_value,
    load_available_rule_ids,
    validate_and_render_explanation,
)
from ireland_property_analysis.anomaly.features import default_cleaned_records_file, get_record_features
from ireland_property_analysis.anomaly.metadata import (
    DEFAULT_MODEL_METADATA_FILE,
    CleanedSnapshotMismatchError,
    verify_cleaned_snapshot,
)
from ireland_property_analysis.anomaly.models import ModelArtifacts, load_model_artifacts
from ireland_property_analysis.anomaly.schemas import (
    MISSING_RECORD_ID,
    PropertyRecordInput,
    RecordScoreResult,
    describe_validation_error,
    insufficient_evidence_record,
    unscorable_record,
)

DETECTOR_NAMES = tuple(DETECTOR_FLAG_COLUMNS)


def score_features(features: pd.DataFrame, models_artifacts: ModelArtifacts) -> pd.DataFrame:
    """Score feature rows with the saved detectors using their inference APIs."""
    models = (
        ("KNN", models_artifacts["KNN_estimator"]),
        ("LOF", models_artifacts["LOF_estimator"]),
        ("Isolation Forest", models_artifacts["Isolation_Forest_estimator"]),
        ("ECOD", models_artifacts["ECOD_estimator"]),
    )
    scored = pd.DataFrame(index=features.index)
    flag_columns = []

    for name, model in models:
        score_column = f"{name}_score"
        flag_column = f"{name}_flag"
        scored[score_column] = model.decision_function(features)
        scored[flag_column] = np.asarray(model.predict(features), dtype=bool)
        flag_columns.append(flag_column)

    scored["models_flagging"] = scored[flag_columns].sum(axis=1)
    return scored


def _detector_row(record_id: str, snapshot_sha256: str, scored: pd.DataFrame) -> dict[str, object]:
    """Build the detector result in the shape the explanation validator expects."""
    row = scored.iloc[0]
    detector_result: dict[str, object] = {
        "id": record_id,
        "snapshot_sha256": snapshot_sha256,
        "models_flagging": int(row["models_flagging"]),
    }
    for name in DETECTOR_NAMES:
        detector_result[f"{name}_flag"] = bool(row[f"{name}_flag"])
    return detector_result


def score_record(
    record: PropertyRecordInput | Mapping[str, object] | pd.Series,
    models_file: str | Path | None = None,
    cleaned_file: str | Path = default_cleaned_records_file,
    metadata_file: str | Path = DEFAULT_MODEL_METADATA_FILE,
    rules_file: str | Path = DEFAULT_RULES_FILE,
    artifacts: ModelArtifacts | None = None,
) -> RecordScoreResult:
    """Score one property record against the fitted detectors.

    ``record`` may be a :class:`PropertyRecordInput`, a mapping, or a Series, and
    may use cleaned or raw PPR column names. Pass ``artifacts`` to reuse loaded
    models; otherwise ``models_file`` is loaded and an explicit ``artifacts``
    value wins.

    Returns ``scored`` with detector scores, flags and an explanation,
    ``unscorable`` with a reason when the record cannot produce features, or
    ``insufficient_evidence`` when the reference snapshot, models, or rules are
    unusable. Nothing raises for bad input.

    Flags and vote counts match batch scoring, but raw detector scores are only
    approximately comparable to the batch output: pyod's ECOD and LOF recompute
    neighbourhood statistics over the rows passed in, so a single-row query can
    differ slightly from the same row scored inside a full batch. A flag can
    therefore flip when a score sits within that margin of the fitted threshold.
    """
    try:
        record_input = PropertyRecordInput.from_record(record)
    except (ValidationError, TypeError, ValueError) as error:
        reason = describe_validation_error(error) if isinstance(error, ValidationError) else str(error)
        return unscorable_record(MISSING_RECORD_ID, "invalid_input", f"invalid_input: {reason}")

    record_id = record_input.record_id
    try:
        snapshot_sha256 = verify_cleaned_snapshot(metadata_file, cleaned_file)
    except CleanedSnapshotMismatchError as error:
        return insufficient_evidence_record(record_id, f"snapshot_mismatch: {error}")
    except (OSError, ValueError) as error:
        return insufficient_evidence_record(record_id, f"snapshot_unavailable: {error}")

    if artifacts is None:
        try:
            artifacts = load_model_artifacts(models_file)
        except Exception as error:
            # A corrupt or incompatible artifact can surface as EOFError, KeyError,
            # ImportError or a pickle error, so the type is not worth enumerating.
            return insufficient_evidence_record(record_id, f"models_unavailable: {error}")

    source_record = record_input.as_feature_record()
    features = get_record_features(record_input, artifacts)
    if features["status"] == "unscorable":
        return unscorable_record(record_id, features["reason_code"], features["reason"])

    scored = score_features(features["features"], artifacts)
    row = scored.iloc[0]
    source_record["id"] = record_id

    try:
        available_rule_ids = load_available_rule_ids(rules_file)
    except (OSError, ValueError) as error:
        return insufficient_evidence_record(record_id, f"rules_unavailable: {error}")

    explanation: ExplanationResult | None = None
    if int(row["models_flagging"]) > 0:
        explanation = validate_and_render_explanation(
            record_id,
            _detector_row(record_id, snapshot_sha256, scored),
            source_record,
            snapshot_sha256,
            available_rule_ids,
        )

    return {
        "status": "scored",
        "record_id": record_id,
        "snapshot_sha256": snapshot_sha256,
        "fields": {field: json_value(source_record[field]) for field in EVIDENCE_FIELDS if field in source_record},
        "scores": {name: float(row[f"{name}_score"]) for name in DETECTOR_NAMES},
        "flags": {name: bool(row[f"{name}_flag"]) for name in DETECTOR_NAMES},
        "models_flagging": int(row["models_flagging"]),
        "explanation": explanation,
    }
