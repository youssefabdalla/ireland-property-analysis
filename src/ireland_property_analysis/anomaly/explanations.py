import json
import re
from collections.abc import Mapping
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Final, Literal, TypedDict

import numpy as np
import pandas as pd

from ireland_property_analysis.anomaly.models import DETECTOR_ESTIMATOR_KEYS
from ireland_property_analysis.utils import find_project_root

DEFAULT_RULES_FILE = find_project_root() / "docs" / "ai" / "anomaly_rules.md"
RULE_ID = "ANOMALY-REVIEW-001"
EXPLANATION_STATUS_OK: Final = "ok"
EXPLANATION_STATUS_INSUFFICIENT_EVIDENCE: Final = "insufficient_evidence"
RULE_ID_PATTERN = re.compile(r"^###\s+(ANOMALY-[A-Z0-9-]+):", re.MULTILINE)
EVIDENCE_FIELDS = ("date_of_sale", "county", "price_per_sq_m", "is_full_market_price")
DETECTOR_FLAG_COLUMNS = {name: f"{name}_flag" for name in DETECTOR_ESTIMATOR_KEYS}


class ExplanationEvidence(TypedDict):
    snapshot_sha256: str
    fields: dict[str, object]
    detector_flags: dict[str, bool]
    rule_ids: list[str]


class SuccessfulExplanation(TypedDict):
    status: Literal["ok"]
    record_id: str
    explanation: str
    evidence: ExplanationEvidence


class InsufficientEvidence(TypedDict):
    status: Literal["insufficient_evidence"]
    reason: str


ExplanationResult = SuccessfulExplanation | InsufficientEvidence


def load_available_rule_ids(rules_file: str | Path = DEFAULT_RULES_FILE) -> set[str]:
    """Return the rule IDs documented in a rules file."""
    return set(RULE_ID_PATTERN.findall(Path(rules_file).read_text(encoding="utf-8")))


def flatten_explanation(
    explanation: ExplanationResult | None,
) -> dict[str, str | None]:
    """Return a Parquet-friendly representation of an explanation result."""
    status = explanation["status"] if explanation is not None else None

    if explanation is None:
        text = reason = None
    elif explanation["status"] == EXPLANATION_STATUS_INSUFFICIENT_EVIDENCE:
        text = None
        reason = explanation["reason"]
    else:
        text, separator, reason = explanation["explanation"].partition(f" Rule {RULE_ID}: ")
        if not separator:
            raise ValueError(f"Explanation is missing its {RULE_ID} reason.")
        reason = f"Rule {RULE_ID}: {reason}"

    return {
        "explanation_status": status,
        "explanation_text": text,
        "explanation_reason": reason,
    }


def json_value(value: object) -> object:
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return None if value.is_nan() else str(value)
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return None
    if isinstance(value, np.generic):
        return json_value(value.item())
    return value


def validate_and_render_explanation(
    record_id: str,
    detector_result: Mapping[str, object],
    record: Mapping[str, object] | None,
    snapshot_sha256: str,
    available_rule_ids: set[str],
) -> ExplanationResult:
    """Validate one scored record against its source fields before rendering."""
    if not record_id:
        return {"status": EXPLANATION_STATUS_INSUFFICIENT_EVIDENCE, "reason": "invalid_record_id"}
    if detector_result.get("snapshot_sha256") != snapshot_sha256:
        return {"status": EXPLANATION_STATUS_INSUFFICIENT_EVIDENCE, "reason": "snapshot_mismatch"}
    if str(detector_result.get("id")) != record_id:
        return {"status": EXPLANATION_STATUS_INSUFFICIENT_EVIDENCE, "reason": "detector_record_mismatch"}
    if record is None or str(record.get("id")) != record_id:
        return {"status": EXPLANATION_STATUS_INSUFFICIENT_EVIDENCE, "reason": "record_not_found_or_ambiguous"}
    if any(field not in record or json_value(record[field]) is None for field in EVIDENCE_FIELDS):
        return {"status": EXPLANATION_STATUS_INSUFFICIENT_EVIDENCE, "reason": "cited_field_missing"}
    if RULE_ID not in available_rule_ids:
        return {"status": EXPLANATION_STATUS_INSUFFICIENT_EVIDENCE, "reason": "unknown_rule_id"}

    detector_flags = {}
    for name, column in DETECTOR_FLAG_COLUMNS.items():
        flag = detector_result.get(column)
        if not isinstance(flag, (bool, np.bool_)):
            return {"status": EXPLANATION_STATUS_INSUFFICIENT_EVIDENCE, "reason": "invalid_detector_result"}
        detector_flags[name] = bool(flag)

    vote_count = sum(detector_flags.values())
    reported_vote_count = detector_result.get("models_flagging")
    if (
        isinstance(reported_vote_count, (bool, np.bool_))
        or not isinstance(reported_vote_count, (int, np.integer))
        or int(reported_vote_count) != vote_count
    ):
        return {"status": EXPLANATION_STATUS_INSUFFICIENT_EVIDENCE, "reason": "detector_votes_inconsistent"}
    if vote_count == 0:
        return {"status": EXPLANATION_STATUS_INSUFFICIENT_EVIDENCE, "reason": "no_detector_flag"}

    fields = {field: json_value(record[field]) for field in EVIDENCE_FIELDS}
    flagged_detectors = [name for name, flagged in detector_flags.items() if flagged]
    explanation = (
        f"Record {record_id} was flagged by {vote_count} of 4 anomaly detectors "
        f"({', '.join(flagged_detectors)}) for human review. The cleaned snapshot "
        f"records these cited fields: {json.dumps(fields, sort_keys=True, ensure_ascii=False)}. "
        f"Rule {RULE_ID}: detector flags are a review signal relative to the model's "
        "reference data, not proof of fraud, an incorrect sale, a bad valuation, "
        "or validated risk."
    )
    return {
        "status": EXPLANATION_STATUS_OK,
        "record_id": record_id,
        "explanation": explanation,
        "evidence": {
            "snapshot_sha256": snapshot_sha256,
            "fields": fields,
            "detector_flags": detector_flags,
            "rule_ids": [RULE_ID],
        },
    }


def render_scored_explanations(
    source_records: pd.DataFrame,
    scored_records: pd.DataFrame,
    snapshot_sha256: str,
    rules_file: str | Path = DEFAULT_RULES_FILE,
) -> list[ExplanationResult | None]:
    """Explain flagged rows, leaving unflagged rows without explanation text."""
    records_by_id: dict[str, dict[str, object]] = {}
    duplicate_ids: set[str] = set()
    if "id" in source_records:
        for row in source_records.to_dict(orient="records"):
            source_record: dict[str, object] = {str(key): value for key, value in row.items()}
            record_id = json_value(source_record["id"])
            if record_id is None:
                continue
            key = str(record_id)
            if key in records_by_id:
                duplicate_ids.add(key)
            else:
                records_by_id[key] = source_record

    available_rule_ids = load_available_rule_ids(rules_file)
    explanations: list[ExplanationResult | None] = []
    for row in scored_records.to_dict(orient="records"):
        detector_result: dict[str, object] = {str(key): value for key, value in row.items()}
        record_id = json_value(detector_result.get("id"))
        if record_id is not None:
            record_id = str(record_id)

        flags = [detector_result.get(column) for column in DETECTOR_FLAG_COLUMNS.values()]
        if detector_result.get("models_flagging") == 0 and all(flag is False for flag in flags):
            explanations.append(None)
            continue

        record: Mapping[str, object] | None = None
        if record_id is not None and record_id not in duplicate_ids:
            record = records_by_id.get(record_id)
        explanations.append(
            validate_and_render_explanation(
                record_id if record_id is not None else "",
                detector_result,
                record,
                snapshot_sha256,
                available_rule_ids,
            )
        )
    return explanations
