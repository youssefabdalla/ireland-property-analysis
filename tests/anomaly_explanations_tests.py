import hashlib
from pathlib import Path

import pandas as pd

from ireland_property_analysis.anomaly.explanations import (
    flatten_explanation,
    render_scored_explanations,
    validate_and_render_explanation,
)

RULE_ID = "ANOMALY-REVIEW-001"


def _write_snapshot(path: Path) -> tuple[pd.DataFrame, str]:
    records = pd.DataFrame(
        {
            "id": ["123"],
            "date_of_sale": ["01/02/2024"],
            "county": ["Cork"],
            "price_per_sq_m": [2500.0],
            "is_full_market_price": [True],
        }
    )
    records.to_parquet(path, index=False)
    return records, hashlib.sha256(path.read_bytes()).hexdigest()


def _detector_result(snapshot_sha256: str, **overrides: object) -> dict[str, object]:
    result: dict[str, object] = {
        "id": "123",
        "snapshot_sha256": snapshot_sha256,
        "KNN_flag": True,
        "LOF_flag": False,
        "Isolation Forest_flag": True,
        "ECOD_flag": False,
        "models_flagging": 2,
    }
    result.update(overrides)
    return result


def test_validate_and_render_explanation_uses_source_fields_and_documented_rule(tmp_path):
    records, snapshot_sha256 = _write_snapshot(tmp_path / "cleaned.parquet")

    result = validate_and_render_explanation(
        "123",
        _detector_result(snapshot_sha256),
        {str(key): value for key, value in records.iloc[0].items()},
        snapshot_sha256,
        {RULE_ID},
    )

    assert result["status"] == "ok"
    assert result["evidence"]["snapshot_sha256"] == snapshot_sha256
    assert result["evidence"]["fields"] == {
        "date_of_sale": "01/02/2024",
        "county": "Cork",
        "price_per_sq_m": 2500.0,
        "is_full_market_price": True,
    }
    assert result["evidence"]["rule_ids"] == [RULE_ID]
    assert "flagged by 2 of 4" in result["explanation"]


def test_validate_and_render_explanation_rejects_wrong_snapshot(tmp_path):
    records, snapshot_sha256 = _write_snapshot(tmp_path / "cleaned.parquet")

    result = validate_and_render_explanation(
        "123",
        _detector_result("wrong-hash"),
        {str(key): value for key, value in records.iloc[0].items()},
        snapshot_sha256,
        {RULE_ID},
    )

    assert result == {"status": "insufficient_evidence", "reason": "snapshot_mismatch"}


def test_validate_and_render_explanation_rejects_unknown_rule_id(tmp_path):
    records, snapshot_sha256 = _write_snapshot(tmp_path / "cleaned.parquet")

    result = validate_and_render_explanation(
        "123",
        _detector_result(snapshot_sha256),
        {str(key): value for key, value in records.iloc[0].items()},
        snapshot_sha256,
        set(),
    )

    assert result == {"status": "insufficient_evidence", "reason": "unknown_rule_id"}


def test_validate_and_render_explanation_rejects_unknown_record(tmp_path):
    _, snapshot_sha256 = _write_snapshot(tmp_path / "cleaned.parquet")

    result = validate_and_render_explanation(
        "missing",
        _detector_result(snapshot_sha256, id="missing"),
        None,
        snapshot_sha256,
        {RULE_ID},
    )

    assert result == {"status": "insufficient_evidence", "reason": "record_not_found_or_ambiguous"}


def test_validate_and_render_explanation_requires_at_least_one_detector_flag(tmp_path):
    records, snapshot_sha256 = _write_snapshot(tmp_path / "cleaned.parquet")

    result = validate_and_render_explanation(
        "123",
        _detector_result(
            snapshot_sha256,
            **{
                "KNN_flag": False,
                "Isolation Forest_flag": False,
                "models_flagging": 0,
            },
        ),
        {str(key): value for key, value in records.iloc[0].items()},
        snapshot_sha256,
        {RULE_ID},
    )

    assert result == {"status": "insufficient_evidence", "reason": "no_detector_flag"}


def test_render_scored_explanations_leaves_unflagged_records_without_explanation():
    snapshot_sha256 = "snapshot-hash"
    source_records = pd.DataFrame({"id": ["123"]})
    scored_records = pd.DataFrame(
        [
            {
                "id": "123",
                "snapshot_sha256": snapshot_sha256,
                "KNN_flag": False,
                "LOF_flag": False,
                "Isolation Forest_flag": False,
                "ECOD_flag": False,
                "models_flagging": 0,
            }
        ]
    )

    explanations = render_scored_explanations(source_records, scored_records, snapshot_sha256)

    assert explanations == [None]


def test_flatten_explanation_preserves_status_text_reason_and_nulls():
    successful = {
        "status": "ok",
        "record_id": "123",
        "explanation": "Record 123 was flagged. Rule ANOMALY-REVIEW-001: detector flags are a review signal.",
        "evidence": {
            "snapshot_sha256": "snapshot-hash",
            "fields": {},
            "detector_flags": {},
            "rule_ids": [RULE_ID],
        },
    }

    assert flatten_explanation(successful) == {
        "explanation_status": "ok",
        "explanation_text": "Record 123 was flagged.",
        "explanation_reason": "Rule ANOMALY-REVIEW-001: detector flags are a review signal.",
    }
    assert flatten_explanation({"status": "insufficient_evidence", "reason": "snapshot_mismatch"}) == {
        "explanation_status": "insufficient_evidence",
        "explanation_text": None,
        "explanation_reason": "snapshot_mismatch",
    }
    assert flatten_explanation(None) == {
        "explanation_status": None,
        "explanation_text": None,
        "explanation_reason": None,
    }
