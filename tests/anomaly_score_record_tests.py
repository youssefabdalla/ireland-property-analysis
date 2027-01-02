import hashlib
import json
from datetime import date

import joblib
import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from ireland_property_analysis.anomaly import scoring
from ireland_property_analysis.anomaly.baseline import ContextBaseline
from ireland_property_analysis.anomaly.features import build_features, get_record_features
from ireland_property_analysis.anomaly.metadata import sha256_file, write_model_metadata
from ireland_property_analysis.anomaly.models import FEATURE_SCHEMA_VERSION, ModelArtifacts
from ireland_property_analysis.anomaly.schemas import PropertyRecordInput
from ireland_property_analysis.anomaly.scoring import score_features, score_record

RULES_TEXT = "### ANOMALY-REVIEW-001: Detector flags are human-review signals\n"


class _SyntheticDetector:
    """Deterministic detector keyed on the magnitude of one feature column, so
    scores do not depend on how many rows are scored at once."""

    def __init__(self, threshold: float, column: str = "contextual_robust_z") -> None:
        self.threshold = threshold
        self.threshold_ = threshold
        self.column = column

    def decision_function(self, features: pd.DataFrame) -> np.ndarray:
        return np.abs(features[self.column].to_numpy(dtype=float))

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return (self.decision_function(features) > self.threshold).astype(int)


def _fake_baseline(counties=("Dublin", "Cork")) -> ContextBaseline:
    county_columns = [f"county_{county}" for county in counties]
    feature_names = [*county_columns, "sale_year_centered", "month_sin", "month_cos", "is_full_market_price"]
    estimator = Ridge(alpha=1.0)
    estimator.fit(pd.DataFrame(np.zeros((2, len(feature_names))), columns=feature_names), [8.0, 8.0])
    return {"estimator": estimator, "county_columns": county_columns, "year_center": 2015.0}


def _fake_artifacts(counties=("Dublin", "Cork")) -> ModelArtifacts:
    return {
        "context_baseline": _fake_baseline(counties),
        "county_residual_scale": {county: 0.5 for county in counties},
        "global_residual_scale": 0.5,
        "global_log_price_scaler": StandardScaler().fit(pd.DataFrame({"log_price_per_sq_m": [1.0, 3.0]})),
        "train_year_min": 2010,
        "train_year_max": 2024,
        "county_feature_names": [f"county_{county}" for county in counties],
        "cohort_stats": {
            "county_year": {},
            "county": {
                county: {"n": 2, "sorted_log_prices": np.array([np.log(200.0), np.log(400.0)])} for county in counties
            },
        },
        "ecod_probe": None,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "KNN_estimator": _SyntheticDetector(5.0),
        "LOF_estimator": _SyntheticDetector(5.0),
        "Isolation_Forest_estimator": _SyntheticDetector(6.0),
        "ECOD_estimator": _SyntheticDetector(6.0),
    }


def _records() -> pd.DataFrame:
    # The fake baseline predicts log price 8.0, so 200.0 is a large negative
    # residual and 400.0 is a large positive one: both are flagged by the
    # synthetic detectors, which key on price_residual.
    return pd.DataFrame(
        {
            "id": ["1", "2"],
            "date_of_sale": [date(2020, 3, 1), date(2021, 7, 15)],
            "county": ["Dublin", "Cork"],
            "price_per_sq_m": [200.0, 400.0],
            "is_full_market_price": [True, True],
        }
    )


def _snapshot(tmp_path, records: pd.DataFrame):
    cleaned_file = tmp_path / "cleaned.parquet"
    records.to_parquet(cleaned_file, index=False)
    metadata_file = tmp_path / "model_metadata.json"
    write_model_metadata(
        metadata_file,
        "raw-hash",
        sha256_file(cleaned_file),
        len(records),
        {"KNN": 0.5, "LOF": 0.5, "Isolation Forest": 0.5, "ECOD": 0.5},
    )
    rules_file = tmp_path / "rules.md"
    rules_file.write_text(RULES_TEXT, encoding="utf-8")
    return cleaned_file, metadata_file, rules_file


# ---------------------------------------------------------------------------
# PropertyRecordInput
# ---------------------------------------------------------------------------


def test_property_record_input_accepts_cleaned_and_raw_field_names():
    cleaned = PropertyRecordInput(
        id="7",
        date_of_sale="2020-03-01",
        county="Dublin",
        price_per_sq_m=2500.0,
        is_full_market_price=False,
    )
    raw = PropertyRecordInput.model_validate(
        {
            "id": "7",
            "Date of Sale (dd/mm/yyyy)": "01/03/2020",
            "County": "Dublin",
            "Price (€)": "€250,000",
            "Property Size Description": "100 sq metres",
            "VAT Exclusive": "No",
            "Not Full Market Price": "Yes",
        }
    )

    assert cleaned.county == raw.county == "Dublin"
    assert cleaned.date_of_sale == raw.date_of_sale == date(2020, 3, 1)
    assert cleaned.price_per_sq_m == raw.effective_price_per_sq_m == 2500.0
    assert cleaned.is_full_market_price is raw.is_full_market_price is False


def test_property_record_input_derives_price_per_sq_m_with_vat():
    record = PropertyRecordInput(price="220000", size_description="100 sq metres", vat_exclusive=True)

    assert record.effective_price_per_sq_m == pytest.approx(220000 * 1.135 / 100)


def test_property_record_input_maps_missing_markers_to_none():
    record = PropertyRecordInput.model_validate(
        {
            "county": None,
            "price_per_sq_m": pd.NA,
            "is_full_market_price": pd.NA,
            "date_of_sale": "   ",
        }
    )

    assert record.model_dump() == {
        "id": None,
        "date_of_sale": None,
        "county": None,
        "price_per_sq_m": None,
        "price": None,
        "size_description": None,
        "vat_exclusive": False,
        "is_full_market_price": None,
    }


def test_property_record_input_rejects_numeric_dates():
    # 0 and 1700006400 land exactly on midnight UTC, which Pydantic's lax mode
    # would otherwise accept as Unix timestamps.
    for value in [1, 1.0, 0, 1700006400, 1700006400.0, True, np.int64(5)]:
        with pytest.raises(ValidationError):
            PropertyRecordInput.model_validate({"date_of_sale": value})


@pytest.mark.parametrize("value", [float("nan"), np.float64("nan"), pd.NA, pd.NaT, None])
def test_property_record_input_keeps_missing_dates_missing(value):
    """A missing date is ``missing_field``, not a validation error about types."""
    record = PropertyRecordInput.model_validate({"date_of_sale": value, "county": "Dublin"})

    assert record.date_of_sale is None


def test_cleaned_flag_name_keeps_its_plain_meaning():
    """``is_full_market_price`` is never inverted, unlike the raw CSV column."""
    assert PropertyRecordInput.model_validate({"is_full_market_price": " Yes "}).is_full_market_price is True
    assert PropertyRecordInput.model_validate({"is_full_market_price": "  No "}).is_full_market_price is False
    assert PropertyRecordInput.model_validate({"is_full_market_price": True}).is_full_market_price is True


def test_raw_flag_name_is_inverted_for_booleans_and_text():
    assert PropertyRecordInput.model_validate({"Not Full Market Price": True}).is_full_market_price is False
    assert PropertyRecordInput.model_validate({"Not Full Market Price": False}).is_full_market_price is True
    assert PropertyRecordInput.model_validate({"Not Full Market Price": "Yes"}).is_full_market_price is False
    assert PropertyRecordInput.model_validate({"Not Full Market Price": " No "}).is_full_market_price is True


def test_cleaned_flag_name_wins_over_the_raw_column():
    assert (
        PropertyRecordInput.model_validate(
            {"is_full_market_price": False, "Not Full Market Price": "No"}
        ).is_full_market_price
        is False
    )


def test_unreadable_raw_flag_falls_back_to_full_market_price():
    assert PropertyRecordInput.model_validate({"Not Full Market Price": "maybe"}).is_full_market_price is None
    assert PropertyRecordInput.model_validate({"Not Full Market Price": ""}).is_full_market_price is None


def test_property_record_input_ignores_fields_the_detectors_do_not_read():
    record = PropertyRecordInput.model_validate({"county": "Cork", "address": "Main Street"})

    assert record.record_id == "input"
    assert "address" not in record.model_dump()


def test_as_feature_record_uses_source_names_and_drops_raw_aliases():
    record = PropertyRecordInput.model_validate(
        {
            "id": "5",
            "County": "Cork",
            "Price (€)": "€220,000",
            "Property Size Description": "100 sq metres",
            "Not Full Market Price": "No",
        }
    )

    feature_record = record.as_feature_record()

    assert feature_record["county"] == "Cork"
    assert feature_record["price_per_sq_m"] == pytest.approx(2200.0)
    assert feature_record["is_full_market_price"] is True
    assert feature_record["id"] == "5"
    assert "County" not in feature_record
    assert "Price (€)" not in feature_record


def test_as_feature_record_reports_unsupplied_fields_as_none():
    assert PropertyRecordInput().as_feature_record() == {
        "id": None,
        "date_of_sale": None,
        "county": None,
        "price_per_sq_m": None,
        "is_full_market_price": True,
    }


# ---------------------------------------------------------------------------
# score_record
# ---------------------------------------------------------------------------


def test_score_record_matches_batch_scores_and_flags(tmp_path):
    artifacts = _fake_artifacts()
    records = _records()
    cleaned_file, metadata_file, rules_file = _snapshot(tmp_path, records)
    batch = score_features(build_features(records.copy(), artifacts), artifacts)

    for position, row in records.iterrows():
        result = score_record(
            row,
            cleaned_file=cleaned_file,
            metadata_file=metadata_file,
            rules_file=rules_file,
            artifacts=artifacts,
        )

        assert result["status"] == "scored"
        assert result["flags"] == {name: bool(batch.iloc[position][f"{name}_flag"]) for name in result["flags"]}
        assert result["models_flagging"] == int(batch.iloc[position]["models_flagging"])
        for name, value in result["scores"].items():
            assert value == pytest.approx(float(batch.iloc[position][f"{name}_score"]))


def test_score_record_flags_and_renders_explanation_for_flagged_record(tmp_path):
    artifacts = _fake_artifacts()
    records = _records()
    cleaned_file, metadata_file, rules_file = _snapshot(tmp_path, records)

    result = score_record(
        records.iloc[0],
        cleaned_file=cleaned_file,
        metadata_file=metadata_file,
        rules_file=rules_file,
        artifacts=artifacts,
    )

    assert result["status"] == "scored"
    assert result["record_id"] == "1"
    assert result["models_flagging"] == 2
    assert result["flags"] == {"KNN": True, "LOF": True, "Isolation Forest": False, "ECOD": False}
    assert result["snapshot_sha256"] == hashlib.sha256(cleaned_file.read_bytes()).hexdigest()
    assert result["fields"] == {
        "date_of_sale": "2020-03-01",
        "county": "Dublin",
        "price_per_sq_m": 200.0,
        "is_full_market_price": True,
    }
    explanation = result["explanation"]
    assert explanation["status"] == "ok"
    assert "flagged by 2 of 4" in explanation["explanation"]
    assert explanation["evidence"]["rule_ids"] == ["ANOMALY-REVIEW-001"]


def test_score_record_has_no_explanation_when_unflagged(tmp_path):
    artifacts = _fake_artifacts()
    records = _records()
    cleaned_file, metadata_file, rules_file = _snapshot(tmp_path, records)

    result = score_record(
        records.iloc[1],
        cleaned_file=cleaned_file,
        metadata_file=metadata_file,
        rules_file=rules_file,
        artifacts=artifacts,
    )

    assert result["status"] == "scored"
    assert result["models_flagging"] == 0
    assert result["explanation"] is None


@pytest.mark.parametrize(
    ("overrides", "reason_code"),
    [
        ({"county": None}, "missing_field"),
        ({"date_of_sale": None}, "missing_field"),
        ({"county": "   "}, "missing_field"),
        ({"county": "Galway"}, "unknown_county"),
        ({"price_per_sq_m": 0.0}, "invalid_price"),
        ({"price_per_sq_m": -5.0}, "invalid_price"),
        ({"price_per_sq_m": float("nan")}, "missing_field"),
        ({"price_per_sq_m": float("inf")}, "invalid_price"),
        ({"date_of_sale": "31/31/2020"}, "invalid_date"),
    ],
)
def test_score_record_returns_unscorable_with_reason(tmp_path, overrides, reason_code):
    artifacts = _fake_artifacts()
    records = _records()
    cleaned_file, metadata_file, rules_file = _snapshot(tmp_path, records)
    row = records.iloc[0].to_dict()
    row.update(overrides)

    result = score_record(
        row,
        cleaned_file=cleaned_file,
        metadata_file=metadata_file,
        rules_file=rules_file,
        artifacts=artifacts,
    )

    assert result["status"] == "unscorable"
    assert result["reason_code"] == reason_code
    assert result["record_id"] == "1"
    assert result["reason"]


def test_score_record_rejects_invalid_input_without_raising(tmp_path):
    artifacts = _fake_artifacts()
    cleaned_file, metadata_file, rules_file = _snapshot(tmp_path, _records())

    mapping_result = score_record(
        {"county": 123},
        cleaned_file=cleaned_file,
        metadata_file=metadata_file,
        rules_file=rules_file,
        artifacts=artifacts,
    )
    scalar_result = score_record(
        "not a record",
        cleaned_file=cleaned_file,
        metadata_file=metadata_file,
        rules_file=rules_file,
        artifacts=artifacts,
    )

    assert mapping_result["status"] == "unscorable"
    assert mapping_result["reason_code"] == "invalid_input"
    assert mapping_result["record_id"] == "input"
    assert "county:" in mapping_result["reason"]
    assert scalar_result["reason_code"] == "invalid_input"
    assert "expected a mapping" in scalar_result["reason"]


@pytest.mark.parametrize("contents", [b"", b"\x80\x04 truncated", b"not a pickle at all"])
def test_score_record_survives_a_corrupt_model_file(tmp_path, contents):
    cleaned_file, metadata_file, rules_file = _snapshot(tmp_path, _records())
    broken = tmp_path / "models.joblib"
    broken.write_bytes(contents)

    result = score_record(
        _records().iloc[0],
        models_file=broken,
        cleaned_file=cleaned_file,
        metadata_file=metadata_file,
        rules_file=rules_file,
    )

    assert result["status"] == "insufficient_evidence"
    assert result["reason"].startswith("models_unavailable:")


def test_score_record_survives_an_unreadable_rules_file(tmp_path):
    artifacts = _fake_artifacts()
    cleaned_file, metadata_file, _ = _snapshot(tmp_path, _records())
    rules_file = tmp_path / "rules.md"
    rules_file.write_bytes(b"\xff\xfe not valid utf-8")

    result = score_record(
        _records().iloc[0],
        cleaned_file=cleaned_file,
        metadata_file=metadata_file,
        rules_file=rules_file,
        artifacts=artifacts,
    )

    assert result["status"] == "insufficient_evidence"
    assert result["reason"].startswith("rules_unavailable:")


def test_get_record_features_reuses_an_already_validated_model(tmp_path):
    artifacts = _fake_artifacts()
    record = PropertyRecordInput(date_of_sale="01/03/2020", county="Dublin", price_per_sq_m=200.0)

    from_model = get_record_features(record, artifacts)
    from_dict = get_record_features(
        {"date_of_sale": "01/03/2020", "county": "Dublin", "price_per_sq_m": 200.0}, artifacts
    )

    assert from_model["status"] == from_dict["status"] == "ok"
    pd.testing.assert_frame_equal(from_model["features"], from_dict["features"])


def test_score_record_returns_insufficient_evidence_on_snapshot_mismatch(tmp_path):
    artifacts = _fake_artifacts()
    records = _records()
    cleaned_file, metadata_file, rules_file = _snapshot(tmp_path, records)
    other_file = tmp_path / "other.parquet"
    records.assign(county=["Cork", "Dublin"]).to_parquet(other_file, index=False)
    result = score_record(
        records.iloc[0],
        cleaned_file=other_file,
        metadata_file=metadata_file,
        rules_file=rules_file,
        artifacts=artifacts,
    )

    assert result["status"] == "insufficient_evidence"
    assert result["reason"].startswith("snapshot_mismatch:")


def test_score_record_accepts_iso_and_dayfirst_date_formats(tmp_path):
    artifacts = _fake_artifacts()
    records = _records()
    cleaned_file, metadata_file, rules_file = _snapshot(tmp_path, records)

    iso = score_record(
        {"id": "9", "date_of_sale": "2020-03-01", "county": "Dublin", "price_per_sq_m": 200.0},
        cleaned_file=cleaned_file,
        metadata_file=metadata_file,
        rules_file=rules_file,
        artifacts=artifacts,
    )
    dayfirst = score_record(
        PropertyRecordInput(date_of_sale="01/03/2020", county="Dublin", price_per_sq_m=200.0),
        cleaned_file=cleaned_file,
        metadata_file=metadata_file,
        rules_file=rules_file,
        artifacts=artifacts,
    )

    assert iso["status"] == dayfirst["status"] == "scored"
    assert iso["fields"]["date_of_sale"] == dayfirst["fields"]["date_of_sale"] == "2020-03-01"
    assert iso["scores"] == dayfirst["scores"]


def test_score_record_accepts_raw_and_cleaned_input(tmp_path):
    artifacts = _fake_artifacts()
    records = _records()
    cleaned_file, metadata_file, rules_file = _snapshot(tmp_path, records)

    cleaned_result = score_record(
        records.iloc[0],
        cleaned_file=cleaned_file,
        metadata_file=metadata_file,
        rules_file=rules_file,
        artifacts=artifacts,
    )
    raw_result = score_record(
        {
            "id": "1",
            "Date of Sale (dd/mm/yyyy)": "01/03/2020",
            "County": "Dublin",
            "Price (€)": "€20,000",
            "Property Size Description": "100 sq metres",
            "VAT Exclusive": "No",
            "Not Full Market Price": "No",
        },
        cleaned_file=cleaned_file,
        metadata_file=metadata_file,
        rules_file=rules_file,
        artifacts=artifacts,
    )

    assert raw_result["status"] == "scored"
    assert raw_result["flags"] == cleaned_result["flags"]
    assert raw_result["models_flagging"] == cleaned_result["models_flagging"]
    assert raw_result["scores"] == pytest.approx(cleaned_result["scores"])


def test_score_record_explains_record_whose_market_price_was_defaulted(tmp_path):
    artifacts = _fake_artifacts()
    cleaned_file, metadata_file, rules_file = _snapshot(tmp_path, _records())

    result = score_record(
        {"id": "1", "date_of_sale": "2020-03-01", "county": "Dublin", "price_per_sq_m": 200.0},
        cleaned_file=cleaned_file,
        metadata_file=metadata_file,
        rules_file=rules_file,
        artifacts=artifacts,
    )

    assert result["models_flagging"] == 2
    assert result["fields"]["is_full_market_price"] is True
    assert result["explanation"]["status"] == "ok"


def test_score_record_returns_insufficient_evidence_when_models_missing(tmp_path):
    records = _records()
    cleaned_file, metadata_file, rules_file = _snapshot(tmp_path, records)

    result = score_record(
        records.iloc[0],
        models_file=tmp_path / "missing" / "models.joblib",
        cleaned_file=cleaned_file,
        metadata_file=metadata_file,
        rules_file=rules_file,
    )

    assert result["status"] == "insufficient_evidence"
    assert result["reason"].startswith("models_unavailable:")


def test_score_record_loads_artifacts_from_models_file(tmp_path):
    artifacts = _fake_artifacts(counties=("Dublin",))
    joblib.dump(artifacts, tmp_path / "models.joblib")
    records = _records().iloc[[0]]
    cleaned_file, metadata_file, rules_file = _snapshot(tmp_path, records)

    result = score_record(
        {"id": "1", "date_of_sale": "2020-03-01", "county": "Dublin", "price_per_sq_m": 200.0},
        models_file=tmp_path / "models.joblib",
        cleaned_file=cleaned_file,
        metadata_file=metadata_file,
        rules_file=rules_file,
    )

    assert result["status"] == "scored"
    assert set(result["flags"]) == {"KNN", "LOF", "Isolation Forest", "ECOD"}


def test_score_record_uses_project_default_paths():
    assert scoring.default_cleaned_records_file.name == "cleaned_properties.parquet"
    assert scoring.DEFAULT_MODEL_METADATA_FILE.name == "model_metadata.json"
    assert scoring.DEFAULT_RULES_FILE.name == "anomaly_rules.md"


def test_scored_result_keeps_audit_fields_and_policy_wording(tmp_path):
    artifacts = _fake_artifacts()
    records = _records()
    cleaned_file, metadata_file, rules_file = _snapshot(tmp_path, records)

    result = score_record(
        records.iloc[0],
        cleaned_file=cleaned_file,
        metadata_file=metadata_file,
        rules_file=rules_file,
        artifacts=artifacts,
    )

    assert set(result["scores"]) == {"KNN", "LOF", "Isolation Forest", "ECOD"}
    assert set(result["thresholds"]) == {"KNN", "LOF", "Isolation Forest", "ECOD"}
    assert set(result["flags"]) == {"KNN", "LOF", "Isolation Forest", "ECOD"}
    assert result["snapshot_sha256"]
    assert result["explanation"]["evidence"]["rule_ids"] == ["ANOMALY-REVIEW-001"]

    serialized = json.dumps(result, default=str).lower()
    assert "fair_price" not in serialized
    assert "fair price" not in serialized
    assert "fair_market_value" not in serialized
    assert "not a property valuation" in result["reference_context"]["policy_note"].lower()
    # "valuation" may only appear inside the negated policy wording.
    assert serialized.count("valuation") == serialized.count("not a property valuation") + serialized.count(
        "bad valuation"
    )


def test_reference_context_reports_direction_and_multiple(tmp_path):
    artifacts = _fake_artifacts()
    records = _records()
    cleaned_file, metadata_file, rules_file = _snapshot(tmp_path, records)

    result = score_record(
        records.iloc[0],
        cleaned_file=cleaned_file,
        metadata_file=metadata_file,
        rules_file=rules_file,
        artifacts=artifacts,
    )

    context = result["reference_context"]
    typical = context["typical_reference_price_per_sq_m"]
    assert typical == pytest.approx(float(np.exp(8.0)))
    assert context["direction"] == "below_typical"
    assert context["percent_diff_from_typical"] == pytest.approx((200.0 - typical) / typical * 100)
    assert context["multiple_of_typical"] == pytest.approx(200.0 / typical)
    assert context["training_year_range"] == [2010, 2024]
    assert context["reference_year_used"] == 2020
    assert context["year_clamped"] is False
    assert result["review_summary"]["checks_flagged"] == result["models_flagging"]
    assert result["review_summary"]["checks_total"] == 4
    assert result["review_summary"]["agreement_band"] == "moderate"
    assert result["review_summary"]["missing_property_factors"] == [
        "exact floor area",
        "bedrooms",
        "property condition",
        "BER rating",
        "street-level location",
    ]


def test_reference_context_flags_clamped_future_year(tmp_path):
    artifacts = _fake_artifacts()
    records = _records()
    cleaned_file, metadata_file, rules_file = _snapshot(tmp_path, records)

    result = score_record(
        {"id": "1", "date_of_sale": "01/06/2030", "county": "Dublin", "price_per_sq_m": 200.0},
        cleaned_file=cleaned_file,
        metadata_file=metadata_file,
        rules_file=rules_file,
        artifacts=artifacts,
    )

    assert result["status"] == "scored"
    assert result["reference_context"]["year_clamped"] is True
    assert result["reference_context"]["reference_year_used"] == 2024
    assert result["review_summary"]["year_clamped"] is True
    assert result["fields"]["date_of_sale"] == "2030-06-01"


def test_reference_context_records_price_derivation_caveats(tmp_path):
    artifacts = _fake_artifacts()
    records = _records()
    cleaned_file, metadata_file, rules_file = _snapshot(tmp_path, records)

    result = score_record(
        {
            "id": "1",
            "date_of_sale": "01/06/2020",
            "county": "Dublin",
            "price": "220000",
            "size_description": "greater than or equal to 38 sq metres and less than 125 sq metres",
            "vat_exclusive": True,
        },
        cleaned_file=cleaned_file,
        metadata_file=metadata_file,
        rules_file=rules_file,
        artifacts=artifacts,
    )

    caveats = result["review_summary"]["price_derivation_caveats"]
    assert any("VAT adjustment applied" in caveat for caveat in caveats)
    assert any("size bracket" in caveat for caveat in caveats)
