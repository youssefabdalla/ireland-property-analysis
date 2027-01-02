import json
from datetime import date
from decimal import Decimal
from io import BytesIO
from unittest.mock import Mock
from zipfile import ZipFile

import pandas as pd
from typer.main import get_command
from typer.testing import CliRunner

from ireland_property_analysis.cli import check_property, clean_data, detect_anomaly, download_raw_data, run_pipeline
from ireland_property_analysis.exceptions import PropertyRawDataValidationError
from ireland_property_analysis.schema import (
    CleanedPropertyListing,
    IngestionRunReport,
)


def test_clean_properties_command_processes_once_and_writes_reports(tmp_path, monkeypatch):
    input_file = tmp_path / "input.csv"
    input_file.write_text("source\nfirst\nsecond\n")
    output_file = tmp_path / "out" / "cleaned.parquet"
    record = CleanedPropertyListing(
        id="2",
        date_of_sale=date(2020, 1, 1),
        county="Dublin",
        price=Decimal(100),
        price_per_sq_m=Decimal(2),
    )
    report = IngestionRunReport(
        total_records=2,
        successful_records=1,
        failed_records=1,
        errors={"3": PropertyRawDataValidationError("invalid row")},
    )

    def process_records(_input_file):
        return report, [record]

    process_mock = Mock(side_effect=process_records)
    monkeypatch.setattr(clean_data, "clean_properties_data", process_mock)

    result = CliRunner().invoke(
        clean_data.app,
        ["--input-file", str(input_file), "--output-file", str(output_file)],
    )

    assert result.exit_code == 0, result.exception
    process_mock.assert_called_once()
    assert "Cleaned 1 property listings." in result.output
    assert output_file.exists()
    assert pd.read_parquet(output_file).loc[0, "county"] == "Dublin"
    assert pd.read_csv(output_file.with_suffix(".report.csv")).columns.tolist() == [
        "total_records",
        "successful_records",
        "failed_records",
    ]
    errors = pd.read_csv(output_file.with_suffix(".errors.csv"))
    assert errors.columns.tolist() == ["row_number", "error"]
    assert errors.to_dict("records") == [{"row_number": 3, "error": "invalid row"}]


def test_downloaded_csv_can_be_cleaned(tmp_path, monkeypatch):
    csv_content = (
        "Date of Sale (dd/mm/yyyy),Address,County,Eircode,Price (Ć),"
        "Not Full Market Price,VAT Exclusive,Description of Property,Property Size Description\n"
        "01/01/2010,Main Street,Dublin,,Ć250000,No,No,"
        "Second-Hand Dwelling house /Apartment,100 sq metres\n"
    ).encode("cp775")
    archive_contents = BytesIO()
    with ZipFile(archive_contents, "w") as archive:
        archive.writestr("PPR-ALL.csv", csv_content)

    response = Mock()
    response.iter_content.return_value = [archive_contents.getvalue()]
    monkeypatch.setattr(download_raw_data.requests, "get", Mock(return_value=response))

    raw_csv = tmp_path / "data" / "raw_property_data.csv"
    download_result = CliRunner().invoke(
        download_raw_data.app,
        ["--file", str(raw_csv), "--url", "https://example.test/raw.zip"],
    )
    assert download_result.exit_code == 0, download_result.exception

    output_file = tmp_path / "cleaned.parquet"
    clean_result = CliRunner().invoke(
        clean_data.app,
        ["--input-file", str(raw_csv), "--output-file", str(output_file)],
    )

    assert clean_result.exit_code == 0, clean_result.exception
    assert pd.read_parquet(output_file).loc[0, "county"] == "Dublin"


def test_clean_properties_options_default_to_raw_and_clean_folders():
    command = get_command(clean_data.app)
    defaults = {parameter.name: parameter.default for parameter in command.params}
    project_root = clean_data.find_project_root()

    assert defaults["input_file"] == str(project_root / "data" / "raw" / "raw_property_data.csv")
    assert defaults["output_file"] == str(project_root / "data" / "cleaned" / "cleaned_properties.parquet")


def test_scoring_commands_default_to_parquet_output():
    for app in (detect_anomaly.app, run_pipeline.app):
        command = get_command(app)
        defaults = {parameter.name: parameter.default for parameter in command.params}
        output_file = defaults["output_file"]

        assert isinstance(output_file, str) and output_file.endswith("scored_properties.parquet")


def _scored_result(**overrides: object) -> dict[str, object]:
    result: dict[str, object] = {
        "status": "scored",
        "record_id": "43882",
        "snapshot_sha256": "abc123",
        "fields": {
            "date_of_sale": "2012-04-03",
            "county": "Donegal",
            "price_per_sq_m": 83.2948,
            "is_full_market_price": False,
        },
        "scores": {"KNN": 2.5, "LOF": 1.25, "Isolation Forest": -0.5, "ECOD": 20.0},
        "thresholds": {"KNN": 0.32, "LOF": 1.35, "Isolation Forest": 0.0, "ECOD": 15.08},
        "flags": {"KNN": True, "LOF": False, "Isolation Forest": False, "ECOD": True},
        "models_flagging": 2,
        "reference_context": {
            "typical_reference_price_per_sq_m": 2500.0,
            "unflagged_price_range_per_sq_m": [900.0, 6000.0],
            "direction": "below_typical",
            "percent_diff_from_typical": -96.7,
            "multiple_of_typical": 0.03,
            "reference_year_used": 2012,
            "year_clamped": False,
            "training_year_range": [2010, 2024],
            "cohort_label": "Donegal 2012",
            "cohort_sample_size": 120,
            "cohort_median_price_per_sq_m": 2400.0,
            "cohort_p10_price_per_sq_m": 1200.0,
            "cohort_p90_price_per_sq_m": 4200.0,
            "cohort_price_percentile": 1.0,
            "policy_note": "Model reference values relative to the cleaned PPR snapshot, not a property valuation.",
        },
        "review_summary": {
            "checks_flagged": 2,
            "checks_total": 4,
            "agreement_band": "moderate",
            "year_clamped": False,
            "reference_year_used": 2012,
            "training_year_range": [2010, 2024],
            "not_full_market_price": True,
            "price_derivation_caveats": [],
            "missing_property_factors": ["exact floor area"],
        },
        "explanation": {
            "status": "ok",
            "record_id": "43882",
            "explanation": "Record 43882 was flagged by 2 of 4 anomaly detectors.",
            "evidence": {
                "snapshot_sha256": "abc123",
                "fields": {},
                "detector_flags": {},
                "rule_ids": ["ANOMALY-REVIEW-001"],
            },
        },
    }
    result.update(overrides)
    return result


def test_check_property_prints_human_summary_and_exits_zero_when_flagged(tmp_path, monkeypatch):
    input_file = tmp_path / "record.json"
    input_file.write_text('{"id": "43882", "county": "Donegal"}', encoding="utf-8")
    score_mock = Mock(return_value=_scored_result())
    monkeypatch.setattr(check_property, "score_record", score_mock)

    result = CliRunner().invoke(check_property.app, ["--input-json", str(input_file)])

    assert result.exit_code == 0, result.exception
    assert "Status: scored (record 43882, 2 of 4 detectors flagged)" in result.output
    assert "county: Donegal" in result.output
    assert "KNN" in result.output and "yes" in result.output
    assert "LOF" in result.output and "no" in result.output
    assert "Threshold" in result.output
    assert "Reference context (model baseline, not a valuation):" in result.output
    assert "typical_reference_price_per_sq_m: €2,500.00" in result.output
    assert "unflagged_price_range_per_sq_m: €900.00 – €6,000.00 (0 of 4 checks flagged)" in result.output
    assert "comparable PPR cohort: Donegal 2012 (n=120)" in result.output
    assert "Record 43882 was flagged by 2 of 4 anomaly detectors." in result.output
    score_mock.assert_called_once()
    assert score_mock.call_args.args[0] == {"id": "43882", "county": "Donegal"}


def test_check_property_json_output_prints_full_result(tmp_path, monkeypatch):
    input_file = tmp_path / "record.json"
    input_file.write_text('{"id": "43882"}', encoding="utf-8")
    monkeypatch.setattr(check_property, "score_record", Mock(return_value=_scored_result()))

    result = CliRunner().invoke(check_property.app, ["--input-json", str(input_file), "--json"])

    assert result.exit_code == 0, result.exception
    assert json.loads(result.output) == _scored_result()


def test_check_property_passes_through_file_options(tmp_path, monkeypatch):
    input_file = tmp_path / "record.json"
    input_file.write_text('{"id": "43882"}', encoding="utf-8")
    score_mock = Mock(return_value=_scored_result())
    monkeypatch.setattr(check_property, "score_record", score_mock)

    result = CliRunner().invoke(
        check_property.app,
        [
            "--input-json",
            str(input_file),
            "--models-file",
            "custom.joblib",
            "--metadata-file",
            "custom_metadata.json",
            "--cleaned-file",
            "custom.parquet",
        ],
    )

    assert result.exit_code == 0, result.exception
    assert score_mock.call_args.kwargs == {
        "models_file": "custom.joblib",
        "metadata_file": "custom_metadata.json",
        "cleaned_file": "custom.parquet",
    }


def test_check_property_exits_one_for_unscorable_and_insufficient_evidence(tmp_path, monkeypatch):
    input_file = tmp_path / "record.json"
    input_file.write_text('{"county": "Atlantis"}', encoding="utf-8")
    results = [
        {
            "status": "unscorable",
            "record_id": "input",
            "reason_code": "unknown_county",
            "reason": "unknown_county: Atlantis",
        },
        {
            "status": "insufficient_evidence",
            "record_id": "input",
            "reason": "snapshot_unavailable: missing metadata",
        },
    ]

    for expected in results:
        monkeypatch.setattr(check_property, "score_record", Mock(return_value=expected))
        result = CliRunner().invoke(check_property.app, ["--input-json", str(input_file)])

        assert result.exit_code == 1
        assert f"Status: {expected['status']} (record input)" in result.output
        assert f"Reason: {expected['reason']}" in result.output


def test_check_property_reports_file_level_errors_as_usage_errors(tmp_path):
    missing = tmp_path / "missing.json"
    invalid = tmp_path / "invalid.json"
    invalid.write_text("{not json", encoding="utf-8")
    array = tmp_path / "array.json"
    array.write_text("[1, 2]", encoding="utf-8")

    for path, expected in [
        (missing, "Input JSON file not found"),
        (invalid, "Invalid JSON"),
        (array, "must contain a single JSON object, got array"),
    ]:
        result = CliRunner().invoke(check_property.app, ["--input-json", str(path)])

        assert result.exit_code == 2
        assert expected in result.output


def test_check_property_requires_input_json():
    result = CliRunner().invoke(check_property.app, [])

    assert result.exit_code == 2
    assert "--input-json" in result.output


def test_check_property_json_output_exposes_reference_context(tmp_path, monkeypatch):
    input_file = tmp_path / "record.json"
    input_file.write_text('{"id": "43882"}', encoding="utf-8")
    monkeypatch.setattr(check_property, "score_record", Mock(return_value=_scored_result()))

    result = CliRunner().invoke(check_property.app, ["--input-json", str(input_file), "--json"])

    assert result.exit_code == 0, result.exception
    payload = json.loads(result.output)
    assert payload["thresholds"]["LOF"] == 1.35
    assert payload["reference_context"]["typical_reference_price_per_sq_m"] == 2500.0
    assert payload["reference_context"]["unflagged_price_range_per_sq_m"] == [900.0, 6000.0]
    assert payload["review_summary"]["agreement_band"] == "moderate"


def test_check_property_notes_clamped_year_in_human_output(tmp_path, monkeypatch):
    input_file = tmp_path / "record.json"
    input_file.write_text('{"id": "43882"}', encoding="utf-8")
    result_payload = _scored_result()
    result_payload["reference_context"] = {
        **result_payload["reference_context"],
        "year_clamped": True,
        "reference_year_used": 2024,
    }
    monkeypatch.setattr(check_property, "score_record", Mock(return_value=result_payload))

    result = CliRunner().invoke(check_property.app, ["--input-json", str(input_file)])

    assert result.exit_code == 0, result.exception
    assert "reference_year_used: 2024" in result.output
    assert "clamped" in result.output
