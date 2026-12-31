from datetime import date
from decimal import Decimal
from io import BytesIO
from unittest.mock import Mock
from zipfile import ZipFile

import pandas as pd
from typer.main import get_command
from typer.testing import CliRunner

from ireland_property_analysis.cli import clean_data, detect_anomaly, download_raw_data, run_pipeline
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
