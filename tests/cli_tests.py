from datetime import date
from decimal import Decimal
from unittest.mock import Mock

import pandas as pd
from typer.testing import CliRunner

from ireland_property_analysis.cli import clean_properties_cli
from ireland_property_analysis.exceptions import PropertyRawDataValidationError
from ireland_property_analysis.schema import (
    CleanedPropertyListing,
    IngestionRunReport,
)


def test_clean_properties_command_processes_once_and_writes_reports(
    tmp_path, monkeypatch
):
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
    monkeypatch.setattr(clean_properties_cli, "clean_properties_data", process_mock)

    result = CliRunner().invoke(
        clean_properties_cli.app, [str(input_file), str(output_file)]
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
