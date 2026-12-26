import csv
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import typer

from ireland_property_analysis.clean_properties import clean_properties_data
from ireland_property_analysis.schema import IngestionRunReport
from ireland_property_analysis.utils import find_project_root

app = typer.Typer()


def _write_report_csvs(report: IngestionRunReport, output_file: Path) -> None:
    with output_file.with_suffix(".report.csv").open("w", encoding="utf-8", newline="") as totals_file:
        totals_writer = csv.writer(totals_file)
        totals_writer.writerow(["total_records", "successful_records", "failed_records"])
        totals_writer.writerow(
            [
                report.total_records,
                report.successful_records,
                report.failed_records,
            ]
        )

    with output_file.with_suffix(".errors.csv").open("w", encoding="utf-8", newline="") as errors_file:
        errors_writer = csv.writer(errors_file)
        errors_writer.writerow(["row_number", "error"])
        for row_number, error in report.errors.items():
            errors_writer.writerow([row_number, str(error)])


@app.command()
def clean_properties(
    input_file: str = typer.Option(
        help="Path to the input CSV file containing property data.",
        default=f"{find_project_root()}/data/raw/raw_property_data.csv",
    ),
    output_file: str = typer.Option(
        help="Path to the output Parquet file for cleaned property data.",
        default=f"{find_project_root()}/data/cleaned/cleaned_properties.parquet",
    ),
) -> None:
    """
    Clean the property data from the input CSV file.
    """
    output_path = Path(output_file)
    output_dir = output_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    report, cleaned_records = clean_properties_data(input_file)
    cleaned_records_df = pd.DataFrame([asdict(record) for record in cleaned_records])
    cleaned_records_df.to_parquet(output_path, index=False)
    _write_report_csvs(report, output_path)

    typer.echo(f"Cleaned {len(cleaned_records)} property listings.")
    typer.echo(
        f"Ingestion totals: {report.total_records} total, "
        f"{report.successful_records} successful, "
        f"{report.failed_records} failed."
    )


if __name__ == "__main__":
    app()
