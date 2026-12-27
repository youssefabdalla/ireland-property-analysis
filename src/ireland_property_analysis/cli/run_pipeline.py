from pathlib import Path

import typer

from ireland_property_analysis.anomaly.features import default_cleaned_records_file
from ireland_property_analysis.anomaly.metadata import (
    DEFAULT_MODEL_METADATA_FILE,
    load_model_metadata,
    sha256_file,
    update_source_metadata,
)
from ireland_property_analysis.anomaly.training import DEFAULT_MODEL_FILE, train_model_artifacts
from ireland_property_analysis.cli.clean_data import clean_properties
from ireland_property_analysis.cli.detect_anomaly import DEFAULT_SCORED_FILE, detect_anomaly
from ireland_property_analysis.cli.download_raw_data import (
    DEFAULT_DOWNLOAD_URL,
    DEFAULT_RAW_FILE,
    download_raw_data,
)

app = typer.Typer()


@app.command()
def run_pipeline(
    raw_file: str = typer.Option(
        help="Path for the downloaded PPR CSV.",
        default=str(DEFAULT_RAW_FILE),
    ),
    cleaned_file: str = typer.Option(
        help="Path for the cleaned property Parquet file.",
        default=str(default_cleaned_records_file),
    ),
    output_file: str = typer.Option(
        help="Path for the scored JSON output.",
        default=str(DEFAULT_SCORED_FILE),
    ),
    models_file: str = typer.Option(
        help="Path for the fitted model artifact.",
        default=str(DEFAULT_MODEL_FILE),
    ),
    metadata_file: str = typer.Option(
        help="Path for source hashes and model thresholds.",
        default=str(DEFAULT_MODEL_METADATA_FILE),
    ),
    url: str = typer.Option(
        help="URL of the raw PPR data.",
        default=DEFAULT_DOWNLOAD_URL,
    ),
    is_zip: bool = typer.Option(
        True,
        "--is-zip/--no-is-zip",
        help="Extract the downloaded ZIP archive before saving the CSV.",
    ),
    force_retrain: bool = typer.Option(
        False,
        "--force-retrain",
        help="Retrain and replace model artifacts even when the cleaned data is unchanged.",
    ),
) -> None:
    download_raw_data(raw_file, url, is_zip)
    clean_properties(raw_file, cleaned_file)

    raw_sha256 = sha256_file(raw_file)
    cleaned_sha256 = sha256_file(cleaned_file)
    models_path = Path(models_file)
    metadata_path = Path(metadata_file)

    if force_retrain or not models_path.is_file() or not metadata_path.is_file():
        train_model_artifacts(cleaned_file, models_file, raw_file, metadata_file)
    else:
        try:
            metadata = load_model_metadata(metadata_path)
        except (OSError, ValueError) as error:
            raise typer.BadParameter(
                f"Could not verify model metadata ({error}); rerun with --force-retrain."
            ) from error

        model_metadata = metadata.get("model")
        trained_on_hash = model_metadata.get("trained_on_cleaned_sha256") if isinstance(model_metadata, dict) else None
        if not isinstance(trained_on_hash, str):
            raise typer.BadParameter(
                f"Could not verify the model's training hash in {metadata_path}; rerun with --force-retrain."
            )
        if trained_on_hash != cleaned_sha256:
            raise typer.BadParameter(
                "The cleaned-data hash differs from the model's training snapshot "
                f"({trained_on_hash} != {cleaned_sha256}); rerun with --force-retrain."
            )
        update_source_metadata(metadata_path, raw_sha256, cleaned_sha256)

    detect_anomaly(cleaned_file, output_file, models_file)
    typer.echo("Property analysis pipeline completed.")


if __name__ == "__main__":
    app()
