import typer

from ireland_property_analysis.anomaly.features import default_cleaned_records_file
from ireland_property_analysis.anomaly.metadata import DEFAULT_MODEL_METADATA_FILE
from ireland_property_analysis.anomaly.training import DEFAULT_MODEL_FILE, train_model_artifacts

app = typer.Typer()


@app.command()
def train_anomaly_models(
    file: str = typer.Option(
        help="Path to the cleaned property Parquet file used to fit the models.",
        default=str(default_cleaned_records_file),
    ),
    models_file: str = typer.Option(
        help="Path to write the fitted preprocessing objects and detectors.",
        default=str(DEFAULT_MODEL_FILE),
    ),
    raw_file: str | None = typer.Option(
        help="Optional raw CSV path to include in the model metadata.",
        default=None,
    ),
    metadata_file: str = typer.Option(
        help="Path to write the source hashes and fitted thresholds.",
        default=str(DEFAULT_MODEL_METADATA_FILE),
    ),
) -> None:
    artifacts = train_model_artifacts(file, models_file, raw_file, metadata_file)
    fitted_records = len(artifacts["KNN_estimator"].decision_scores_)
    typer.echo(f"Fitted anomaly detectors on {fitted_records} property listings.")
    typer.echo(f"Wrote model artifacts to {models_file}.")


if __name__ == "__main__":
    app()
