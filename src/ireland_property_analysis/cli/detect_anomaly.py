from pathlib import Path

import pandas as pd
import typer

from ireland_property_analysis.anomaly.explanations import (
    flatten_explanation,
    render_scored_explanations,
)
from ireland_property_analysis.anomaly.features import PROJECT_ROOT, get_features
from ireland_property_analysis.anomaly.metadata import (
    DEFAULT_MODEL_METADATA_FILE,
    CleanedSnapshotMismatchError,
    verify_cleaned_snapshot,
)
from ireland_property_analysis.anomaly.models import load_model_artifacts
from ireland_property_analysis.anomaly.scoring import score_features

app = typer.Typer()
DEFAULT_SCORED_FILE = PROJECT_ROOT / "data" / "scored" / "scored_properties.parquet"


@app.command()
def detect_anomaly(
    file: str = typer.Option(
        help="Path to the cleaned property Parquet file to analyze.",
        default=str(PROJECT_ROOT / "data" / "cleaned" / "cleaned_properties.parquet"),
    ),
    output_file: str = typer.Option(
        help="Path to the output Parquet file containing scores and anomaly flags.",
        default=str(DEFAULT_SCORED_FILE),
    ),
    models_file: str = typer.Option(
        help="Path to the joblib file containing the fitted models.",
        default=str(PROJECT_ROOT / "models" / "models.joblib"),
    ),
    metadata_file: str = typer.Option(
        help="Path to model metadata containing the cleaned snapshot training hash.",
        default=str(DEFAULT_MODEL_METADATA_FILE),
    ),
) -> None:
    try:
        snapshot_sha256 = verify_cleaned_snapshot(metadata_file, file)
    except CleanedSnapshotMismatchError as error:
        raise typer.BadParameter(f"{error}; rerun training or supply matching --file and --metadata-file.") from error
    except (OSError, ValueError) as error:
        raise typer.BadParameter(
            f"Could not verify model metadata ({error}); retrain or supply a valid --metadata-file."
        ) from error

    models_artifacts = load_model_artifacts(models_file)
    features = get_features(file, models_artifacts)
    source_records = pd.read_parquet(file)
    scored = source_records.loc[features.index].join(score_features(features, models_artifacts))
    scored["snapshot_sha256"] = snapshot_sha256
    explanations = render_scored_explanations(source_records, scored, snapshot_sha256)
    scored = scored.join(
        pd.DataFrame(
            [flatten_explanation(explanation) for explanation in explanations],
            index=scored.index,
            columns=["explanation_status", "explanation_text", "explanation_reason"],
        )
    )

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scored.to_parquet(output_path, index=False)
    typer.echo(f"Scored {len(scored)} property listings.")
    typer.echo(f"Wrote anomaly scores to {output_path}.")


if __name__ == "__main__":
    app()
