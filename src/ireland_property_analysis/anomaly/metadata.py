import hashlib
import json
from pathlib import Path

from ireland_property_analysis.anomaly.features import PROJECT_ROOT

DEFAULT_MODEL_METADATA_FILE = PROJECT_ROOT / "models" / "model_metadata.json"


class CleanedSnapshotMismatchError(ValueError):
    """Raised when the cleaned snapshot does not match the trained model snapshot."""


def sha256_file(file: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(file).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_model_metadata(
    metadata_file: str | Path,
    raw_sha256: str | None,
    cleaned_sha256: str,
    cleaned_rows: int,
    model_thresholds: dict[str, float],
    *,
    train_year_min: int | None = None,
    train_year_max: int | None = None,
    feature_schema_version: str | None = None,
) -> None:
    metadata: dict[str, object] = {
        "source": {
            "raw_sha256": raw_sha256,
            "cleaned_sha256": cleaned_sha256,
            "cleaned_rows": cleaned_rows,
        },
        "model_thresholds": model_thresholds,
    }
    if train_year_min is not None:
        metadata["train_year_min"] = train_year_min
    if train_year_max is not None:
        metadata["train_year_max"] = train_year_max
    if feature_schema_version is not None:
        metadata["feature_schema_version"] = feature_schema_version
    output_path = Path(metadata_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def load_model_metadata(metadata_file: str | Path) -> dict[str, object]:
    metadata = json.loads(Path(metadata_file).read_text(encoding="utf-8"))
    if (
        not isinstance(metadata, dict)
        or not isinstance(metadata.get("source"), dict)
        or not isinstance(metadata["source"].get("cleaned_sha256"), str)
        or not isinstance(metadata.get("model_thresholds"), dict)
    ):
        raise ValueError(f"Invalid model metadata file: {metadata_file}")
    return metadata


def verify_cleaned_snapshot(
    metadata_file: str | Path,
    cleaned_file: str | Path,
) -> str:
    """Verify that a cleaned snapshot matches the model's training snapshot."""
    metadata = load_model_metadata(metadata_file)
    cleaned_sha256 = sha256_file(cleaned_file)
    source = metadata["source"]
    if not isinstance(source, dict):
        raise ValueError(f"Invalid model metadata file: {metadata_file}")
    trained_on_hash = source["cleaned_sha256"]
    if trained_on_hash != cleaned_sha256:
        raise CleanedSnapshotMismatchError(
            f"The cleaned-data hash differs from the model's training snapshot ({cleaned_sha256} != {trained_on_hash})"
        )
    return cleaned_sha256


def update_source_metadata(
    metadata_file: str | Path,
    raw_sha256: str,
    cleaned_sha256: str,
) -> None:
    metadata = load_model_metadata(metadata_file)
    source = metadata["source"]
    if not isinstance(source, dict):
        raise ValueError(f"Invalid source metadata in {metadata_file}")
    source["raw_sha256"] = raw_sha256
    source["cleaned_sha256"] = cleaned_sha256
    metadata_path = Path(metadata_file)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
