import hashlib
import json
from pathlib import Path

from ireland_property_analysis.anomaly.features import PROJECT_ROOT

DEFAULT_MODEL_METADATA_FILE = PROJECT_ROOT / "models" / "model_metadata.json"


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
    training_rows: int,
    thresholds: dict[str, float],
) -> None:
    metadata = {
        "source": {
            "raw_sha256": raw_sha256,
            "cleaned_sha256": cleaned_sha256,
            "cleaned_rows": cleaned_rows,
        },
        "model": {
            "trained_on_cleaned_sha256": cleaned_sha256,
            "training_rows": training_rows,
            "thresholds": thresholds,
        },
    }
    output_path = Path(metadata_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def load_model_metadata(metadata_file: str | Path) -> dict[str, object]:
    metadata = json.loads(Path(metadata_file).read_text(encoding="utf-8"))
    if (
        not isinstance(metadata, dict)
        or not isinstance(metadata.get("source"), dict)
        or not isinstance(metadata.get("model"), dict)
        or not isinstance(metadata["model"].get("trained_on_cleaned_sha256"), str)
    ):
        raise ValueError(f"Invalid model metadata file: {metadata_file}")
    return metadata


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
