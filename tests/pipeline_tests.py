import json
from pathlib import Path

import pytest
import typer

from ireland_property_analysis.anomaly.metadata import sha256_file, write_model_metadata
from ireland_property_analysis.cli import run_pipeline


def _mock_pipeline_stages(monkeypatch, cleaned_contents: bytes) -> list[tuple[str, ...]]:
    calls: list[tuple[str, ...]] = []

    def download(raw_file: str, _url: str, _is_zip: bool) -> None:
        Path(raw_file).write_bytes(b"latest raw source")
        calls.append(("download", _url, str(_is_zip)))

    def clean(_raw_file: str, cleaned_file: str) -> None:
        Path(cleaned_file).write_bytes(cleaned_contents)
        calls.append(("clean", _raw_file))

    def train(cleaned_file: str, models_file: str, raw_file: str, metadata_file: str) -> None:
        Path(models_file).parent.mkdir(parents=True, exist_ok=True)
        Path(models_file).write_bytes(b"trained model")
        write_model_metadata(
            metadata_file,
            sha256_file(raw_file),
            sha256_file(cleaned_file),
            1,
            1,
            {"KNN": 1.0},
        )
        calls.append(("train",))

    def detect(cleaned_file: str, output_file: str, models_file: str) -> None:
        calls.append(("detect", cleaned_file, output_file, models_file))

    monkeypatch.setattr(run_pipeline, "download_raw_data", download)
    monkeypatch.setattr(run_pipeline, "clean_properties", clean)
    monkeypatch.setattr(run_pipeline, "train_model_artifacts", train)
    monkeypatch.setattr(run_pipeline, "detect_anomaly", detect)
    return calls


def _run(tmp_path: Path, force_retrain: bool = False) -> None:
    run_pipeline.run_pipeline(
        str(tmp_path / "raw.csv"),
        str(tmp_path / "cleaned.parquet"),
        str(tmp_path / "scored.json"),
        str(tmp_path / "models.joblib"),
        str(tmp_path / "model_metadata.json"),
        "https://example.test/source.zip",
        True,
        force_retrain,
    )


def test_pipeline_trains_initial_model_then_detects(tmp_path, monkeypatch):
    calls = _mock_pipeline_stages(monkeypatch, b"cleaned source")

    _run(tmp_path)

    assert [call[0] for call in calls] == ["download", "clean", "train", "detect"]
    metadata = json.loads((tmp_path / "model_metadata.json").read_text())
    assert metadata["model"]["trained_on_cleaned_sha256"] == sha256_file(tmp_path / "cleaned.parquet")


def test_pipeline_fails_on_changed_cleaned_snapshot_without_force(tmp_path, monkeypatch):
    calls = _mock_pipeline_stages(monkeypatch, b"new cleaned source")
    models_file = tmp_path / "models.joblib"
    models_file.write_bytes(b"old model")
    write_model_metadata(
        tmp_path / "model_metadata.json",
        "old-raw-hash",
        "old-cleaned-hash",
        1,
        1,
        {"KNN": 1.0},
    )

    with pytest.raises(typer.BadParameter, match="--force-retrain"):
        _run(tmp_path)

    assert [call[0] for call in calls] == ["download", "clean"]


def test_pipeline_force_retrains_and_updates_metadata(tmp_path, monkeypatch):
    calls = _mock_pipeline_stages(monkeypatch, b"new cleaned source")
    models_file = tmp_path / "models.joblib"
    models_file.write_bytes(b"old model")
    write_model_metadata(
        tmp_path / "model_metadata.json",
        "old-raw-hash",
        "old-cleaned-hash",
        1,
        1,
        {"KNN": 1.0},
    )

    _run(tmp_path, force_retrain=True)

    assert [call[0] for call in calls] == ["download", "clean", "train", "detect"]
    metadata = json.loads((tmp_path / "model_metadata.json").read_text())
    assert metadata["source"]["raw_sha256"] == sha256_file(tmp_path / "raw.csv")
    assert metadata["model"]["trained_on_cleaned_sha256"] == sha256_file(tmp_path / "cleaned.parquet")


def test_pipeline_reuses_matching_model_and_updates_latest_raw_hash(tmp_path, monkeypatch):
    calls = _mock_pipeline_stages(monkeypatch, b"same cleaned source")
    models_file = tmp_path / "models.joblib"
    models_file.write_bytes(b"current model")
    cleaned_file = tmp_path / "cleaned.parquet"
    cleaned_file.write_bytes(b"same cleaned source")
    write_model_metadata(
        tmp_path / "model_metadata.json",
        "previous-raw-hash",
        sha256_file(cleaned_file),
        1,
        1,
        {"KNN": 1.0},
    )

    _run(tmp_path)

    assert [call[0] for call in calls] == ["download", "clean", "detect"]
    metadata = json.loads((tmp_path / "model_metadata.json").read_text())
    assert metadata["source"]["raw_sha256"] == sha256_file(tmp_path / "raw.csv")
    assert metadata["model"]["trained_on_cleaned_sha256"] == sha256_file(tmp_path / "cleaned.parquet")
