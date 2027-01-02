import hashlib
from typing import cast

import numpy as np
import pandas as pd
from typer.testing import CliRunner

from ireland_property_analysis.anomaly.metadata import sha256_file, write_model_metadata
from ireland_property_analysis.anomaly.models import ModelArtifacts
from ireland_property_analysis.anomaly.scoring import score_features
from ireland_property_analysis.cli import detect_anomaly


class _FakeDetector:
    def __init__(self, offset: float) -> None:
        self.offset = offset

    def decision_function(self, features: pd.DataFrame) -> np.ndarray:
        return features["price_residual"].to_numpy() + self.offset

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return (self.decision_function(features) > 1).astype(int)


def _fake_artifacts() -> ModelArtifacts:
    return cast(
        ModelArtifacts,
        {
            "KNN_estimator": _FakeDetector(0),
            "LOF_estimator": _FakeDetector(1),
            "Isolation_Forest_estimator": _FakeDetector(2),
            "ECOD_estimator": _FakeDetector(3),
        },
    )


def test_score_features_returns_notebook_columns_and_preserves_indexes():
    features = pd.DataFrame(
        {
            "price_residual": [0.0, 1.0],
            "contextual_robust_z": [0.0, 1.0],
            "global_log_price_z": [0.0, 1.0],
            "value": [0, 1],
        },
        index=[4, 9],
    )

    result = score_features(features, _fake_artifacts())

    assert result.index.tolist() == [4, 9]
    assert result.columns.tolist() == [
        "KNN_score",
        "KNN_flag",
        "LOF_score",
        "LOF_flag",
        "Isolation Forest_score",
        "Isolation Forest_flag",
        "ECOD_score",
        "ECOD_flag",
        "models_flagging",
    ]
    assert result["models_flagging"].tolist() == [2, 3]
    assert result["KNN_flag"].tolist() == [False, False]
    assert result["ECOD_flag"].tolist() == [True, True]


def test_detect_anomaly_writes_scored_records(tmp_path, monkeypatch):
    input_file = tmp_path / "cleaned.parquet"
    output_file = tmp_path / "scored" / "properties.parquet"
    pd.DataFrame(
        {
            "record": ["skipped", "first", "second"],
            "id": ["0", "1", "2"],
            "date_of_sale": ["01/01/2024", "02/01/2024", "03/01/2024"],
            "county": ["Cork", "Dublin", "Galway"],
            "price_per_sq_m": [2000.0, 2500.0, 3000.0],
            "is_full_market_price": [True, True, False],
        }
    ).to_parquet(input_file, index=False)
    features = pd.DataFrame(
        {
            "price_residual": [0.0, -3.0],
            "contextual_robust_z": [0.0, -3.0],
            "global_log_price_z": [0.0, -3.0],
            "value": [0, -3],
        },
        index=[1, 2],
    )
    artifacts = _fake_artifacts()
    metadata_file = tmp_path / "model_metadata.json"
    write_model_metadata(
        metadata_file,
        "raw-hash",
        sha256_file(input_file),
        3,
        {"KNN": 1.0, "LOF": 1.0, "Isolation Forest": 1.0, "ECOD": 1.0},
    )
    monkeypatch.setattr(detect_anomaly, "load_model_artifacts", lambda _file: artifacts)
    monkeypatch.setattr(detect_anomaly, "get_features", lambda _file, _artifacts: features)

    result = CliRunner().invoke(
        detect_anomaly.app,
        [
            "--file",
            str(input_file),
            "--output-file",
            str(output_file),
            "--models-file",
            str(tmp_path / "models.joblib"),
            "--metadata-file",
            str(metadata_file),
        ],
    )

    assert result.exit_code == 0, result.exception
    assert output_file.exists()
    scored = pd.read_parquet(output_file)
    assert scored["record"].tolist() == ["first", "second"]
    assert scored["models_flagging"].tolist() == [2, 0]
    assert "KNN_score" in scored.columns
    snapshot_sha256 = hashlib.sha256(input_file.read_bytes()).hexdigest()
    assert scored["snapshot_sha256"].tolist() == [snapshot_sha256, snapshot_sha256]
    assert "explanation" not in scored.columns
    assert scored["explanation_status"].tolist() == ["ok", None]
    assert scored.loc[0, "explanation_text"].startswith("Record 1 was flagged by 2 of 4")
    assert scored.loc[0, "explanation_reason"].startswith("Rule ANOMALY-REVIEW-001:")
    assert pd.isna(scored.loc[1, "explanation_text"])
    assert pd.isna(scored.loc[1, "explanation_reason"])


def test_detect_anomaly_rejects_mismatched_cleaned_snapshot(tmp_path):
    input_file = tmp_path / "cleaned.parquet"
    pd.DataFrame({"id": ["1"], "county": ["Dublin"]}).to_parquet(input_file, index=False)
    metadata_file = tmp_path / "model_metadata.json"
    write_model_metadata(
        metadata_file,
        "raw-hash",
        "different-cleaned-hash",
        1,
        {"KNN": 1.0, "LOF": 1.0, "Isolation Forest": 1.0, "ECOD": 1.0},
    )

    result = CliRunner().invoke(
        detect_anomaly.app,
        [
            "--file",
            str(input_file),
            "--output-file",
            str(tmp_path / "scored.parquet"),
            "--models-file",
            str(tmp_path / "models.joblib"),
            "--metadata-file",
            str(metadata_file),
        ],
    )

    assert result.exit_code != 0
    assert "cleaned-data hash differs" in result.output
