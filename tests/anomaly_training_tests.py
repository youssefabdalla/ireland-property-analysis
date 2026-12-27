import json

import pandas as pd

from ireland_property_analysis.anomaly.features import get_features
from ireland_property_analysis.anomaly.models import load_model_artifacts
from ireland_property_analysis.anomaly.training import train_model_artifacts


def test_train_model_artifacts_saves_models_compatible_with_inference(tmp_path):
    cleaned_file = tmp_path / "cleaned.parquet"
    output_file = tmp_path / "artifacts" / "models.joblib"
    metadata_file = tmp_path / "artifacts" / "model_metadata.json"
    pd.DataFrame(
        {
            "id": [str(index) for index in range(30)],
            "date_of_sale": pd.date_range("2020-01-01", periods=30, freq="MS").strftime("%d/%m/%Y"),
            "county": ["Cork", "Dublin"] * 15,
            "price_per_sq_m": [1000.0 + index * 25 for index in range(30)],
            "is_full_market_price": [index % 2 == 0 for index in range(30)],
        }
    ).to_parquet(cleaned_file, index=False)

    train_model_artifacts(cleaned_file, output_file, metadata_file=metadata_file)

    artifacts = load_model_artifacts(output_file)
    features = get_features(cleaned_file, artifacts)

    assert output_file.is_file()
    assert len(artifacts["KNN_estimator"].decision_scores_) == 30
    assert features.shape == (30, 7)
    assert artifacts["county_feature_names"] == ["county_Cork", "county_Dublin"]
    metadata = json.loads(metadata_file.read_text())
    assert metadata["model"]["trained_on_cleaned_sha256"]
    assert metadata["model"]["thresholds"]["KNN"] == artifacts["KNN_estimator"].threshold_
