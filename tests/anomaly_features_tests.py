import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from ireland_property_analysis.anomaly import features


def _write_artifacts(models_dir):
    models_dir.mkdir()
    sale_year_scaler = StandardScaler().fit(pd.DataFrame({"sale_year": [2000, 2010]}))
    price_scaler = StandardScaler().fit(pd.DataFrame({"log_price_per_sq_m": [1.0, 3.0]}))
    joblib.dump(
        {
            "sale_year_scaler": sale_year_scaler,
            "log_price_per_sq_m_scaler": price_scaler,
            "county_feature_names": ["county_Dublin", "county_Cork"],
        },
        models_dir / "models.joblib",
    )


def test_get_features_transforms_columns_and_preserves_training_schema(tmp_path, monkeypatch):
    _write_artifacts(tmp_path / "models")
    monkeypatch.setattr(features, "find_project_root", lambda: tmp_path)

    records_file = tmp_path / "records.parquet"
    pd.DataFrame(
        {
            "date_of_sale": ["01/01/2020", "01/02/2021", "01/03/2022"],
            "county": ["Dublin", "Cork", None],
            "price_per_sq_m": [200, 400, 600],
            "is_full_market_price": [True, False, True],
        }
    ).to_parquet(records_file)

    result = features.get_features(records_file)

    assert result.columns.tolist() == [
        "sale_year",
        "is_full_market_price",
        "month_sin",
        "month_cos",
        "log_price_per_sq_m",
        "county_Dublin",
        "county_Cork",
    ]
    assert result.index.tolist() == [0, 1]
    assert result["county_Dublin"].tolist() == [1, 0]
    assert result["county_Cork"].tolist() == [0, 1]
    np.testing.assert_allclose(
        result["sale_year"],
        StandardScaler().fit([[2000], [2010]]).transform([[2020], [2021]]).ravel(),
    )
    np.testing.assert_allclose(
        result["log_price_per_sq_m"],
        StandardScaler().fit([[1.0], [3.0]]).transform(np.log([[200], [400]])).ravel(),
    )


def test_get_features_rejects_counties_missing_from_training_schema(tmp_path, monkeypatch):
    _write_artifacts(tmp_path / "models")
    monkeypatch.setattr(features, "find_project_root", lambda: tmp_path)

    records_file = tmp_path / "records.parquet"
    pd.DataFrame(
        {
            "date_of_sale": ["01/01/2020"],
            "county": ["Galway"],
            "price_per_sq_m": [200],
            "is_full_market_price": [True],
        }
    ).to_parquet(records_file)

    with pytest.raises(ValueError, match="County values not present during model training"):
        features.get_features(records_file)
