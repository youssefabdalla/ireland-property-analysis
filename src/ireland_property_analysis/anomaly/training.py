from pathlib import Path

import joblib
import pandas as pd
from pyod.models.ecod import ECOD
from pyod.models.iforest import IForest
from pyod.models.knn import KNN
from pyod.models.lof import LOF
from sklearn.preprocessing import StandardScaler

from ireland_property_analysis.anomaly.features import (
    PROJECT_ROOT,
    default_cleaned_records_file,
    engineer_source_features,
    scale_numeric_features,
)
from ireland_property_analysis.anomaly.metadata import (
    DEFAULT_MODEL_METADATA_FILE,
    sha256_file,
    write_model_metadata,
)
from ireland_property_analysis.anomaly.models import ModelArtifacts

DEFAULT_MODEL_FILE = PROJECT_ROOT / "models" / "models.joblib"


def train_model_artifacts(
    cleaned_records_file: str | Path = default_cleaned_records_file,
    model_file: str | Path = DEFAULT_MODEL_FILE,
    raw_file: str | Path | None = None,
    metadata_file: str | Path = DEFAULT_MODEL_METADATA_FILE,
) -> ModelArtifacts:
    """Fit the anomaly detectors and preprocessing objects, then save the artifact."""
    source_records = pd.read_parquet(cleaned_records_file)
    training_records = engineer_source_features(source_records)
    county_columns = pd.get_dummies(training_records["county"], prefix="county").astype(int)

    sale_year_scaler = StandardScaler().fit(training_records[["sale_year"]])
    log_price_per_sq_m_scaler = StandardScaler().fit(training_records[["log_price_per_sq_m"]])

    model_features = scale_numeric_features(
        training_records,
        sale_year_scaler,
        log_price_per_sq_m_scaler,
    )
    model_features = pd.concat([model_features, county_columns], axis=1)

    knn_estimator = KNN(n_neighbors=20, contamination=0.01)
    lof_estimator = LOF(n_neighbors=20, contamination=0.01)
    isolation_forest_estimator = IForest(n_estimators=200, contamination=0.01, random_state=42)
    ecod_estimator = ECOD(contamination=0.01)
    for estimator in (knn_estimator, lof_estimator, isolation_forest_estimator, ecod_estimator):
        estimator.fit(model_features)

    artifacts: ModelArtifacts = {
        "sale_year_scaler": sale_year_scaler,
        "log_price_per_sq_m_scaler": log_price_per_sq_m_scaler,
        "KNN_estimator": knn_estimator,
        "LOF_estimator": lof_estimator,
        "Isolation_Forest_estimator": isolation_forest_estimator,
        "ECOD_estimator": ecod_estimator,
        "county_feature_names": county_columns.columns.tolist(),
    }

    output_path = Path(model_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifacts, output_path)
    write_model_metadata(
        metadata_file,
        sha256_file(raw_file) if raw_file is not None else None,
        sha256_file(cleaned_records_file),
        len(source_records),
        len(training_records),
        {
            "KNN": float(knn_estimator.threshold_),
            "LOF": float(lof_estimator.threshold_),
            "Isolation Forest": float(isolation_forest_estimator.threshold_),
            "ECOD": float(ecod_estimator.threshold_),
        },
    )
    return artifacts
