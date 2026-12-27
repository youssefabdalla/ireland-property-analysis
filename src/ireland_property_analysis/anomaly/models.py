from pathlib import Path
from typing import TypedDict

import joblib
from pyod.models.ecod import ECOD
from pyod.models.iforest import IForest
from pyod.models.knn import KNN
from pyod.models.lof import LOF
from sklearn.preprocessing import StandardScaler

from ireland_property_analysis.utils import find_project_root


class ModelArtifacts(TypedDict):
    sale_year_scaler: StandardScaler
    log_price_per_sq_m_scaler: StandardScaler
    KNN_estimator: KNN
    LOF_estimator: LOF
    Isolation_Forest_estimator: IForest
    ECOD_estimator: ECOD
    county_feature_names: list[str]


def load_model_artifacts(model_file: str | Path | None = None) -> ModelArtifacts:
    """Load the fitted preprocessing objects and anomaly detectors."""
    model_path = Path(model_file) if model_file is not None else find_project_root() / "models" / "models.joblib"
    return joblib.load(model_path)
