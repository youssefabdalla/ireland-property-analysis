from pathlib import Path
from typing import TypedDict

import joblib
import numpy as np
from pyod.models.ecod import ECOD
from pyod.models.iforest import IForest
from pyod.models.knn import KNN
from pyod.models.lof import LOF
from sklearn.preprocessing import StandardScaler

from ireland_property_analysis.anomaly.baseline import ContextBaseline
from ireland_property_analysis.utils import find_project_root

FEATURE_SCHEMA_VERSION = "contextual-price-residual-v2"

DETECTOR_ESTIMATOR_KEYS = {
    "KNN": "KNN_estimator",
    "LOF": "LOF_estimator",
    "Isolation Forest": "Isolation_Forest_estimator",
    "ECOD": "ECOD_estimator",
}

DETECTOR_FEATURE_NAMES = ("price_residual", "contextual_robust_z", "global_log_price_z")

FEATURE_COLUMNS = (
    "expected_log_price_per_sq_m",
    "price_residual",
    "contextual_robust_z",
    "global_log_price_z",
    "log_price_per_sq_m",
    "year_clamped",
    "reference_year_used",
)

MIN_COUNTY_RESIDUAL_SCALE = 0.15
MIN_COHORT_SAMPLE_SIZE = 20
LOF_N_NEIGHBORS = 100
LOF_MAX_SANE_THRESHOLD = 1e3


class CohortStats(TypedDict):
    n: int
    sorted_log_prices: np.ndarray


class EcodProbeData(TypedDict):
    sorted_columns: list[np.ndarray]
    column_sums: list[float]
    column_sums_sq: list[float]
    column_sums_cube: list[float]
    n_rows: int


class ModelArtifacts(TypedDict):
    context_baseline: ContextBaseline
    county_residual_scale: dict[str, float]
    global_residual_scale: float
    global_log_price_scaler: StandardScaler
    train_year_min: int
    train_year_max: int
    county_feature_names: list[str]
    cohort_stats: dict[str, dict[object, CohortStats]]
    ecod_probe: EcodProbeData | None
    feature_schema_version: str
    KNN_estimator: KNN
    LOF_estimator: LOF
    Isolation_Forest_estimator: IForest
    ECOD_estimator: ECOD


def load_model_artifacts(model_file: str | Path | None = None) -> ModelArtifacts:
    """Load the fitted preprocessing objects and anomaly detectors."""
    model_path = Path(model_file) if model_file is not None else find_project_root() / "models" / "models.joblib"
    return joblib.load(model_path)
