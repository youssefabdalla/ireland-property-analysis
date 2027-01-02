from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pyod.models.ecod import ECOD
from pyod.models.iforest import IForest
from pyod.models.knn import KNN
from pyod.models.lof import LOF
from sklearn.preprocessing import StandardScaler

from ireland_property_analysis.anomaly.baseline import fit_context_baseline, predict_expected_log_price
from ireland_property_analysis.anomaly.features import (
    PROJECT_ROOT,
    build_features,
    default_cleaned_records_file,
    detector_matrix,
    engineer_source_features,
)
from ireland_property_analysis.anomaly.metadata import (
    DEFAULT_MODEL_METADATA_FILE,
    sha256_file,
    write_model_metadata,
)
from ireland_property_analysis.anomaly.models import (
    FEATURE_SCHEMA_VERSION,
    LOF_MAX_SANE_THRESHOLD,
    LOF_N_NEIGHBORS,
    MIN_COHORT_SAMPLE_SIZE,
    MIN_COUNTY_RESIDUAL_SCALE,
    CohortStats,
    EcodProbeData,
    ModelArtifacts,
)

DEFAULT_MODEL_FILE = PROJECT_ROOT / "models" / "models.joblib"


def _robust_scale(values: np.ndarray) -> float:
    """Return the MAD-based robust scale of a residual sample."""
    median = float(np.median(values))
    return float(1.4826 * np.median(np.abs(values - median)))


def _county_residual_scales(
    counties: pd.Series,
    residuals: np.ndarray,
    global_scale: float,
) -> dict[str, float]:
    """Per-county robust residual scale with a floor and global fallback."""
    scales: dict[str, float] = {}
    for county in sorted(counties.unique()):
        county_residuals = residuals[counties.to_numpy() == county]
        scale = _robust_scale(county_residuals) if len(county_residuals) >= MIN_COHORT_SAMPLE_SIZE else 0.0
        if not np.isfinite(scale) or scale <= 0:
            scale = global_scale
        scales[str(county)] = max(scale, MIN_COUNTY_RESIDUAL_SCALE)
    return scales


def _cohort_stats(records: pd.DataFrame) -> dict[str, dict[object, CohortStats]]:
    """Precompute county-year and county-level log-price cohorts for context."""
    log_prices = records["log_price_per_sq_m"].to_numpy(dtype=float)
    counties = records["county"].astype(str).to_numpy()
    years = records["sale_year"].to_numpy()

    county_year: dict[object, CohortStats] = {}
    county_level: dict[object, CohortStats] = {}
    for county in sorted(set(counties)):
        county_mask = counties == county
        county_level[county] = {
            "n": int(county_mask.sum()),
            "sorted_log_prices": np.sort(log_prices[county_mask]),
        }
        for year in sorted(set(years[county_mask])):
            mask = county_mask & (years == year)
            county_year[(county, int(year))] = {
                "n": int(mask.sum()),
                "sorted_log_prices": np.sort(log_prices[mask]),
            }
    return {"county_year": county_year, "county": county_level}


def _ecod_probe_data(matrix: pd.DataFrame) -> EcodProbeData:
    """Precompute sorted columns and moments so ECOD can be probed in O(log n)."""
    values = matrix.to_numpy(dtype=float)
    return {
        "sorted_columns": [np.sort(values[:, column]) for column in range(values.shape[1])],
        "column_sums": [float(values[:, column].sum()) for column in range(values.shape[1])],
        "column_sums_sq": [float((values[:, column] ** 2).sum()) for column in range(values.shape[1])],
        "column_sums_cube": [float((values[:, column] ** 3).sum()) for column in range(values.shape[1])],
        "n_rows": int(values.shape[0]),
    }


def train_model_artifacts(
    cleaned_records_file: str | Path = default_cleaned_records_file,
    model_file: str | Path = DEFAULT_MODEL_FILE,
    raw_file: str | Path | None = None,
    metadata_file: str | Path = DEFAULT_MODEL_METADATA_FILE,
) -> ModelArtifacts:
    """Fit the context baseline and anomaly detectors, then save the artifact."""
    source_records = pd.read_parquet(cleaned_records_file)
    training_records = engineer_source_features(source_records)

    context_baseline = fit_context_baseline(training_records)
    expected_log_price = predict_expected_log_price(training_records, context_baseline)
    log_price = training_records["log_price_per_sq_m"].to_numpy(dtype=float)
    residuals = log_price - expected_log_price

    global_residual_scale = max(_robust_scale(residuals), MIN_COUNTY_RESIDUAL_SCALE)
    artifacts: ModelArtifacts = {
        "context_baseline": context_baseline,
        "county_residual_scale": _county_residual_scales(training_records["county"], residuals, global_residual_scale),
        "global_residual_scale": global_residual_scale,
        "global_log_price_scaler": StandardScaler().fit(training_records[["log_price_per_sq_m"]]),
        "train_year_min": int(training_records["sale_year"].min()),
        "train_year_max": int(training_records["sale_year"].max()),
        "county_feature_names": sorted(pd.get_dummies(training_records["county"], prefix="county").columns.tolist()),
        "cohort_stats": _cohort_stats(training_records),
        "ecod_probe": None,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "KNN_estimator": KNN(n_neighbors=20, contamination=0.01),
        "LOF_estimator": LOF(n_neighbors=LOF_N_NEIGHBORS, contamination=0.01),
        "Isolation_Forest_estimator": IForest(n_estimators=200, contamination=0.01, random_state=42),
        "ECOD_estimator": ECOD(contamination=0.01),
    }

    matrix = detector_matrix(build_features(training_records, artifacts))
    unique_matrix = matrix.drop_duplicates()

    artifacts["KNN_estimator"].fit(matrix)
    # LOF is fitted on deduplicated rows: repeated feature rows collapse
    # k-distances to zero and blow the fitted threshold up to ~1e8. A snapshot
    # with a single unique row cannot fit LOF at all, so it falls back to the
    # full matrix, and the neighbour count is capped for tiny snapshots.
    lof_fit_matrix = unique_matrix if len(unique_matrix) >= 2 else matrix
    artifacts["LOF_estimator"].n_neighbors = max(1, min(LOF_N_NEIGHBORS, len(lof_fit_matrix) - 1))
    artifacts["LOF_estimator"].fit(lof_fit_matrix)
    artifacts["Isolation_Forest_estimator"].fit(matrix)
    artifacts["ECOD_estimator"].fit(matrix)
    artifacts["ecod_probe"] = _ecod_probe_data(matrix)

    lof_threshold = float(artifacts["LOF_estimator"].threshold_)
    if not np.isfinite(lof_threshold) or lof_threshold > LOF_MAX_SANE_THRESHOLD:
        raise ValueError(f"LOF threshold is degenerate after training: {lof_threshold}")

    output_path = Path(model_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifacts, output_path)
    write_model_metadata(
        metadata_file,
        sha256_file(raw_file) if raw_file is not None else None,
        sha256_file(cleaned_records_file),
        len(source_records),
        {
            "KNN": float(artifacts["KNN_estimator"].threshold_),
            "LOF": lof_threshold,
            "Isolation Forest": float(artifacts["Isolation_Forest_estimator"].threshold_),
            "ECOD": float(artifacts["ECOD_estimator"].threshold_),
        },
        train_year_min=artifacts["train_year_min"],
        train_year_max=artifacts["train_year_max"],
        feature_schema_version=FEATURE_SCHEMA_VERSION,
    )
    return artifacts
