from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np
import pandas as pd
from pydantic import ValidationError

from ireland_property_analysis.anomaly.baseline import predict_expected_log_price
from ireland_property_analysis.anomaly.models import (
    DETECTOR_FEATURE_NAMES,
    FEATURE_COLUMNS,
    ModelArtifacts,
    load_model_artifacts,
)
from ireland_property_analysis.anomaly.schemas import PropertyRecordInput, describe_validation_error
from ireland_property_analysis.utils import find_project_root, parse_optional_yes_no

SOURCE_FEATURE_NAMES = ("date_of_sale", "county", "price_per_sq_m", "is_full_market_price")
ENGINEERED_FEATURE_NAMES = ("sale_year", "month_sin", "month_cos", "log_price_per_sq_m")
PROJECT_ROOT = find_project_root()
default_cleaned_records_file = PROJECT_ROOT / "data" / "cleaned" / "cleaned_properties.parquet"


class ScorableFeatures(TypedDict):
    status: Literal["ok"]
    features: pd.DataFrame


class UnscorableFeatures(TypedDict):
    status: Literal["unscorable"]
    reason_code: str
    reason: str


RecordFeatureResult = ScorableFeatures | UnscorableFeatures


def _unscorable(reason_code: str, reason: str) -> UnscorableFeatures:
    return {"status": "unscorable", "reason_code": reason_code, "reason": reason}


def _get_artifacts(artifacts: ModelArtifacts | None) -> ModelArtifacts:
    if artifacts is not None:
        return artifacts
    return load_model_artifacts(find_project_root() / "models" / "models.joblib")


def engineer_source_features(records: pd.DataFrame) -> pd.DataFrame:
    """Build model source features and exclude unusable rows."""
    if any(name not in records for name in SOURCE_FEATURE_NAMES):
        return records.iloc[0:0].copy()

    valid_records = records.dropna(subset=SOURCE_FEATURE_NAMES).copy()
    valid_records = valid_records.loc[valid_records["county"].astype(str).str.strip().ne("")].copy()
    dates = pd.to_datetime(valid_records["date_of_sale"], format="mixed", dayfirst=True, errors="coerce")
    valid_records["sale_year"] = dates.dt.year
    month = dates.dt.month
    valid_records["month_sin"] = np.sin(2 * np.pi * month / 12)
    valid_records["month_cos"] = np.cos(2 * np.pi * month / 12)
    prices = pd.to_numeric(valid_records["price_per_sq_m"], errors="coerce")
    valid_records["log_price_per_sq_m"] = np.where(
        np.isfinite(prices) & (prices > 0),
        np.log(prices),
        np.nan,
    )
    valid_records["is_full_market_price"] = valid_records["is_full_market_price"].map(parse_optional_yes_no)
    return valid_records.dropna(subset=[*ENGINEERED_FEATURE_NAMES, "is_full_market_price"])


def build_features(
    records: pd.DataFrame | Mapping[str, object],
    artifacts: ModelArtifacts,
) -> pd.DataFrame:
    """Build the compact price-centered detector matrix for one or many records.

    Raw PPR column names are not mapped here; use
    :class:`~ireland_property_analysis.anomaly.schemas.PropertyRecordInput` or
    :func:`get_record_features` for those.
    """
    if isinstance(records, Mapping):
        record_frame = pd.DataFrame([dict(records)])
    else:
        record_frame = records.copy()
    valid_records = engineer_source_features(record_frame)
    if valid_records.empty:
        return pd.DataFrame(columns=list(FEATURE_COLUMNS))

    county_dummies = pd.get_dummies(valid_records["county"], prefix="county").astype(int)
    unknown_counties = county_dummies.columns.difference(artifacts["county_feature_names"])
    if not unknown_counties.empty:
        raise ValueError(f"County values not present during model training: {unknown_counties.tolist()}")

    # Unseen or future years are clamped to the training snapshot range before
    # the baseline is queried; the original date stays in the cited fields.
    train_year_min = int(artifacts["train_year_min"])
    train_year_max = int(artifacts["train_year_max"])
    sale_year = valid_records["sale_year"].astype(float)
    reference_year = sale_year.clip(lower=train_year_min, upper=train_year_max).astype(int)
    year_clamped = (sale_year < train_year_min) | (sale_year > train_year_max)

    baseline_records = valid_records.assign(sale_year=reference_year)
    expected_log_price = predict_expected_log_price(baseline_records, artifacts["context_baseline"])
    log_price = valid_records["log_price_per_sq_m"].to_numpy(dtype=float)
    price_residual = log_price - expected_log_price
    county_scale = valid_records["county"].map(artifacts["county_residual_scale"]).to_numpy(dtype=float)

    features = pd.DataFrame(
        {
            "expected_log_price_per_sq_m": expected_log_price,
            "price_residual": price_residual,
            "contextual_robust_z": price_residual / county_scale,
            "global_log_price_z": artifacts["global_log_price_scaler"]
            .transform(valid_records[["log_price_per_sq_m"]])
            .ravel(),
            "log_price_per_sq_m": log_price,
            "year_clamped": year_clamped.to_numpy(),
            "reference_year_used": reference_year.to_numpy(),
        },
        index=valid_records.index,
    )
    return features[list(FEATURE_COLUMNS)]


def detector_matrix(features: pd.DataFrame) -> pd.DataFrame:
    """Select the three price-centered columns the detectors are fitted on."""
    return features[list(DETECTOR_FEATURE_NAMES)]


def get_record_features(
    record: Mapping[str, object] | PropertyRecordInput,
    artifacts: ModelArtifacts | None = None,
) -> RecordFeatureResult:
    """Build features for one record, returning an unscorable result for bad input.

    ``record`` may use cleaned or raw PPR field naming; it is validated through
    :class:`PropertyRecordInput`, which is the single place raw columns, yes/no
    spellings, and the derived price-per-square-metre are handled. An already
    validated model is used as-is.
    """
    try:
        record_input = PropertyRecordInput.from_record(record)
    except (ValidationError, TypeError) as error:
        reason = describe_validation_error(error) if isinstance(error, ValidationError) else str(error)
        return _unscorable("invalid_input", f"invalid_input: {reason}")

    # A validated record omits a field that is missing, blank, or unusable, so
    # these checks only need to look for absence.
    normalized = record_input.as_feature_record()
    if normalized.get("date_of_sale") is None:
        return _unscorable("missing_field", "missing_field: date_of_sale")
    if normalized.get("county") is None:
        return _unscorable("missing_field", "missing_field: county")
    # Read the price through the model so it stays a ``float`` rather than the
    # ``object`` value of the feature dict.
    price = record_input.effective_price_per_sq_m
    if price is None:
        return _unscorable("missing_field", "missing_field: price_per_sq_m")

    # The model parses any readable date, so a leftover non-date is one it rejected.
    if not isinstance(record_input.date_of_sale, date):
        return _unscorable("invalid_date", "invalid_field: date_of_sale")

    if not np.isfinite(price) or price <= 0:
        return _unscorable("invalid_price", "invalid_field: price_per_sq_m")

    artifacts = _get_artifacts(artifacts)
    county = str(normalized["county"]).strip()
    known_counties = {column.removeprefix("county_").casefold(): column for column in artifacts["county_feature_names"]}
    county_column = known_counties.get(county.casefold())
    if county_column is None:
        return _unscorable("unknown_county", f"unknown_county: {county}")
    normalized["county"] = county_column.removeprefix("county_")

    try:
        feature_rows = build_features(normalized, artifacts)
    except (KeyError, ValueError, TypeError, OverflowError) as error:
        return _unscorable("invalid_record", f"invalid_record: {error}")
    if feature_rows.empty:
        return _unscorable("invalid_record", "invalid_record: could not build features")
    return {"status": "ok", "features": feature_rows}


def get_features(
    cleaned_records_file: str | Path = default_cleaned_records_file,
    artifacts: ModelArtifacts | None = None,
) -> pd.DataFrame:
    """Prepare a cleaned Parquet file for anomaly detection."""
    artifacts = _get_artifacts(artifacts)
    valid_records = engineer_source_features(pd.read_parquet(cleaned_records_file))
    return build_features(valid_records, artifacts)
