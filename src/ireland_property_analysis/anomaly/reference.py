"""Property-friendly reference context for scored records.

Everything here is computed in Python from the fitted baseline and detectors.
The LLM only explains these numbers; it never invents them.
"""

from dataclasses import dataclass
from typing import Literal, TypedDict, cast

import numpy as np
import pandas as pd

from ireland_property_analysis.anomaly.models import (
    DETECTOR_ESTIMATOR_KEYS,
    DETECTOR_FEATURE_NAMES,
    EcodProbeData,
    ModelArtifacts,
)

WITHIN_TYPICAL_BAND = 0.10
BISECTION_TOLERANCE = 1e-4
BISECTION_MAX_ITERATIONS = 60
SEARCH_INITIAL_STEP = 0.05
SEARCH_STEP_GROWTH = 1.6
SEARCH_MAX_LOG_DISTANCE = 12.0

MISSING_PROPERTY_FACTORS = [
    "exact floor area",
    "bedrooms",
    "property condition",
    "BER rating",
    "street-level location",
]

POLICY_NOTE = (
    "Model reference values relative to the cleaned PPR snapshot, not a property valuation. "
    "Rule ANOMALY-REVIEW-001: detector flags are a review signal, not proof of fraud, "
    "an incorrect sale, or validated risk."
)


class ReferenceContext(TypedDict):
    typical_reference_price_per_sq_m: float
    unflagged_price_range_per_sq_m: list[float] | None
    direction: Literal["below_typical", "above_typical", "within_typical"]
    percent_diff_from_typical: float
    multiple_of_typical: float
    reference_year_used: int
    year_clamped: bool
    training_year_range: list[int]
    cohort_label: str
    cohort_sample_size: int
    cohort_median_price_per_sq_m: float
    cohort_p10_price_per_sq_m: float
    cohort_p90_price_per_sq_m: float
    cohort_price_percentile: float
    policy_note: str


class ReviewSummary(TypedDict):
    checks_flagged: int
    checks_total: int
    agreement_band: Literal["none", "weak", "moderate", "strong"]
    year_clamped: bool
    reference_year_used: int
    training_year_range: list[int]
    not_full_market_price: bool
    price_derivation_caveats: list[str]
    missing_property_factors: list[str]


def ecod_score_from_probe(probe: EcodProbeData, row: np.ndarray) -> float:
    """Reproduce pyod ECOD's single-row score from precomputed sorted columns.

    ECOD's ``decision_function`` concatenates the training matrix with the query
    row and recomputes the ECDF, which is O(n log n) per probe. The score is a
    sum of per-column tail probabilities, so the sorted training columns and
    their first three moments are enough to evaluate a single row exactly.
    """
    n_rows = probe["n_rows"]
    total_rows = n_rows + 1
    total = 0.0
    for column, value in enumerate(row):
        sorted_column = probe["sorted_columns"][column]
        left = (np.searchsorted(sorted_column, value, side="right") + 1) / total_rows
        right = (n_rows - np.searchsorted(sorted_column, value, side="left") + 1) / total_rows
        u_left = -np.log(left)
        u_right = -np.log(right)

        sum_1 = probe["column_sums"][column] + value
        sum_2 = probe["column_sums_sq"][column] + value * value
        sum_3 = probe["column_sums_cube"][column] + value * value * value
        mean = sum_1 / total_rows
        second_moment = sum_2 / total_rows - mean * mean
        third_moment = sum_3 / total_rows - 3 * mean * (sum_2 / total_rows) + 2 * mean**3
        skewness = np.sign(third_moment / second_moment**1.5) if second_moment > 0 else 0.0
        u_skew = u_left * -1 * np.sign(skewness - 1) + u_right * np.sign(skewness + 1)
        total += max(u_left, u_right, u_skew)
    return float(total)


@dataclass(frozen=True)
class _PriceProbe:
    """Scores candidate prices for one fixed county/year/month/market context."""

    artifacts: ModelArtifacts
    expected_log_price: float
    county_scale: float
    scaler_mean: float
    scaler_scale: float

    def flag_count(self, log_price: float) -> int:
        residual = log_price - self.expected_log_price
        row = pd.DataFrame(
            [
                {
                    "price_residual": residual,
                    "contextual_robust_z": residual / self.county_scale,
                    "global_log_price_z": (log_price - self.scaler_mean) / self.scaler_scale,
                }
            ],
            columns=list(DETECTOR_FEATURE_NAMES),
        )
        ecod_probe = self.artifacts.get("ecod_probe")
        flags = 0
        for name, key in DETECTOR_ESTIMATOR_KEYS.items():
            estimator = self.artifacts[key]
            if name == "ECOD" and ecod_probe is not None:
                score = ecod_score_from_probe(ecod_probe, row.to_numpy(dtype=float)[0])
                flags += int(score > float(estimator.threshold_))
            else:
                flags += int(estimator.predict(row)[0])
        return flags

    def unflagged_boundary(self, direction: int) -> float | None:
        """Search outward from the baseline until a detector flags, then bisect."""
        step = SEARCH_INITIAL_STEP
        distance = 0.0
        unflagged_point = self.expected_log_price
        flagged_point: float | None = None

        while distance < SEARCH_MAX_LOG_DISTANCE:
            distance += step
            candidate = self.expected_log_price + direction * distance
            if self.flag_count(candidate) > 0:
                flagged_point = candidate
                break
            unflagged_point = candidate
            step *= SEARCH_STEP_GROWTH

        if flagged_point is None:
            return None

        for _ in range(BISECTION_MAX_ITERATIONS):
            if abs(flagged_point - unflagged_point) < BISECTION_TOLERANCE:
                break
            midpoint = (unflagged_point + flagged_point) / 2
            if self.flag_count(midpoint) == 0:
                unflagged_point = midpoint
            else:
                flagged_point = midpoint
        return unflagged_point


def compute_unflagged_price_range(
    expected_log_price: float,
    county_scale: float,
    artifacts: ModelArtifacts,
) -> list[float] | None:
    """Return the price range where 0 of 4 detectors flag, or ``None``.

    The baseline midpoint is checked first: if it is already flagged, no
    unflagged range exists around it and ``None`` is returned.
    """
    scaler = artifacts["global_log_price_scaler"]
    # StandardScaler types mean_/scale_ as optional arrays; they are always set
    # after fit, which training guarantees before the artifact is saved.
    mean = cast(np.ndarray, scaler.mean_)
    scale = cast(np.ndarray, scaler.scale_)
    probe = _PriceProbe(
        artifacts=artifacts,
        expected_log_price=expected_log_price,
        county_scale=county_scale,
        scaler_mean=float(mean[0]),
        scaler_scale=float(scale[0]),
    )
    if probe.flag_count(expected_log_price) > 0:
        return None

    low = probe.unflagged_boundary(-1)
    high = probe.unflagged_boundary(1)
    if low is None or high is None:
        return None
    return [float(np.exp(low)), float(np.exp(high))]


def _cohort_context(
    artifacts: ModelArtifacts,
    county: str,
    reference_year: int,
    log_price: float,
) -> tuple[str, int, float, float, float, float]:
    """Return cohort label, size, median, p10, p90, and price percentile."""
    cohort_stats = artifacts["cohort_stats"]
    county_year = cohort_stats["county_year"].get((county, reference_year))
    if county_year is not None and county_year["n"] >= 20:
        cohort = county_year
        label = f"{county} {reference_year}"
    else:
        cohort = cohort_stats["county"][county]
        label = f"{county} (all years)"

    sorted_log_prices = cohort["sorted_log_prices"]
    n = int(cohort["n"])
    median = float(np.exp(np.median(sorted_log_prices)))
    p10 = float(np.exp(np.quantile(sorted_log_prices, 0.10)))
    p90 = float(np.exp(np.quantile(sorted_log_prices, 0.90)))
    percentile = float(np.searchsorted(sorted_log_prices, log_price, side="right") / n * 100)
    return label, n, median, p10, p90, percentile


def _price_derivation_caveats(record_input: object) -> list[str]:
    """Describe how the scored price per square metre was derived."""
    if getattr(record_input, "price_per_sq_m", None) is not None:
        return []

    caveats: list[str] = []
    if getattr(record_input, "size_description", None):
        caveats.append(
            "price_per_sq_m was derived from price and size_description; the area is the first number "
            "in the PPR size bracket (for example 38 for 'greater than or equal to 38 sq metres and "
            "less than 125 sq metres'), so it is an estimate."
        )
    if getattr(record_input, "vat_exclusive", False):
        caveats.append(
            "VAT adjustment applied: the price was multiplied by 1.135 because the record was marked VAT-exclusive."
        )
    return caveats


def _agreement_band(checks_flagged: int) -> Literal["none", "weak", "moderate", "strong"]:
    if checks_flagged <= 0:
        return "none"
    if checks_flagged == 1:
        return "weak"
    if checks_flagged == 2:
        return "moderate"
    return "strong"


def build_reference_context(
    features_row: pd.Series,
    artifacts: ModelArtifacts,
    county: str,
    price_per_sq_m: float,
    record_input: object,
) -> tuple[ReferenceContext, ReviewSummary]:
    """Build the reference context and plain-language review summary."""
    expected_log_price = float(features_row["expected_log_price_per_sq_m"])
    typical_price = float(np.exp(expected_log_price))
    reference_year = int(features_row["reference_year_used"])
    year_clamped = bool(features_row["year_clamped"])
    training_year_range = [int(artifacts["train_year_min"]), int(artifacts["train_year_max"])]

    percent_diff = (price_per_sq_m - typical_price) / typical_price * 100
    if abs(percent_diff) <= WITHIN_TYPICAL_BAND * 100:
        direction: Literal["below_typical", "above_typical", "within_typical"] = "within_typical"
    elif percent_diff < 0:
        direction = "below_typical"
    else:
        direction = "above_typical"

    county_scale = float(artifacts["county_residual_scale"][county])
    cohort_label, cohort_n, cohort_median, cohort_p10, cohort_p90, cohort_percentile = _cohort_context(
        artifacts, county, reference_year, float(features_row["log_price_per_sq_m"])
    )

    reference_context: ReferenceContext = {
        "typical_reference_price_per_sq_m": typical_price,
        "unflagged_price_range_per_sq_m": compute_unflagged_price_range(expected_log_price, county_scale, artifacts),
        "direction": direction,
        "percent_diff_from_typical": float(percent_diff),
        "multiple_of_typical": float(price_per_sq_m / typical_price),
        "reference_year_used": reference_year,
        "year_clamped": year_clamped,
        "training_year_range": training_year_range,
        "cohort_label": cohort_label,
        "cohort_sample_size": cohort_n,
        "cohort_median_price_per_sq_m": cohort_median,
        "cohort_p10_price_per_sq_m": cohort_p10,
        "cohort_p90_price_per_sq_m": cohort_p90,
        "cohort_price_percentile": cohort_percentile,
        "policy_note": POLICY_NOTE,
    }

    checks_flagged = int(features_row.get("models_flagging", 0))
    review_summary: ReviewSummary = {
        "checks_flagged": checks_flagged,
        "checks_total": len(DETECTOR_ESTIMATOR_KEYS),
        "agreement_band": _agreement_band(checks_flagged),
        "year_clamped": year_clamped,
        "reference_year_used": reference_year,
        "training_year_range": training_year_range,
        "not_full_market_price": not bool(getattr(record_input, "is_full_market_price", True)),
        "price_derivation_caveats": _price_derivation_caveats(record_input),
        "missing_property_factors": list(MISSING_PROPERTY_FACTORS),
    }
    return reference_context, review_summary
