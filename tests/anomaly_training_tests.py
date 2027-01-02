import json

import numpy as np
import pandas as pd

from ireland_property_analysis.anomaly.features import detector_matrix, get_features
from ireland_property_analysis.anomaly.models import (
    DETECTOR_FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    LOF_MAX_SANE_THRESHOLD,
    load_model_artifacts,
)
from ireland_property_analysis.anomaly.scoring import score_features, score_record
from ireland_property_analysis.anomaly.training import train_model_artifacts


def _write_cleaned(path, rows=30):
    pd.DataFrame(
        {
            "id": [str(index) for index in range(rows)],
            "date_of_sale": pd.date_range("2020-01-01", periods=rows, freq="MS").strftime("%d/%m/%Y"),
            "county": ["Cork", "Dublin"] * (rows // 2),
            "price_per_sq_m": [1000.0 + index * 25 for index in range(rows)],
            "is_full_market_price": [index % 2 == 0 for index in range(rows)],
        }
    ).to_parquet(path, index=False)


def test_train_model_artifacts_saves_models_compatible_with_inference(tmp_path):
    cleaned_file = tmp_path / "cleaned.parquet"
    output_file = tmp_path / "artifacts" / "models.joblib"
    metadata_file = tmp_path / "artifacts" / "model_metadata.json"
    _write_cleaned(cleaned_file)

    train_model_artifacts(cleaned_file, output_file, metadata_file=metadata_file)

    artifacts = load_model_artifacts(output_file)
    features = get_features(cleaned_file, artifacts)

    assert output_file.is_file()
    assert len(artifacts["KNN_estimator"].decision_scores_) == 30
    assert detector_matrix(features).columns.tolist() == list(DETECTOR_FEATURE_NAMES)
    assert artifacts["county_feature_names"] == ["county_Cork", "county_Dublin"]
    assert artifacts["train_year_min"] == 2020
    assert artifacts["train_year_max"] == 2022
    assert artifacts["feature_schema_version"] == FEATURE_SCHEMA_VERSION
    metadata = json.loads(metadata_file.read_text())
    assert metadata["source"]["cleaned_sha256"]
    assert metadata["model_thresholds"]["KNN"] == artifacts["KNN_estimator"].threshold_
    assert metadata["train_year_min"] == 2020
    assert metadata["train_year_max"] == 2022
    assert metadata["feature_schema_version"] == FEATURE_SCHEMA_VERSION


def test_lof_threshold_stays_sane_with_many_identical_rows(tmp_path):
    cleaned_file = tmp_path / "cleaned.parquet"
    output_file = tmp_path / "models.joblib"
    metadata_file = tmp_path / "model_metadata.json"
    rows = 60
    pd.DataFrame(
        {
            "id": [str(index) for index in range(rows)],
            "date_of_sale": ["01/01/2020"] * rows,
            "county": ["Cork"] * rows,
            "price_per_sq_m": [2000.0] * rows,
            "is_full_market_price": [True] * rows,
        }
    ).to_parquet(cleaned_file, index=False)

    artifacts = train_model_artifacts(cleaned_file, output_file, metadata_file=metadata_file)

    lof_threshold = float(artifacts["LOF_estimator"].threshold_)
    assert np.isfinite(lof_threshold)
    assert lof_threshold < LOF_MAX_SANE_THRESHOLD


def test_extreme_prices_are_flagged_by_all_four_detectors(tmp_path):
    cleaned_file = tmp_path / "cleaned.parquet"
    output_file = tmp_path / "models.joblib"
    metadata_file = tmp_path / "model_metadata.json"
    rows = 200
    pd.DataFrame(
        {
            "id": [str(index) for index in range(rows)],
            "date_of_sale": pd.date_range("2015-01-01", periods=rows, freq="MS").strftime("%d/%m/%Y"),
            "county": ["Cork", "Dublin"] * (rows // 2),
            "price_per_sq_m": [2000.0 + (index % 40) * 50 for index in range(rows)],
            "is_full_market_price": [True] * rows,
        }
    ).to_parquet(cleaned_file, index=False)
    artifacts = train_model_artifacts(cleaned_file, output_file, metadata_file=metadata_file)

    for price in (7.5, 100000.0):
        result = score_record(
            {
                "date_of_sale": "01/06/2018",
                "county": "Cork",
                "price_per_sq_m": price,
                "is_full_market_price": True,
            },
            cleaned_file=cleaned_file,
            metadata_file=metadata_file,
            artifacts=artifacts,
        )

        assert result["status"] == "scored"
        assert result["models_flagging"] == 4
        assert all(result["flags"].values())


def test_future_year_record_is_scored_and_clamped(tmp_path):
    cleaned_file = tmp_path / "cleaned.parquet"
    output_file = tmp_path / "models.joblib"
    metadata_file = tmp_path / "model_metadata.json"
    rows = 200
    pd.DataFrame(
        {
            "id": [str(index) for index in range(rows)],
            "date_of_sale": pd.date_range("2015-01-01", periods=rows, freq="MS").strftime("%d/%m/%Y"),
            "county": ["Cork", "Dublin"] * (rows // 2),
            "price_per_sq_m": [2000.0 + (index % 40) * 50 for index in range(rows)],
            "is_full_market_price": [True] * rows,
        }
    ).to_parquet(cleaned_file, index=False)
    artifacts = train_model_artifacts(cleaned_file, output_file, metadata_file=metadata_file)

    result = score_record(
        {
            "date_of_sale": "01/06/2035",
            "county": "Cork",
            "price_per_sq_m": 3000.0,
            "is_full_market_price": True,
        },
        cleaned_file=cleaned_file,
        metadata_file=metadata_file,
        artifacts=artifacts,
    )

    assert result["status"] == "scored"
    assert result["models_flagging"] == 0
    assert result["reference_context"]["year_clamped"] is True
    assert result["reference_context"]["reference_year_used"] == artifacts["train_year_max"]
    assert result["fields"]["date_of_sale"] == "2035-06-01"


def _write_multi_county_cleaned(path, rows=600):
    """Write a snapshot with one large county and one small county.

    Prices are noisy around a county baseline with a mild year trend, so a
    median-priced record is genuinely typical for its county.
    """
    rng = np.random.default_rng(7)
    counties = ["Dublin"] * (rows - 30) + ["Leitrim"] * 30
    dates = pd.date_range("2015-01-01", periods=rows, freq="D")
    years = dates.year.to_numpy()
    county_baseline = np.where(np.array(counties) == "Dublin", 4000.0, 2000.0)
    prices = county_baseline * np.exp(0.05 * (years - 2015) + rng.normal(0.0, 0.35, size=rows))
    pd.DataFrame(
        {
            "id": [str(index) for index in range(rows)],
            "date_of_sale": dates.strftime("%d/%m/%Y"),
            "county": counties,
            "price_per_sq_m": prices,
            "is_full_market_price": [True] * rows,
        }
    ).to_parquet(path, index=False)


def test_median_priced_record_in_small_county_is_not_flagged(tmp_path):
    cleaned_file = tmp_path / "cleaned.parquet"
    output_file = tmp_path / "models.joblib"
    metadata_file = tmp_path / "model_metadata.json"
    _write_multi_county_cleaned(cleaned_file)
    artifacts = train_model_artifacts(cleaned_file, output_file, metadata_file=metadata_file)

    leitrim = pd.read_parquet(cleaned_file).query("county == 'Leitrim'")
    median_price = float(leitrim["price_per_sq_m"].median())

    result = score_record(
        {
            "date_of_sale": "01/06/2018",
            "county": "Leitrim",
            "price_per_sq_m": median_price,
            "is_full_market_price": True,
        },
        cleaned_file=cleaned_file,
        metadata_file=metadata_file,
        artifacts=artifacts,
    )

    assert result["status"] == "scored"
    assert result["models_flagging"] == 0
    assert result["reference_context"]["cohort_label"].startswith("Leitrim")


def test_counterfactual_range_round_trips_through_score_record(tmp_path):
    cleaned_file = tmp_path / "cleaned.parquet"
    output_file = tmp_path / "models.joblib"
    metadata_file = tmp_path / "model_metadata.json"
    _write_multi_county_cleaned(cleaned_file)
    artifacts = train_model_artifacts(cleaned_file, output_file, metadata_file=metadata_file)

    for date_of_sale in ("01/06/2018", "01/06/2030"):
        flagged = score_record(
            {
                "date_of_sale": date_of_sale,
                "county": "Dublin",
                "price_per_sq_m": 7.5,
                "is_full_market_price": True,
            },
            cleaned_file=cleaned_file,
            metadata_file=metadata_file,
            artifacts=artifacts,
        )
        context = flagged["reference_context"]
        price_range = context["unflagged_price_range_per_sq_m"]

        assert flagged["models_flagging"] >= 1
        assert price_range is not None
        low, high = price_range
        assert low < context["typical_reference_price_per_sq_m"] < high

        for probe in (
            context["typical_reference_price_per_sq_m"],
            low * 1.01,
            high * 0.99,
        ):
            inside = score_record(
                {
                    "date_of_sale": date_of_sale,
                    "county": "Dublin",
                    "price_per_sq_m": probe,
                    "is_full_market_price": True,
                },
                cleaned_file=cleaned_file,
                metadata_file=metadata_file,
                artifacts=artifacts,
            )
            assert inside["models_flagging"] == 0

        for probe in (low * 0.8, high * 1.2):
            outside = score_record(
                {
                    "date_of_sale": date_of_sale,
                    "county": "Dublin",
                    "price_per_sq_m": probe,
                    "is_full_market_price": True,
                },
                cleaned_file=cleaned_file,
                metadata_file=metadata_file,
                artifacts=artifacts,
            )
            assert outside["models_flagging"] >= 1


def test_batch_and_single_record_scoring_agree(tmp_path):
    cleaned_file = tmp_path / "cleaned.parquet"
    output_file = tmp_path / "models.joblib"
    metadata_file = tmp_path / "model_metadata.json"
    _write_multi_county_cleaned(cleaned_file)
    artifacts = train_model_artifacts(cleaned_file, output_file, metadata_file=metadata_file)

    source = pd.read_parquet(cleaned_file)
    features = get_features(cleaned_file, artifacts)
    batch = score_features(features, artifacts)

    for position in (0, 100, 300, 599):
        row = source.iloc[position]
        single = score_record(
            row,
            cleaned_file=cleaned_file,
            metadata_file=metadata_file,
            artifacts=artifacts,
        )

        assert single["status"] == "scored"
        assert single["models_flagging"] == int(batch.iloc[position]["models_flagging"])
        assert single["flags"] == {name: bool(batch.iloc[position][f"{name}_flag"]) for name in single["flags"]}
