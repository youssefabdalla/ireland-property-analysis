from datetime import date
from unittest.mock import Mock

import pytest

from ireland_property_analysis import ingestion
from ireland_property_analysis.anomaly.schemas import PropertyRecordInput
from ireland_property_analysis.exceptions import PropertyRawDataValidationError
from ireland_property_analysis.utils import parse_yes_no


def test_iter_raw_csv_rows_uses_detected_encoding_and_yields_rows(tmp_path, monkeypatch):
    csv_path = tmp_path / "properties.csv"
    csv_path.write_bytes('address,price\n"12 Main Street, Dublin","€250,000"\nCafé Road,"€310,500"\n'.encode("cp1252"))
    encoding_detector = Mock(return_value="cp1252")
    monkeypatch.setattr(ingestion, "detect_file_encoding", encoding_detector)

    records = list(ingestion.iter_raw_csv_rows(csv_path))

    assert records == [
        {
            "id": "2",
            "address": "12 Main Street, Dublin",
            "price": "€250,000",
        },
        {"id": "3", "address": "Café Road", "price": "€310,500"},
    ]
    encoding_detector.assert_called_once_with(csv_path)


def test_iter_raw_csv_rows_returns_no_rows_for_empty_file(tmp_path, monkeypatch):
    csv_path = tmp_path / "empty.csv"
    csv_path.write_text("")
    monkeypatch.setattr(ingestion, "detect_file_encoding", Mock(return_value="utf-8"))

    assert list(ingestion.iter_raw_csv_rows(csv_path)) == []


def test_iter_raw_csv_rows_propagates_missing_file_error(tmp_path, monkeypatch):
    missing_path = tmp_path / "missing.csv"
    monkeypatch.setattr(ingestion, "detect_file_encoding", Mock(return_value="utf-8"))

    with pytest.raises(FileNotFoundError):
        list(ingestion.iter_raw_csv_rows(missing_path))


@pytest.mark.parametrize(
    "field_name",
    ["Date of Sale (dd/mm/yyyy)", "County", "Price (Ć)"],
)
def test_parse_raw_property_listing_rejects_null_required_values(field_name):
    row: dict[str, str | None] = {
        "Date of Sale (dd/mm/yyyy)": "01/01/2010",
        "County": "Dublin",
        "Price (Ć)": "€250,000",
    }
    row[field_name] = None

    with pytest.raises(PropertyRawDataValidationError, match="Missing required CSV value"):
        ingestion.parse_raw_property_listing(row)


@pytest.fixture
def valid_property_data():
    return {
        "Date of Sale (dd/mm/yyyy)": "01/01/2010",
        "County": "Dublin",
        "Price (Ć)": "€250,000",
        "Address": None,
        "Description of Property": None,
        "VAT Exclusive": None,
        "Property Size Description": None,
        "Not Full Market Price": None,
    }


def test_parse_raw_property_listing_defaults_nullable_optional_values(valid_property_data):

    listing = ingestion.parse_raw_property_listing(valid_property_data)

    assert listing.address == ""
    assert listing.description == ""
    assert listing.is_vat_exclusive is False
    assert listing.size_description == ""
    assert listing.is_full_market_price is True


def test_date_parsing_with_dayfirst(valid_property_data):
    listing_with_date = valid_property_data.copy()
    listing_with_date["Date of Sale (dd/mm/yyyy)"] = "01/03/2010"  # 1st March 2010
    listing_with_ingested_date = ingestion.parse_raw_property_listing(listing_with_date)
    assert listing_with_ingested_date.date_of_sale == date(2010, 3, 1)


@pytest.mark.parametrize(
    ("value", "expected"),
    [("Yes", True), ("yes", True), (" No ", False), ("", False), (None, False)],
)
def test_vat_exclusive_parsing_matches_property_record_input(valid_property_data, value, expected):
    raw_record = valid_property_data.copy()
    raw_record["VAT Exclusive"] = value

    ingested = ingestion.parse_raw_property_listing(raw_record)
    record = PropertyRecordInput.model_validate({"VAT Exclusive": value})

    assert ingested.is_vat_exclusive is expected
    assert record.vat_exclusive is expected


def test_unrecognised_vat_value_is_rejected_by_both_paths(valid_property_data):
    raw_record = valid_property_data.copy()
    raw_record["VAT Exclusive"] = "maybe"

    with pytest.raises(PropertyRawDataValidationError, match="Unrecognised boolean value"):
        ingestion.parse_raw_property_listing(raw_record)
    with pytest.raises(ValueError, match="Unrecognised boolean value"):
        PropertyRecordInput.model_validate({"VAT Exclusive": "maybe"})


@pytest.mark.parametrize(
    ("value", "expected_ingested", "expected_record"),
    [
        ("Yes", False, False),
        ("yes", False, False),
        (" No ", True, True),
        ("", True, None),
        (None, True, None),
    ],
)
def test_market_price_parsing_matches_intended_missing_behavior(
    valid_property_data, value, expected_ingested, expected_record
):
    raw_record = valid_property_data.copy()
    raw_record["Not Full Market Price"] = value

    ingested = ingestion.parse_raw_property_listing(raw_record)
    record = PropertyRecordInput.model_validate({"Not Full Market Price": value})

    assert ingested.is_full_market_price is expected_ingested
    assert record.is_full_market_price is expected_record


@pytest.mark.parametrize(
    ("value", "default", "expected"),
    [("", True, True), (None, True, True), ("", False, False), (None, False, False)],
)
def test_parse_yes_no_uses_default_for_missing_values(value, default, expected):
    assert parse_yes_no(value, default=default) is expected


def test_parse_yes_no_rejects_unrecognised_values():
    with pytest.raises(ValueError, match="Unrecognised boolean value"):
        parse_yes_no("maybe", default=False)
