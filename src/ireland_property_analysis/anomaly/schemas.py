"""Input model and result types for single-record anomaly scoring."""

from collections.abc import Mapping
from datetime import date
from functools import cached_property
from typing import Any, Literal, Self, TypedDict

import numpy as np
import pandas as pd
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from ireland_property_analysis.anomaly.explanations import ExplanationResult
from ireland_property_analysis.anomaly.reference import ReferenceContext, ReviewSummary
from ireland_property_analysis.exceptions import PropertyRawDataValidationError
from ireland_property_analysis.utils import (
    adjust_price_for_vat,
    derive_price_per_sq_m,
    parse_currency,
    parse_optional_yes_no,
    parse_sale_date,
    parse_yes_no,
)

MISSING_RECORD_ID = "input"
"""Placeholder id for a record supplied without one."""


class PropertyRecordInput(BaseModel):
    """One property record, in cleaned or raw PPR field naming.

    Only the fields the detectors read are kept; everything else in the record is
    ignored. Each field is optional so that unusable input becomes an
    ``unscorable`` result from
    :func:`~ireland_property_analysis.anomaly.scoring.score_record` instead of an
    exception, which gives callers a single failure path.
    """

    # Frozen so the cached price cannot go stale: a parsed record is a value
    # object, and mutating a field would otherwise leave the derived price behind.
    model_config = ConfigDict(frozen=True)

    id: str | None = None
    county: str | None = Field(default=None, validation_alias=AliasChoices("county", "County"))
    date_of_sale: date | str | None = Field(
        default=None, validation_alias=AliasChoices("date_of_sale", "Date of Sale (dd/mm/yyyy)")
    )
    price_per_sq_m: float | None = None
    price: str | float | None = Field(default=None, validation_alias=AliasChoices("price", "Price (€)", "Price (Ć)"))
    size_description: str | None = Field(
        default=None, validation_alias=AliasChoices("size_description", "Property Size Description")
    )
    # Missing VAT information means the price is treated as VAT-inclusive.
    vat_exclusive: bool = Field(
        default=False, validation_alias=AliasChoices("vat_exclusive", "is_vat_exclusive", "VAT Exclusive")
    )
    is_full_market_price: bool | None = None

    @model_validator(mode="before")
    @classmethod
    def _invert_not_full_market_price(cls, values: Any) -> Any:
        """Invert the raw ``Not Full Market Price`` column into the cleaned flag.

        The other raw headers are mapped by ``AliasChoices``; this one cannot be,
        because aliases merge both keys into a single value before any field
        validator can tell which naming supplied it. Inverting only when
        ``is_full_market_price`` is absent keeps a cleaned string such as
        ``{"is_full_market_price": "Yes"}`` meaning exactly what it says.
        """
        if not isinstance(values, Mapping):
            return values

        record = dict(values)
        raw_flag = record.pop("Not Full Market Price", None)
        if raw_flag is not None and record.get("is_full_market_price") is None:
            parsed_flag = parse_optional_yes_no(raw_flag)
            record["is_full_market_price"] = None if parsed_flag is None else not parsed_flag
        return record

    @field_validator("is_full_market_price", mode="before")
    @classmethod
    def _parse_full_market_price(cls, value: Any) -> Any:
        """Use the same yes/no rules as CSV ingestion for the cleaned flag."""
        return parse_optional_yes_no(value)

    @field_validator("vat_exclusive", mode="before")
    @classmethod
    def _parse_vat_exclusive(cls, value: Any) -> Any:
        """Use the same yes/no rules as CSV ingestion for the VAT flag."""
        return parse_yes_no(value, default=False)

    @field_validator("date_of_sale", mode="before")
    @classmethod
    def _normalize_date(cls, value: Any) -> Any:
        """Parse any readable date value to a ``date``, ISO first then ``dd/mm/yyyy``.

        A string the parser rejects stays untouched so scoring reports
        ``invalid_date``. Numbers and booleans are refused because Pydantic's lax
        mode would otherwise read a Unix timestamp such as ``1700006400`` as a date.
        """
        if isinstance(value, bool | np.bool_ | int | float | np.integer | np.floating):
            raise ValueError("date_of_sale must be a date or a date string")
        try:
            return parse_sale_date(value).date()
        except (ValueError, TypeError, OverflowError):
            return value

    # Defined last so it runs first: Pydantic applies ``mode="before"`` field
    # validators in reverse definition order, and the date validator above relies
    # on ``NaN`` already having become ``None``.
    @field_validator("*", mode="before")
    @classmethod
    def _treat_blanks_as_missing(cls, value: Any) -> Any:
        """Map blank text and the pandas missing markers onto ``None``.

        ``pd.isna`` covers the scalar markers ``None``, ``pd.NA``, ``pd.NaT`` and
        ``NaN``, including ``numpy.datetime64``, ``numpy.float32``, and ``Decimal``
        spellings that identity checks would miss. Literal strings such as ``"NA"``
        are left as-is: the PPR export does not use them. Array-like input raises
        inside the validator, which Pydantic reports as a validation error.
        """
        if isinstance(value, str):
            return value.strip() or None
        # ``bool`` keeps the condition a plain bool for type checkers; an
        # array-like value raises here, which Pydantic reports as invalid input.
        return None if bool(pd.isna(value)) else value

    @classmethod
    def from_record(cls, record: Mapping[str, object] | pd.Series | Self) -> Self:
        """Build the model from one cleaned or raw record, or pass a model through.

        Raises :class:`TypeError` for values that are not record-like, so callers
        can report bad input instead of letting ``dict()`` fail obscurely.
        """
        if isinstance(record, cls):
            return record
        if not isinstance(record, Mapping | pd.Series):
            raise TypeError(f"expected a mapping or Series, got {type(record).__name__}")
        return cls.model_validate(dict(record))

    @property
    def record_id(self) -> str:
        return self.id if self.id is not None else MISSING_RECORD_ID

    @cached_property
    def effective_price_per_sq_m(self) -> float | None:
        """The given price per square metre, or one derived from price and size.

        Cached because scoring reads it from both ``as_feature_record`` and
        :func:`~ireland_property_analysis.anomaly.features.get_record_features`.
        """
        if self.price_per_sq_m is not None:
            return self.price_per_sq_m
        if self.price is None or not self.size_description:
            return None
        try:
            price = adjust_price_for_vat(parse_currency(str(self.price)), bool(self.vat_exclusive))
            return float(derive_price_per_sq_m(price, self.size_description))
        except (ArithmeticError, PropertyRawDataValidationError, TypeError, ValueError):
            return None

    def as_feature_record(self) -> dict[str, object]:
        """Return the five fields the feature pipeline and the evidence check read."""
        return {
            "id": self.id,
            "date_of_sale": self.date_of_sale,
            "county": self.county,
            "price_per_sq_m": self.effective_price_per_sq_m,
            # The feature pipeline treats an unstated flag as full market price.
            "is_full_market_price": True if self.is_full_market_price is None else self.is_full_market_price,
        }


class ScoredRecordResult(TypedDict):
    status: Literal["scored"]
    record_id: str
    snapshot_sha256: str
    fields: dict[str, object]
    scores: dict[str, float]
    thresholds: dict[str, float]
    flags: dict[str, bool]
    models_flagging: int
    reference_context: ReferenceContext
    review_summary: ReviewSummary
    explanation: ExplanationResult | None


class UnscorableRecordResult(TypedDict):
    status: Literal["unscorable"]
    record_id: str
    reason_code: str
    reason: str


class InsufficientEvidenceRecordResult(TypedDict):
    status: Literal["insufficient_evidence"]
    record_id: str
    reason: str


RecordScoreResult = ScoredRecordResult | UnscorableRecordResult | InsufficientEvidenceRecordResult


def unscorable_record(record_id: str, reason_code: str, reason: str) -> UnscorableRecordResult:
    return {"status": "unscorable", "record_id": record_id, "reason_code": reason_code, "reason": reason}


def insufficient_evidence_record(record_id: str, reason: str) -> InsufficientEvidenceRecordResult:
    return {"status": "insufficient_evidence", "record_id": record_id, "reason": reason}


def describe_validation_error(error: ValidationError) -> str:
    """Summarise Pydantic errors as ``field: message`` pairs."""
    return "; ".join(".".join(str(part) for part in issue["loc"]) + f": {issue['msg']}" for issue in error.errors())
