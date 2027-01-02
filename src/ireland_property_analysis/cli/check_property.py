import json
from pathlib import Path
from typing import Any

import typer

from ireland_property_analysis.anomaly.features import default_cleaned_records_file
from ireland_property_analysis.anomaly.metadata import DEFAULT_MODEL_METADATA_FILE
from ireland_property_analysis.anomaly.schemas import RecordScoreResult
from ireland_property_analysis.anomaly.scoring import score_record
from ireland_property_analysis.anomaly.training import DEFAULT_MODEL_FILE

app = typer.Typer()


def _json_type_name(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _read_input_record(input_json: str) -> dict[str, Any]:
    path = Path(input_json)
    if not path.exists():
        raise typer.BadParameter(f"Input JSON file not found: {path}")
    if not path.is_file():
        raise typer.BadParameter(f"Input JSON path is not a file: {path}")
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise typer.BadParameter(f"Could not read input JSON file {path}: {error}") from error

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as error:
        raise typer.BadParameter(f"Invalid JSON in {path}: {error}") from error

    if not isinstance(data, dict):
        raise typer.BadParameter(
            f"Input JSON must contain a single JSON object, got {_json_type_name(data)} in {path}."
        )
    return data


def _format_price(price: float) -> str:
    return f"€{price:,.2f}"


def _render_detectors(result: RecordScoreResult) -> list[str]:
    scores = result["scores"]
    thresholds = result["thresholds"]
    flags = result["flags"]
    detector_width = max(len("Detector"), *(len(name) for name in scores))
    score_width = max(len("Score"), *(len(f"{score:.6f}") for score in scores.values()))
    threshold_width = max(len("Threshold"), *(len(f"{threshold:.6f}") for threshold in thresholds.values()))

    lines = [
        "Detectors:",
        f"  {'Detector':<{detector_width}}  {'Score':>{score_width}}  {'Threshold':>{threshold_width}}  Flag",
    ]
    for name, score in scores.items():
        lines.append(
            f"  {name:<{detector_width}}  {score:>{score_width}.6f}  "
            f"{thresholds[name]:>{threshold_width}.6f}  {'yes' if flags[name] else 'no'}"
        )
    return lines


def _render_reference_context(result: RecordScoreResult) -> list[str]:
    context = result["reference_context"]
    summary = result["review_summary"]
    lines = ["Reference context (model baseline, not a valuation):"]

    year_note = ""
    if context["year_clamped"]:
        year_note = (
            f" (input year outside training range "
            f"{context['training_year_range'][0]}–{context['training_year_range'][1]}; clamped)"
        )
    lines.append(f"  reference_year_used: {context['reference_year_used']}{year_note}")
    lines.append(
        f"  typical_reference_price_per_sq_m: {_format_price(context['typical_reference_price_per_sq_m'])} "
        f"({context['direction']}, {context['percent_diff_from_typical']:+.1f}% vs typical, "
        f"{context['multiple_of_typical']:.2f}x)"
    )

    price_range = context["unflagged_price_range_per_sq_m"]
    if price_range is None:
        lines.append("  unflagged_price_range_per_sq_m: none (baseline midpoint is flagged)")
    else:
        lines.append(
            f"  unflagged_price_range_per_sq_m: {_format_price(price_range[0])} – "
            f"{_format_price(price_range[1])} (0 of 4 checks flagged)"
        )

    lines.append(
        f"  comparable PPR cohort: {context['cohort_label']} (n={context['cohort_sample_size']}), "
        f"median {_format_price(context['cohort_median_price_per_sq_m'])}, "
        f"p10–p90 {_format_price(context['cohort_p10_price_per_sq_m'])} – "
        f"{_format_price(context['cohort_p90_price_per_sq_m'])}, "
        f"input at ~{context['cohort_price_percentile']:.0f}th percentile"
    )
    lines.append(
        f"  review signal: {summary['checks_flagged']} of {summary['checks_total']} checks flagged "
        f"({summary['agreement_band']} agreement)"
    )
    if summary["not_full_market_price"]:
        lines.append("  note: record is marked not full market price")
    lines.extend(f"  caveat: {caveat}" for caveat in summary["price_derivation_caveats"])
    lines.append(f"  policy: {context['policy_note']}")
    return lines


def _render_human(result: RecordScoreResult) -> str:
    record_id = result["record_id"]
    if result["status"] != "scored":
        return f"Status: {result['status']} (record {record_id})\nReason: {result['reason']}"

    lines = [
        f"Status: scored (record {record_id}, {result['models_flagging']} of {len(result['flags'])} detectors flagged)",
        "Cited fields:",
        *(f"  {field}: {value}" for field, value in result["fields"].items()),
        *_render_detectors(result),
        *_render_reference_context(result),
    ]

    explanation = result["explanation"]
    if explanation is None:
        lines.append("Explanation: none (no detector flagged this record)")
    elif explanation["status"] == "ok":
        lines.extend(["Explanation:", f"  {explanation['explanation']}"])
    else:
        lines.append(f"Explanation: insufficient_evidence: {explanation['reason']}")
    return "\n".join(lines)


@app.command()
def check_property(
    input_json: str = typer.Option(
        ...,
        "--input-json",
        help="Path to a JSON file containing one property record.",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Print the full scoring result as JSON instead of the human summary.",
    ),
    models_file: str = typer.Option(
        help="Path to the joblib file containing the fitted models.",
        default=str(DEFAULT_MODEL_FILE),
    ),
    metadata_file: str = typer.Option(
        help="Path to model metadata containing the cleaned snapshot training hash.",
        default=str(DEFAULT_MODEL_METADATA_FILE),
    ),
    cleaned_file: str = typer.Option(
        help="Path to the cleaned property Parquet file used as the reference snapshot.",
        default=str(default_cleaned_records_file),
    ),
) -> None:
    record = _read_input_record(input_json)
    result = score_record(
        record,
        models_file=models_file,
        cleaned_file=cleaned_file,
        metadata_file=metadata_file,
    )

    if json_output:
        typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        typer.echo(_render_human(result))

    if result["status"] != "scored":
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
