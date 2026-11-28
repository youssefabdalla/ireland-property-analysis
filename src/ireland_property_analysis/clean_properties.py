from ireland_property_analysis.exceptions import PropertyRawDataValidationError
from ireland_property_analysis.ingestion import (
    clean_listing_with_outcome,
    iter_raw_csv_rows,
    parse_raw_property_listing,
    summarize_ingestion_run,
)
from ireland_property_analysis.schema import (
    CleanedPropertyListing,
    IngestionRunReport,
    ListingProcessingOutcome,
)


def clean_properties_data(
    input_file: str,
) -> tuple[IngestionRunReport, list[CleanedPropertyListing]]:
    """
    Clean the property data from the input CSV file.

    Args:
        input_file (str): Path to the input CSV file containing property data.
    returns:
        tuple: A tuple containing the ingestion report and a list of cleaned property listings.
    """
    outcomes = []
    for raw_row in iter_raw_csv_rows(input_file):
        row_number = str(raw_row.get("id", "Unknown"))
        try:
            raw_listing = parse_raw_property_listing(raw_row)
        except PropertyRawDataValidationError as error:
            outcomes.append(
                ListingProcessingOutcome(row_number=row_number, outcome=error)
            )
        else:
            outcomes.append(clean_listing_with_outcome(raw_listing))
    report = summarize_ingestion_run(outcomes)
    cleaned_records = [
        result.outcome
        for result in outcomes
        if isinstance(result.outcome, CleanedPropertyListing)
    ]
    return report, cleaned_records
