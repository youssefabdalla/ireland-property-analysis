from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import requests
import typer

from ireland_property_analysis.utils import find_project_root

app = typer.Typer()
DEFAULT_RAW_FILE = find_project_root() / "data" / "raw" / "raw_property_data.csv"
DEFAULT_DOWNLOAD_URL = (
    "https://www.propertypriceregister.ie/website/npsra/ppr/npsra-ppr.nsf/Downloads/PPR-ALL.zip/$FILE/PPR-ALL.zip"
)


@app.command()
def download_raw_data(
    file: str = typer.Option(
        help="File path and name to save the downloaded raw property data.",
        default=str(DEFAULT_RAW_FILE),
    ),
    url: str = typer.Option(
        help="URL to download the raw property data from.",
        default=DEFAULT_DOWNLOAD_URL,
    ),
    is_zip: bool = typer.Option(
        True,
        "--is-zip/--no-is-zip",
        help="Extract the downloaded ZIP archive before saving the CSV.",
    ),
) -> None:
    """
    Download raw property data from the source.
    """
    output_path = Path(file) if file else find_project_root() / "data" / "raw" / "raw_property_data.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    response = requests.get(url, stream=True)
    response.raise_for_status()

    archive_path: Path | None = None
    if is_zip:
        with NamedTemporaryFile(dir=output_path.parent, suffix=".zip", delete=False) as archive_file:
            archive_path = Path(archive_file.name)

    download_path = archive_path if archive_path is not None else output_path
    try:
        with download_path.open("wb") as target_file:
            for chunk in response.iter_content(chunk_size=8192):
                target_file.write(chunk)

        if is_zip:
            with ZipFile(download_path) as archive:
                csv_file = next(
                    member
                    for member in archive.infolist()
                    if not member.is_dir() and Path(member.filename).suffix.lower() == ".csv"
                )

                with archive.open(csv_file) as source_file, output_path.open("wb") as target_file:
                    copyfileobj(source_file, target_file)
    finally:
        if archive_path is not None:
            archive_path.unlink(missing_ok=True)

    typer.echo(f"Downloaded raw property data to {output_path}")


if __name__ == "__main__":
    app()
