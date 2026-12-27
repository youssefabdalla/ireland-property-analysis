from io import BytesIO
from unittest.mock import Mock
from zipfile import ZipFile

from typer.testing import CliRunner

from ireland_property_analysis.cli import download_raw_data as download_raw_data_cli


def test_download_raw_data_command_extracts_csv_to_requested_path(tmp_path, monkeypatch):
    output_path = tmp_path / "nested" / "raw.csv"
    archive_contents = BytesIO()
    with ZipFile(archive_contents, "w") as archive:
        archive.writestr("PPR-ALL.csv", "sale data")

    response = Mock()
    response.iter_content.return_value = [archive_contents.getvalue()]
    get_mock = Mock(return_value=response)
    monkeypatch.setattr(download_raw_data_cli.requests, "get", get_mock)

    result = CliRunner().invoke(
        download_raw_data_cli.app,
        ["--file", str(output_path), "--url", "https://example.test/raw.zip"],
    )

    assert result.exit_code == 0, result.exception
    assert output_path.read_text() == "sale data"
    assert list(output_path.parent.glob("*.zip")) == []
    get_mock.assert_called_once_with("https://example.test/raw.zip", stream=True)


def test_download_raw_data_skips_extraction_when_not_zip(tmp_path, monkeypatch):
    output_path = tmp_path / "raw.csv"
    response = Mock()
    response.iter_content.return_value = [b"sale data"]
    monkeypatch.setattr(download_raw_data_cli.requests, "get", Mock(return_value=response))

    result = CliRunner().invoke(
        download_raw_data_cli.app,
        [
            "--file",
            str(output_path),
            "--url",
            "https://example.test/raw.csv",
            "--no-is-zip",
        ],
    )

    assert result.exit_code == 0, result.exception
    assert output_path.read_bytes() == b"sale data"


def test_download_raw_data_creates_default_output_directories(tmp_path, monkeypatch):
    response = Mock()
    response.iter_content.return_value = [b"csv contents"]
    monkeypatch.setattr(download_raw_data_cli.requests, "get", Mock(return_value=response))
    monkeypatch.setattr(download_raw_data_cli, "find_project_root", lambda: tmp_path)

    download_raw_data_cli.download_raw_data(file="", url="https://example.test/raw.csv", is_zip=False)

    assert (tmp_path / "data" / "raw" / "raw_property_data.csv").read_bytes() == b"csv contents"
