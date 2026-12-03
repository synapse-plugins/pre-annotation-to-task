"""Tests for the Korean Air (KE) time-series label converter."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from plugin.converters.ke_converter import KEConverter

KE_JSON = {
    "kind": "integrated",
    "labels": [
        {"index": 1, "class": "이륙", "start_row": 0, "end_row": 2},
        {"index": 2, "class": "순항", "start_row": 2, "end_row": 3},
    ],
}

CSV_TEXT = "timestamp,vehicle_gps_position_lat\n174000,37.5\n274000,37.5\n370000,37.5\n468000,37.5\n"


@pytest.fixture
def file_manager(tmp_path):
    """FileManager stub: download_json → KE JSON, download → a real CSV file."""
    fm = MagicMock()
    fm.download_json.return_value = KE_JSON

    csv_path = tmp_path / "flight.csv"
    csv_path.write_text(CSV_TEXT, encoding="utf-8-sig")

    class _TempCtx:
        def __enter__(self):
            return tmp_path

        def __exit__(self, *exc):
            return False

    fm.temp_context.return_value = _TempCtx()
    fm.download.return_value = csv_path
    return fm


def test_ke_converter_produces_dm_v1_time_range(file_manager):
    converter = KEConverter(file_manager)
    out = converter.convert("csv_url", "flight.csv", "json_url", "labels.json", {})

    # DM v1 shape keyed by the default media key.
    assert set(out) == {
        "assignmentId",
        "extra",
        "annotations",
        "annotationsData",
        "relations",
        "annotationGroups",
    }
    anns = out["annotations"]["data_1"]
    assert [a["tool"] for a in anns] == ["time_range", "time_range"]
    assert [a["classification"]["class"] for a in anns] == ["이륙", "순항"]
    assert "label" in anns[0]

    # Row indices mapped to the CSV timestamp column values.
    data = out["annotationsData"]["data_1"]
    assert data[0]["section"] == {"start": 174000, "end": 370000}
    assert data[1]["section"] == {"start": 370000, "end": 468000}


def test_ke_converter_respects_custom_media_key(file_manager):
    converter = KEConverter(file_manager)
    out = converter.convert("csv_url", "flight.csv", "json_url", "labels.json", {"media_key": "data_2"})
    assert "data_2" in out["annotations"]
    assert out["extra"] == {"data_2": {}}


def test_ke_converter_uses_timestamp_column_param(file_manager, tmp_path):
    # Primary column named differently; converter must pick it up from params.
    csv_path = tmp_path / "flight.csv"
    csv_path.write_text("t_us,lat\n10,1\n20,1\n30,1\n", encoding="utf-8-sig")
    file_manager.download.return_value = csv_path
    file_manager.download_json.return_value = {"labels": [{"class": "x", "start_row": 0, "end_row": 2}]}

    converter = KEConverter(file_manager)
    out = converter.convert("csv_url", "f.csv", "json_url", "l.json", {"timestamp_column": "t_us"})
    assert out["annotationsData"]["data_1"][0]["section"] == {"start": 10, "end": 30}


def test_ke_converter_raises_on_bad_json(file_manager):
    file_manager.download_json.side_effect = ValueError("bad json")
    converter = KEConverter(file_manager)
    with pytest.raises(ValueError, match="Failed to parse KE JSON"):
        converter.convert("csv_url", "f.csv", "json_url", "l.json", {})


def test_ke_converter_downloads_primary_into_temp_dir(file_manager):
    converter = KEConverter(file_manager)
    converter.convert("csv_url", "flight.csv", "json_url", "labels.json", {})
    # primary CSV is fetched (for the timestamp index), not just the JSON.
    file_manager.download.assert_called_once()
    args = file_manager.download.call_args[0]
    assert args[0] == "csv_url"
    assert isinstance(args[1], Path)
