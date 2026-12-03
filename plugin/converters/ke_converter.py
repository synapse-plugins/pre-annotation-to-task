"""Korean Air (KE) time-series label format to DM v1 converter."""

from __future__ import annotations

from typing import Any

from synapse_sdk.utils.converters.dm import build_timestamp_index, convert_ke_to_v1

from .base import BaseConverter


class KEConverter(BaseConverter):
    """Converter for Korean Air (KE) time-series label annotations.

    KE labels mark each flight phase as a ``labels[]`` segment keyed by the
    telemetry CSV *row index* (``start_row`` / ``end_row``). DM schema v1 expects
    ``time_range`` annotations whose ``section.{start,end}`` live on the CSV time
    axis, so the primary CSV supplies the row→timestamp mapping. The heavy lifting
    (row↔timestamp bridge, ``time_range`` document build) lives in the SDK
    (``synapse_sdk.utils.converters.dm.ke``); this converter only wires the plugin's
    file URLs to it.
    """

    def convert(
        self,
        primary_file_url: str,
        primary_file_original_name: str,
        data_file_url: str,
        data_file_original_name: str,
        params: dict[str, Any],
    ) -> dict:
        """Convert a KE label JSON into DM v1 format.

        Args:
            primary_file_url: URL of the telemetry CSV (the primary file).
            primary_file_original_name: Original name of the primary file.
            data_file_url: URL of the KE label JSON.
            data_file_original_name: Original name of the annotation file.
            params: Pre-processor params. Optional keys:
                - ``timestamp_column`` (str): CSV time-axis column. Default ``timestamp``.
                - ``media_key`` (str): annotator media key. Default ``data_1``.

        Returns:
            dict: The converted data in DM v1 format.

        Raises:
            ValueError: If the KE JSON cannot be parsed.
        """
        timestamp_column = params.get("timestamp_column", "timestamp")
        media_key = params.get("media_key", "data_1")

        try:
            ke_json = self.file_manager.download_json(data_file_url)
        except ValueError as e:
            raise ValueError(f"Failed to parse KE JSON response: {str(e)}")

        # Fetch the primary CSV to a temp file so the SDK can index its
        # ``timestamp`` column (row → time value) for the section mapping.
        with self.file_manager.temp_context() as temp_dir:
            csv_path = self.file_manager.download(primary_file_url, temp_dir)
            timestamps = build_timestamp_index(csv_path, timestamp_column)

        return convert_ke_to_v1(ke_json, timestamps, media_key=media_key)
