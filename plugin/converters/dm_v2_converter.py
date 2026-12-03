"""DM Schema v2 to DM v1 converter."""

from __future__ import annotations

from typing import Any

from synapse_sdk.utils.converters.dm.to_v1 import DMV2ToV1Converter

from .base import BaseConverter


class DMV2Converter(BaseConverter):
    """Converter for DM Schema v2 format to DM v1."""

    def convert(
        self,
        primary_file_url: str,
        primary_file_original_name: str,
        data_file_url: str,
        data_file_original_name: str,
        params: dict[str, Any],
    ) -> dict:
        """Convert DM Schema v2 format to DM v1 format.

        Args:
            primary_file_url: URL of the primary file (not used for DM v2).
            primary_file_original_name: Original name of the primary file.
            data_file_url: URL of the DM v2 JSON file.
            data_file_original_name: Original name of the data file.
            params: Additional parameters (not used for DM v2).

        Returns:
            dict: The converted data in DM v1 format.
        """
        json_data = self.file_manager.download_json(data_file_url)

        dm_v2_to_v1_converter = DMV2ToV1Converter()
        return dm_v2_to_v1_converter.convert(json_data)
