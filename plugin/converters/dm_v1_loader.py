"""DM Schema v1 loader (no conversion needed)."""

from __future__ import annotations

from typing import Any

from ..utils.dm_v1_normalizer import DMV1Normalizer
from .base import BaseConverter


class DMV1Loader(BaseConverter):
    """Loader for DM Schema v1 format (no conversion needed).

    DM Schema v1 files are already in the target format, so this loader
    simply fetches and normalizes the data.
    """

    def convert(
        self,
        primary_file_url: str,
        primary_file_original_name: str,
        data_file_url: str,
        data_file_original_name: str,
        params: dict[str, Any],
    ) -> dict:
        """Load DM Schema v1 format data directly from URL.

        Args:
            primary_file_url: URL of the primary file (not used for DM v1).
            primary_file_original_name: Original name of the primary file.
            data_file_url: URL of the DM v1 JSON file.
            data_file_original_name: Original name of the data file.
            params: Additional parameters (not used for DM v1).

        Returns:
            dict: The loaded and normalized DM v1 data.

        Raises:
            ValueError: If JSON parsing fails.
        """
        try:
            json_data = self.file_manager.download_json(data_file_url)
            normalizer = DMV1Normalizer()
            return normalizer.normalize(json_data)
        except ValueError as e:
            raise ValueError(f"Failed to parse JSON response: {str(e)}")
