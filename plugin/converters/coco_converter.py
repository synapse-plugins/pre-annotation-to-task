"""COCO format to DM converter."""

from __future__ import annotations

from typing import Any

from synapse_sdk.utils.converters.coco.to_dm import COCOToDMConverter
from synapse_sdk.utils.converters.dm.to_v1 import DMV2ToV1Converter

from .base import BaseConverter


class COCOConverter(BaseConverter):
    """Converter for COCO format annotations."""

    def convert(
        self,
        primary_file_url: str,
        primary_file_original_name: str,
        data_file_url: str,
        data_file_original_name: str,
        params: dict[str, Any],
    ) -> dict:
        """Convert COCO format annotation to DM v1 format.

        Args:
            primary_file_url: URL of the image file.
            primary_file_original_name: Original name of the image file.
            data_file_url: URL of the COCO annotation file (JSON).
            data_file_original_name: Original name of the annotation file.
            params: Additional parameters (not used for COCO).

        Returns:
            dict: The converted data in DM v1 format.
        """
        with self.file_manager.temp_context() as temp_path:
            # Download primary file (image)
            primary_path = self.file_manager.download(
                primary_file_url, temp_path / "images"
            )

            # Download annotation file content as JSON
            data_content = self.file_manager.download_json(data_file_url)

            # Convert using COCO converter
            converter = COCOToDMConverter(str(temp_path), False, True)

            with open(primary_path, "r") as f:
                result = converter.convert_single_file(
                    data_content, f, primary_file_original_name
                )

        # Convert to DM v1 format
        dm_v2_to_v1_converter = DMV2ToV1Converter()
        return dm_v2_to_v1_converter.convert(result["dm_json"])
