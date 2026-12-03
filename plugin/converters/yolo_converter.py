"""YOLO format to DM converter."""

from __future__ import annotations

from typing import Any

from synapse_sdk.utils.converters.dm.to_v1 import DMV2ToV1Converter
from synapse_sdk.utils.converters.yolo.to_dm import YOLOToDMConverter

from .base import BaseConverter


class YOLOConverter(BaseConverter):
    """Converter for YOLO format annotations."""

    def convert(
        self,
        primary_file_url: str,
        primary_file_original_name: str,
        data_file_url: str,
        data_file_original_name: str,
        params: dict[str, Any],
    ) -> dict:
        """Convert YOLO format annotation to DM v1 format.

        Args:
            primary_file_url: URL of the image file.
            primary_file_original_name: Original name of the image file.
            data_file_url: URL of the YOLO annotation file (.txt).
            data_file_original_name: Original name of the annotation file.
            params: Must contain 'yolo_class_names' (comma-separated string).

        Returns:
            dict: The converted data in DM v1 format.
        """
        class_names = self._parse_class_names(params.get("yolo_class_names", ""))

        with self.file_manager.temp_context() as temp_path:
            # Download primary file (image)
            primary_path = self.file_manager.download(
                primary_file_url, temp_path / "images"
            )

            # Download annotation file content
            data_content = self.file_manager.download_text_lines(data_file_url)

            # Convert using YOLO converter
            converter = YOLOToDMConverter(
                root_dir=str(temp_path),
                is_categorized=False,
                is_single_conversion=True,
                class_names=class_names,
            )

            with open(primary_path, "r") as f:
                result = converter.convert_single_file(data_content, f)

        # Convert to DM v1 format
        dm_v2_to_v1_converter = DMV2ToV1Converter()
        return dm_v2_to_v1_converter.convert(result["dm_json"])

    def _parse_class_names(self, class_names_str: str) -> list[str]:
        """Parse comma-separated class names string.

        Args:
            class_names_str: Comma-separated class names.

        Returns:
            list[str]: List of class names.
        """
        if not class_names_str:
            return []
        return class_names_str.replace(" ", "").split(",")
