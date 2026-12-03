"""Sonar Boundingbox format to DM converter."""

from __future__ import annotations

import uuid
import xml.etree.ElementTree as ET
from typing import Any

from synapse_sdk.utils.converters.dm.to_v1 import DMV2ToV1Converter

from .base import BaseConverter


class SonarConverter(BaseConverter):
    """Converter for Sonar Boundingbox format annotations."""

    def convert(
        self,
        primary_file_url: str,
        primary_file_original_name: str,
        data_file_url: str,
        data_file_original_name: str,
        params: dict[str, Any],
    ) -> dict:
        """Convert Sonar Boundingbox format annotation to DM v1 format.

        Args:
            primary_file_url: URL of the image file.
            primary_file_original_name: Original name of the image file.
            data_file_url: URL of the Sonar annotation file (XML).
            data_file_original_name: Original name of the annotation file.
            params: Additional parameters (not used for Sonar).

        Returns:
            dict: The converted data in DM v1 format.
        """
        xml_content = self.file_manager.download_text(data_file_url)
        dm_v2_data = self._parse_sonar_xml(xml_content)
        converter = DMV2ToV1Converter()
        return converter.convert(dm_v2_data)

    def _parse_sonar_xml(self, xml_content: str) -> dict[str, Any]:
        """Parse Sonar Boundingbox XML and produce DM v2 intermediate structure.

        Args:
            xml_content: Raw XML string.

        Returns:
            dict: DM v2 format with images[].bounding_box[] entries.
        """
        root = ET.fromstring(xml_content)

        bounding_boxes = []
        for obj_elem in root.findall("object"):
            name = obj_elem.findtext("name", "")

            bndbox_elem = obj_elem.find("bndbox")
            if bndbox_elem is None:
                continue

            xmin = int(bndbox_elem.findtext("xmin", "0"))
            ymin = int(bndbox_elem.findtext("ymin", "0"))
            xmax = int(bndbox_elem.findtext("xmax", "0"))
            ymax = int(bndbox_elem.findtext("ymax", "0"))

            bounding_boxes.append({
                "id": uuid.uuid4().hex[:10],
                "classification": name,
                "attrs": [],
                "data": [xmin, ymin, xmax - xmin, ymax - ymin],
            })

        return {"images": [{"bounding_box": bounding_boxes}]}
