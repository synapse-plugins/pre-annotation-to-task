"""YOLOE inference params builder."""

from __future__ import annotations

import uuid
import xml.etree.ElementTree as ET
from typing import Any

from .base import BaseInferenceParamsBuilder


class YOLOEInferenceParamsBuilder(BaseInferenceParamsBuilder):
    """Builder for YOLOE plugin inference params.

    Parses XML annotation files from data_files to construct prompt_info
    with visual bounding box prompts for YOLOE inference.
    """

    def build(
        self,
        base_payload: dict[str, Any],
        primary_file_url: str,
        primary_file_name: str | None,
        data_files: list[dict[str, Any]],
        *,
        pre_processor_params: dict[str, Any] | None = None,
        pre_processor_config: dict[str, Any] | None = None,
        task_data: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return YOLOE payload with prompt_info from XML data files.

        Extracts bounding box annotations from XML files in data_files
        and constructs a visual prompt_info payload.
        """
        bounding_boxes = self._extract_bboxes_from_data_files(data_files)
        prompt_info = {
            "prompt_type": "visual",
            "prompt": {"images": [{"bounding_box": bounding_boxes}]},
        }
        return {**base_payload, "prompt_info": prompt_info}

    def _extract_bboxes_from_data_files(
        self, data_files: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Extract bounding boxes from XML files in data_files.

        Args:
            data_files: Non-primary file info list, each with url, file_name,
                specification_name.

        Returns:
            list: Merged bounding box entries from all XML files.
        """
        bounding_boxes: list[dict[str, Any]] = []
        xml_files = [
            f for f in data_files
            if (f.get("file_name") or "").endswith(".xml")
        ]
        for xml_file in xml_files:
            xml_content = self.file_manager.download_text(xml_file["url"])
            bounding_boxes.extend(self._parse_xml_bboxes(xml_content))
        return bounding_boxes

    def _parse_xml_bboxes(self, xml_content: str) -> list[dict[str, Any]]:
        """Parse Sonar-style XML and extract bounding box entries.

        Args:
            xml_content: Raw XML string with <object>/<bndbox> elements.

        Returns:
            list: Bounding box dicts with id, classification, attrs, data.
        """
        root = ET.fromstring(xml_content)
        bboxes: list[dict[str, Any]] = []
        for obj_elem in root.findall("object"):
            name = obj_elem.findtext("name", "")
            bndbox_elem = obj_elem.find("bndbox")
            if bndbox_elem is None:
                continue
            xmin = int(bndbox_elem.findtext("xmin", "0"))
            ymin = int(bndbox_elem.findtext("ymin", "0"))
            xmax = int(bndbox_elem.findtext("xmax", "0"))
            ymax = int(bndbox_elem.findtext("ymax", "0"))
            bboxes.append({
                "id": uuid.uuid4().hex[:10],
                "classification": name,
                "attrs": [],
                "data": [xmin, ymin, xmax - xmin, ymax - ymin],
            })
        return bboxes
