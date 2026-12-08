"""Tests for InferenceParamsBuilderRegistry."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from plugin.inference_params.default_builder import DefaultInferenceParamsBuilder
from plugin.inference_params.yoloe_builder import YOLOEInferenceParamsBuilder
from plugin.inference_params_registry import InferenceParamsBuilderRegistry


@pytest.fixture()
def mock_file_manager():
    return MagicMock()


class TestInferenceParamsBuilderRegistry:
    """Tests for InferenceParamsBuilderRegistry."""

    def test_get_builder_none_returns_default(self, mock_file_manager):
        """get_builder(None) → DefaultInferenceParamsBuilder 반환."""
        builder = InferenceParamsBuilderRegistry.get_builder(None, mock_file_manager)
        assert isinstance(builder, DefaultInferenceParamsBuilder)

    def test_get_builder_unknown_code_returns_default(self, mock_file_manager):
        """미등록 code → DefaultInferenceParamsBuilder 폴백."""
        builder = InferenceParamsBuilderRegistry.get_builder("unknown_code", mock_file_manager)
        assert isinstance(builder, DefaultInferenceParamsBuilder)

    @pytest.mark.parametrize("code", ["yoloe", "lig-yoloe"])
    def test_get_builder_yoloe_returns_yoloe_builder(self, mock_file_manager, code):
        """get_builder('yoloe'·'lig-yoloe') → YOLOEInferenceParamsBuilder 반환."""
        builder = InferenceParamsBuilderRegistry.get_builder(code, mock_file_manager)
        assert isinstance(builder, YOLOEInferenceParamsBuilder)

    def test_get_builder_passes_file_manager(self, mock_file_manager):
        """get_builder가 file_manager를 builder에 전달."""
        builder = InferenceParamsBuilderRegistry.get_builder("yoloe", mock_file_manager)
        assert builder.file_manager is mock_file_manager

    def test_supported_codes_includes_yoloe(self):
        """supported_codes()에 'yoloe' 포함."""
        codes = InferenceParamsBuilderRegistry.supported_codes()
        assert "yoloe" in codes

    def test_supported_codes_returns_list(self):
        """supported_codes() → list 반환."""
        codes = InferenceParamsBuilderRegistry.supported_codes()
        assert isinstance(codes, list)


_PRIMARY_URL = "http://example.com/image.jpg"
_PRIMARY_NAME = "image.jpg"
_DATA_FILES: list = []

_SAMPLE_XML = """\
<annotation>
  <object>
    <name>person</name>
    <bndbox>
      <xmin>100</xmin>
      <ymin>200</ymin>
      <xmax>150</xmax>
      <ymax>280</ymax>
    </bndbox>
  </object>
  <object>
    <name>car</name>
    <bndbox>
      <xmin>10</xmin>
      <ymin>20</ymin>
      <xmax>110</xmax>
      <ymax>120</ymax>
    </bndbox>
  </object>
</annotation>
"""


class TestDefaultInferenceParamsBuilder:
    """Tests for DefaultInferenceParamsBuilder."""

    def test_build_returns_base_payload_unchanged(self, mock_file_manager):
        """DefaultInferenceParamsBuilder.build() → base_payload 그대로 반환."""
        builder = DefaultInferenceParamsBuilder(mock_file_manager)
        base_payload = {"image_path": _PRIMARY_URL, "threshold": 0.5}
        result = builder.build(base_payload, _PRIMARY_URL, _PRIMARY_NAME, _DATA_FILES)
        assert result == base_payload

    def test_build_with_pre_processor_config(self, mock_file_manager):
        """pre_processor_config 전달 시에도 base_payload 그대로 반환."""
        builder = DefaultInferenceParamsBuilder(mock_file_manager)
        base_payload = {"image_path": _PRIMARY_URL}
        config = {"code": "default_yolo", "data_type": "image"}
        result = builder.build(
            base_payload, _PRIMARY_URL, _PRIMARY_NAME, _DATA_FILES,
            pre_processor_config=config,
        )
        assert result == base_payload


class TestYOLOEInferenceParamsBuilder:
    """Tests for YOLOEInferenceParamsBuilder."""

    def test_build_with_xml_data_files(self, mock_file_manager):
        """XML data_files가 있으면 prompt_info에 bbox 포함."""
        mock_file_manager.download_text.return_value = _SAMPLE_XML
        builder = YOLOEInferenceParamsBuilder(mock_file_manager)
        base_payload = {"image_path": _PRIMARY_URL, "threshold": 0.5}
        data_files = [
            {"url": "http://example.com/anno.xml", "file_name": "anno.xml"},
        ]

        result = builder.build(base_payload, _PRIMARY_URL, _PRIMARY_NAME, data_files)

        assert "prompt_type" not in result
        assert result["prompt_info"]["prompt_type"] == "visual"
        bboxes = result["prompt_info"]["prompt"]["images"][0]["bounding_box"]
        assert len(bboxes) == 2
        assert bboxes[0]["classification"] == "person"
        assert bboxes[0]["data"] == [100, 200, 50, 80]
        assert bboxes[1]["classification"] == "car"
        assert bboxes[1]["data"] == [10, 20, 100, 100]
        # base_payload 항목도 유지
        assert result["image_path"] == _PRIMARY_URL
        assert result["threshold"] == 0.5

    def test_build_no_xml_returns_empty_bboxes(self, mock_file_manager):
        """XML 파일 없으면 빈 bounding_box 반환."""
        builder = YOLOEInferenceParamsBuilder(mock_file_manager)
        base_payload = {"image_path": _PRIMARY_URL}
        data_files = [
            {"url": "http://example.com/data.json", "file_name": "data.json"},
        ]

        result = builder.build(base_payload, _PRIMARY_URL, _PRIMARY_NAME, data_files)

        assert "prompt_type" not in result
        bboxes = result["prompt_info"]["prompt"]["images"][0]["bounding_box"]
        assert bboxes == []
        mock_file_manager.download_text.assert_not_called()

    def test_build_multiple_xml_files_merges_bboxes(self, mock_file_manager):
        """여러 XML 파일의 bbox를 하나의 리스트로 합침."""
        xml_single = """\
<annotation>
  <object>
    <name>dog</name>
    <bndbox><xmin>0</xmin><ymin>0</ymin><xmax>50</xmax><ymax>50</ymax></bndbox>
  </object>
</annotation>
"""
        mock_file_manager.download_text.side_effect = [_SAMPLE_XML, xml_single]
        builder = YOLOEInferenceParamsBuilder(mock_file_manager)
        base_payload = {"image_path": _PRIMARY_URL}
        data_files = [
            {"url": "http://example.com/a.xml", "file_name": "a.xml"},
            {"url": "http://example.com/b.xml", "file_name": "b.xml"},
        ]

        result = builder.build(base_payload, _PRIMARY_URL, _PRIMARY_NAME, data_files)

        bboxes = result["prompt_info"]["prompt"]["images"][0]["bounding_box"]
        assert len(bboxes) == 3  # 2 from _SAMPLE_XML + 1 from xml_single

    def test_build_skips_non_xml_files(self, mock_file_manager):
        """XML이 아닌 파일은 무시."""
        mock_file_manager.download_text.return_value = _SAMPLE_XML
        builder = YOLOEInferenceParamsBuilder(mock_file_manager)
        base_payload = {"image_path": _PRIMARY_URL}
        data_files = [
            {"url": "http://example.com/data.json", "file_name": "data.json"},
            {"url": "http://example.com/anno.xml", "file_name": "anno.xml"},
            {"url": "http://example.com/img.png", "file_name": "img.png"},
        ]

        result = builder.build(base_payload, _PRIMARY_URL, _PRIMARY_NAME, data_files)

        mock_file_manager.download_text.assert_called_once_with("http://example.com/anno.xml")
        bboxes = result["prompt_info"]["prompt"]["images"][0]["bounding_box"]
        assert len(bboxes) == 2

    def test_build_empty_data_files(self, mock_file_manager):
        """빈 data_files → 빈 bounding_box."""
        builder = YOLOEInferenceParamsBuilder(mock_file_manager)
        base_payload = {"image_path": _PRIMARY_URL}

        result = builder.build(base_payload, _PRIMARY_URL, _PRIMARY_NAME, [])

        bboxes = result["prompt_info"]["prompt"]["images"][0]["bounding_box"]
        assert bboxes == []

    def test_bbox_has_required_keys(self, mock_file_manager):
        """각 bbox에 id, classification, attrs, data 키 포함."""
        mock_file_manager.download_text.return_value = _SAMPLE_XML
        builder = YOLOEInferenceParamsBuilder(mock_file_manager)
        base_payload = {"image_path": _PRIMARY_URL}
        data_files = [
            {"url": "http://example.com/anno.xml", "file_name": "anno.xml"},
        ]

        result = builder.build(base_payload, _PRIMARY_URL, _PRIMARY_NAME, data_files)

        bbox = result["prompt_info"]["prompt"]["images"][0]["bounding_box"][0]
        assert set(bbox.keys()) == {"id", "classification", "attrs", "data"}
        assert isinstance(bbox["id"], str)
        assert bbox["attrs"] == []
