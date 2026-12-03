"""Tests for Sonar Boundingbox converter."""

from __future__ import annotations

from unittest.mock import MagicMock
from xml.etree.ElementTree import ParseError

import pytest

from plugin.converters.sonar_converter import SonarConverter

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SINGLE_OBJECT_XML = """\
<?xml version='1.0' encoding='utf-8'?>
<annotation>
  <buried>50</buried>
  <background>sand</background>
  <sonar>sas</sonar>
  <filename>img_1259.png</filename>
  <size>
      <width>6667</width>
      <height>1592</height>
      <depth>3</depth>
  </size>
  <segmented>0</segmented>
  <object>
      <name>TypeB</name>
      <pose>Unspecified</pose>
      <truncated>0</truncated>
      <difficult>0</difficult>
      <occluded>0</occluded>
      <confidence>1.0</confidence>
      <bndbox>
        <xmin>1916</xmin>
        <ymin>881</ymin>
        <xmax>1957</xmax>
        <ymax>904</ymax>
      </bndbox>
  </object>
</annotation>"""

MULTIPLE_OBJECTS_XML = """\
<?xml version='1.0' encoding='utf-8'?>
<annotation>
  <buried>30</buried>
  <background>rock</background>
  <sonar>sss</sonar>
  <filename>img_0001.png</filename>
  <size>
      <width>1920</width>
      <height>1080</height>
      <depth>3</depth>
  </size>
  <segmented>0</segmented>
  <object>
      <name>TypeA</name>
      <pose>Unspecified</pose>
      <truncated>0</truncated>
      <difficult>0</difficult>
      <occluded>0</occluded>
      <confidence>0.9</confidence>
      <bndbox>
        <xmin>100</xmin>
        <ymin>200</ymin>
        <xmax>300</xmax>
        <ymax>400</ymax>
      </bndbox>
  </object>
  <object>
      <name>TypeC</name>
      <pose>Unspecified</pose>
      <truncated>0</truncated>
      <difficult>1</difficult>
      <occluded>1</occluded>
      <confidence>0.75</confidence>
      <bndbox>
        <xmin>500</xmin>
        <ymin>600</ymin>
        <xmax>700</xmax>
        <ymax>800</ymax>
      </bndbox>
  </object>
</annotation>"""

NO_OBJECTS_XML = """\
<?xml version='1.0' encoding='utf-8'?>
<annotation>
  <buried>10</buried>
  <background>mud</background>
  <sonar>sas</sonar>
  <filename>img_empty.png</filename>
  <size>
      <width>640</width>
      <height>480</height>
      <depth>3</depth>
  </size>
  <segmented>0</segmented>
</annotation>"""

OBJECT_WITHOUT_BNDBOX_XML = """\
<?xml version='1.0' encoding='utf-8'?>
<annotation>
  <filename>img_no_bbox.png</filename>
  <size>
      <width>640</width>
      <height>480</height>
      <depth>3</depth>
  </size>
  <object>
      <name>TypeX</name>
      <pose>Unspecified</pose>
      <truncated>0</truncated>
      <difficult>0</difficult>
  </object>
</annotation>"""

MIXED_OBJECTS_XML = """\
<?xml version='1.0' encoding='utf-8'?>
<annotation>
  <filename>img_mixed.png</filename>
  <size>
      <width>640</width>
      <height>480</height>
      <depth>3</depth>
  </size>
  <object>
      <name>WithBox</name>
      <bndbox>
        <xmin>10</xmin>
        <ymin>20</ymin>
        <xmax>30</xmax>
        <ymax>40</ymax>
      </bndbox>
  </object>
  <object>
      <name>WithoutBox</name>
      <pose>Unspecified</pose>
  </object>
  <object>
      <name>AlsoWithBox</name>
      <bndbox>
        <xmin>50</xmin>
        <ymin>60</ymin>
        <xmax>70</xmax>
        <ymax>80</ymax>
      </bndbox>
  </object>
</annotation>"""

INVALID_XML = "this is not xml at all <><><>"


@pytest.fixture
def file_manager():
    return MagicMock()


@pytest.fixture
def converter(file_manager):
    return SonarConverter(file_manager)


# ===========================================================================
# 7.1 단위 테스트: XML 파싱
# ===========================================================================


class TestParseSonarXml:
    """Tests for SonarConverter._parse_sonar_xml()."""

    def test_single_object(self, converter):
        """정상 XML (단일 object) → bounding_box 1개 생성."""
        result = converter._parse_sonar_xml(SINGLE_OBJECT_XML)

        assert "images" in result
        assert len(result["images"]) == 1

        bboxes = result["images"][0]["bounding_box"]
        assert len(bboxes) == 1

        bbox = bboxes[0]
        assert bbox["classification"] == "TypeB"
        assert bbox["attrs"] == []
        assert len(bbox["id"]) == 10

    def test_multiple_objects(self, converter):
        """정상 XML (복수 object) → 각각의 bounding_box 생성."""
        result = converter._parse_sonar_xml(MULTIPLE_OBJECTS_XML)

        bboxes = result["images"][0]["bounding_box"]
        assert len(bboxes) == 2

        classifications = [b["classification"] for b in bboxes]
        assert classifications == ["TypeA", "TypeC"]

    def test_no_objects(self, converter):
        """빈 XML (object 없음) → 빈 bounding_box 리스트 반환."""
        result = converter._parse_sonar_xml(NO_OBJECTS_XML)

        bboxes = result["images"][0]["bounding_box"]
        assert bboxes == []

    def test_object_without_bndbox_is_skipped(self, converter):
        """bndbox 없는 object → 해당 object 무시."""
        result = converter._parse_sonar_xml(OBJECT_WITHOUT_BNDBOX_XML)

        bboxes = result["images"][0]["bounding_box"]
        assert len(bboxes) == 0

    def test_mixed_objects_with_and_without_bndbox(self, converter):
        """bndbox 있는 object만 변환, 없는 object는 무시."""
        result = converter._parse_sonar_xml(MIXED_OBJECTS_XML)

        bboxes = result["images"][0]["bounding_box"]
        assert len(bboxes) == 2

        classifications = [b["classification"] for b in bboxes]
        assert classifications == ["WithBox", "AlsoWithBox"]

    def test_invalid_xml_raises_exception(self, converter):
        """잘못된 XML 형식 → ParseError 예외 발생."""
        with pytest.raises(ParseError):
            converter._parse_sonar_xml(INVALID_XML)

    def test_each_bbox_has_unique_id(self, converter):
        """각 bounding_box의 id는 고유해야 한다."""
        result = converter._parse_sonar_xml(MULTIPLE_OBJECTS_XML)

        bboxes = result["images"][0]["bounding_box"]
        ids = [b["id"] for b in bboxes]
        assert len(ids) == len(set(ids))

    def test_bbox_id_is_10_chars(self, converter):
        """bounding_box id는 10자리 문자열이어야 한다."""
        result = converter._parse_sonar_xml(SINGLE_OBJECT_XML)

        bbox = result["images"][0]["bounding_box"][0]
        assert isinstance(bbox["id"], str)
        assert len(bbox["id"]) == 10

    def test_output_structure_matches_dm_v2(self, converter):
        """출력 구조가 DM v2 중간 포맷(images[].bounding_box[])과 일치해야 한다."""
        result = converter._parse_sonar_xml(SINGLE_OBJECT_XML)

        assert isinstance(result, dict)
        assert "images" in result
        assert isinstance(result["images"], list)
        assert len(result["images"]) == 1
        assert "bounding_box" in result["images"][0]
        assert isinstance(result["images"][0]["bounding_box"], list)


# ===========================================================================
# 7.2 단위 테스트: 좌표 변환
# ===========================================================================


class TestCoordinateConversion:
    """Tests for bounding box coordinate conversion (xmin/ymin/xmax/ymax → x/y/width/height)."""

    def test_sample_data_coordinates(self, converter):
        """xmin=1916, ymin=881, xmax=1957, ymax=904 → data=[1916, 881, 41, 23]."""
        result = converter._parse_sonar_xml(SINGLE_OBJECT_XML)

        bbox = result["images"][0]["bounding_box"][0]
        assert bbox["data"] == [1916, 881, 41, 23]

    def test_width_height_calculation(self, converter):
        """width = xmax - xmin, height = ymax - ymin 계산 정확성."""
        result = converter._parse_sonar_xml(MULTIPLE_OBJECTS_XML)

        bboxes = result["images"][0]["bounding_box"]

        # TypeA: xmin=100, ymin=200, xmax=300, ymax=400
        assert bboxes[0]["data"] == [100, 200, 200, 200]

        # TypeC: xmin=500, ymin=600, xmax=700, ymax=800
        assert bboxes[1]["data"] == [500, 600, 200, 200]

    def test_data_format_is_list_of_four_ints(self, converter):
        """data는 [x, y, width, height] 형태의 4개 정수 리스트."""
        result = converter._parse_sonar_xml(SINGLE_OBJECT_XML)

        data = result["images"][0]["bounding_box"][0]["data"]
        assert isinstance(data, list)
        assert len(data) == 4
        assert all(isinstance(v, int) for v in data)


# ===========================================================================
# 7.3 통합 테스트: 전체 변환 파이프라인
# ===========================================================================


class TestFullConversionPipeline:
    """Tests for SonarConverter.convert() end-to-end (Sonar XML → DM v1)."""

    def test_convert_produces_dm_v1_structure(self, converter, file_manager):
        """Sonar XML → DM v1 전체 변환 결과 구조 검증."""
        file_manager.download_text.return_value = SINGLE_OBJECT_XML

        result = converter.convert(
            primary_file_url="http://example.com/img.png",
            primary_file_original_name="img.png",
            data_file_url="http://example.com/annotation.xml",
            data_file_original_name="annotation.xml",
            params={},
        )

        # DM v1 top-level keys
        assert "annotations" in result
        assert "annotationsData" in result
        assert "extra" in result
        assert "relations" in result
        assert "annotationGroups" in result
        assert "assignmentId" in result

    def test_convert_annotation_tool_is_bounding_box(self, converter, file_manager):
        """annotations.image_1[].tool == 'bounding_box'."""
        file_manager.download_text.return_value = SINGLE_OBJECT_XML

        result = converter.convert(
            primary_file_url="http://example.com/img.png",
            primary_file_original_name="img.png",
            data_file_url="http://example.com/annotation.xml",
            data_file_original_name="annotation.xml",
            params={},
        )

        annotations = result["annotations"]["image_1"]
        assert len(annotations) == 1
        assert annotations[0]["tool"] == "bounding_box"

    def test_convert_classification_class(self, converter, file_manager):
        """annotations.image_1[].classification.class == 'TypeB'."""
        file_manager.download_text.return_value = SINGLE_OBJECT_XML

        result = converter.convert(
            primary_file_url="http://example.com/img.png",
            primary_file_original_name="img.png",
            data_file_url="http://example.com/annotation.xml",
            data_file_original_name="annotation.xml",
            params={},
        )

        ann = result["annotations"]["image_1"][0]
        assert ann["classification"]["class"] == "TypeB"

    def test_convert_coordinate_values(self, converter, file_manager):
        """annotationsData.image_1[].coordinate 값 검증."""
        file_manager.download_text.return_value = SINGLE_OBJECT_XML

        result = converter.convert(
            primary_file_url="http://example.com/img.png",
            primary_file_original_name="img.png",
            data_file_url="http://example.com/annotation.xml",
            data_file_original_name="annotation.xml",
            params={},
        )

        coord = result["annotationsData"]["image_1"][0]["coordinate"]
        assert coord["x"] == 1916
        assert coord["y"] == 881
        assert coord["width"] == 41
        assert coord["height"] == 23

    def test_convert_default_values(self, converter, file_manager):
        """extra, relations, annotationGroups, assignmentId 기본값 확인."""
        file_manager.download_text.return_value = SINGLE_OBJECT_XML

        result = converter.convert(
            primary_file_url="http://example.com/img.png",
            primary_file_original_name="img.png",
            data_file_url="http://example.com/annotation.xml",
            data_file_original_name="annotation.xml",
            params={},
        )

        assert result["extra"] == {}
        assert result["relations"] == {}
        assert result["annotationGroups"] == {}
        assert result["assignmentId"] is None

    def test_convert_multiple_objects(self, converter, file_manager):
        """복수 object XML → DM v1에 모든 bounding_box 포함."""
        file_manager.download_text.return_value = MULTIPLE_OBJECTS_XML

        result = converter.convert(
            primary_file_url="http://example.com/img.png",
            primary_file_original_name="img.png",
            data_file_url="http://example.com/annotation.xml",
            data_file_original_name="annotation.xml",
            params={},
        )

        annotations = result["annotations"]["image_1"]
        annotations_data = result["annotationsData"]["image_1"]

        assert len(annotations) == 2
        assert len(annotations_data) == 2

        classes = [a["classification"]["class"] for a in annotations]
        assert classes == ["TypeA", "TypeC"]

    def test_convert_annotation_and_data_ids_match(self, converter, file_manager):
        """annotations와 annotationsData의 id가 1:1 매칭."""
        file_manager.download_text.return_value = MULTIPLE_OBJECTS_XML

        result = converter.convert(
            primary_file_url="http://example.com/img.png",
            primary_file_original_name="img.png",
            data_file_url="http://example.com/annotation.xml",
            data_file_original_name="annotation.xml",
            params={},
        )

        ann_ids = [a["id"] for a in result["annotations"]["image_1"]]
        data_ids = [d["id"] for d in result["annotationsData"]["image_1"]]
        assert ann_ids == data_ids

    def test_convert_empty_xml_produces_empty_annotations(self, converter, file_manager):
        """object 없는 XML → 빈 annotations."""
        file_manager.download_text.return_value = NO_OBJECTS_XML

        result = converter.convert(
            primary_file_url="http://example.com/img.png",
            primary_file_original_name="img.png",
            data_file_url="http://example.com/annotation.xml",
            data_file_original_name="annotation.xml",
            params={},
        )

        # No bounding boxes → no media entries in annotations
        assert result["annotations"] == {} or result["annotations"].get("image_1", []) == []

    def test_convert_calls_download_text_with_data_url(self, converter, file_manager):
        """convert()는 data_file_url로 download_text를 호출해야 한다."""
        file_manager.download_text.return_value = SINGLE_OBJECT_XML

        converter.convert(
            primary_file_url="http://example.com/img.png",
            primary_file_original_name="img.png",
            data_file_url="http://example.com/annotation.xml",
            data_file_original_name="annotation.xml",
            params={},
        )

        file_manager.download_text.assert_called_once_with(
            "http://example.com/annotation.xml"
        )

    def test_convert_annotation_meta_fields(self, converter, file_manager):
        """DM v1 annotation의 메타 필드(isLocked, isVisible 등) 기본값 확인."""
        file_manager.download_text.return_value = SINGLE_OBJECT_XML

        result = converter.convert(
            primary_file_url="http://example.com/img.png",
            primary_file_original_name="img.png",
            data_file_url="http://example.com/annotation.xml",
            data_file_original_name="annotation.xml",
            params={},
        )

        ann = result["annotations"]["image_1"][0]
        assert ann["isLocked"] is False
        assert ann["isVisible"] is True
        assert ann["isValid"] is False
        assert ann["isDrawCompleted"] is True
        assert ann["label"] == []
