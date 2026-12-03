"""SAM3-SONAR inference params builder."""

from __future__ import annotations

from .yoloe_builder import YOLOEInferenceParamsBuilder


class Sam3SonarInferenceParamsBuilder(YOLOEInferenceParamsBuilder):
    """Builder for SAM3-SONAR plugin inference params.

    SAM3-SONAR uses exemplar(visual prompt) 검출 — YOLOE와 동일하게 예시 박스가
    입력으로 필요하다. 입력 스키마(prompt_info visual)도 YOLOE와 동일하므로,
    XML GT bbox → visual prompt_info 구성 로직을 그대로 재사용한다.
    """
