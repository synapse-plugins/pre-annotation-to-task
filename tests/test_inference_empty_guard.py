"""convert_data_from_inference 빈 결과 가드 테스트 (SYN-7201).

추론 실패 시 response data 가 비어 변환 결과의 annotations 가 비게 되면, 그대로
submit 하면 백엔드가 annotations 를 필수로 요구해 400 이 발생한다. 빈 결과는 작업에
업데이트하지 않고 추론 실패로 기록되도록 ValueError 를 발생시킨다.
"""

from __future__ import annotations

import pytest

from plugin.to_task import ToTask


class _MockCtx:
    def log(self, *args, **kwargs) -> None:  # noqa: D102
        pass


def _action() -> ToTask:
    action = ToTask.__new__(ToTask)  # __init__(SDK 의존) 우회
    action.ctx = _MockCtx()
    return action


def test_empty_annotations_raises(monkeypatch) -> None:
    """변환 결과 annotations 가 비면 ValueError (submit 안 함)."""
    monkeypatch.setattr(
        "plugin.to_task.DMV2ToV1Converter.convert",
        lambda self, data, *a, **k: {"annotations": {}, "annotationsData": {}},
    )
    with pytest.raises(ValueError, match="추론 결과가 비어있습니다"):
        _action().convert_data_from_inference({"annotation_data": {}})


def test_nonempty_annotations_passes(monkeypatch) -> None:
    """annotations 가 있으면 그대로 반환."""
    payload = {
        "annotations": {"image_1": [{"type": "box"}]},
        "annotationsData": {"image_1": [{}]},
    }
    monkeypatch.setattr(
        "plugin.to_task.DMV2ToV1Converter.convert",
        lambda self, data, *a, **k: payload,
    )
    result = _action().convert_data_from_inference(
        {"annotation_data": {"images": [{}]}}
    )
    assert result is payload
    assert result["annotations"]


def test_missing_annotations_key_raises(monkeypatch) -> None:
    """annotations 키 자체가 없어도 빈 것으로 간주해 raise."""
    monkeypatch.setattr(
        "plugin.to_task.DMV2ToV1Converter.convert",
        lambda self, data, *a, **k: {"annotationsData": {}},
    )
    with pytest.raises(ValueError, match="추론 결과가 비어있습니다"):
        _action().convert_data_from_inference({"annotation_data": {}})
