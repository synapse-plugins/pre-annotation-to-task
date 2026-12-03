"""SYN-7340 — config custom param(schema_to_convert=any) → schema 결정 + pass-through.

- create_context 가 ``schema_to_convert == 'any'`` 를 top-level ``schema='any'`` 로 매핑
  (SDK 가 ``?schema=any`` 로 제출 → backend DM 스키마 검증 스킵).
- convert_data_from_file 가 ``any`` 인 경우 DM 변환 없이 원본 JSON 을 그대로 통과시킨다.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from synapse_sdk.loggers import NoOpLogger
from synapse_sdk.plugins.actions.to_task.action import ToTaskParams
from synapse_sdk.plugins.context import PluginEnvironment, RuntimeContext

from plugin.to_task import ToTask


def _action(method: str, pre_processor_params: dict | None = None) -> ToTask:
    action = ToTask.__new__(ToTask)  # __init__(file manager) 우회
    action.params = ToTaskParams(
        name="t",
        project=8,
        agent=4,
        method=method,
        model=1,
        pre_processor=13,
        pre_processor_params=pre_processor_params or {},
    )
    action.ctx = RuntimeContext(logger=NoOpLogger(), env=PluginEnvironment(), client=None)
    return action


def test_schema_to_convert_any_sets_schema_any() -> None:
    context = _action("file", {"schema_to_convert": "any"}).create_context()
    assert context.params["schema"] == "any"


def test_schema_to_convert_non_any_does_not_force_any() -> None:
    """yolo 등 known 스키마는 schema 를 any 로 강제하지 않는다 → ?schema= 미전송."""
    context = _action("file", {"schema_to_convert": "yolo"}).create_context()
    assert context.params.get("schema") != "any"


def test_convert_data_from_file_any_passes_through_raw_json() -> None:
    """any 는 ConverterRegistry 를 거치지 않고 원본 JSON 을 그대로 반환한다(pass-through)."""
    action = ToTask.__new__(ToTask)
    action._file_manager = MagicMock()
    raw = {"arbitrary": {"time_range": [0, 10]}, "annotations": {}}
    action._file_manager.download_json.return_value = raw
    action.context = SimpleNamespace(params={"pre_processor_params": {"schema_to_convert": "any"}})

    result = action.convert_data_from_file("primary_url", "p.png", "data_url", "d.json")

    assert result is raw
    action._file_manager.download_json.assert_called_once_with("data_url")
