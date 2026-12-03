"""create_context 의 메서드별 batch_size 주입 테스트.

FILE 방식만 고정 batch_size(_FIXED_BATCH_SIZE)를 주입하고, INFERENCE 방식은
주입하지 않아 pre-processor 의 serve_options.batch.max_batch_size 를 따르도록 한다.
"""

from __future__ import annotations

from synapse_sdk.loggers import NoOpLogger
from synapse_sdk.plugins.actions.to_task.action import ToTaskParams
from synapse_sdk.plugins.context import PluginEnvironment, RuntimeContext

from plugin.to_task import ToTask


def _action(method: str) -> ToTask:
    action = ToTask.__new__(ToTask)  # __init__(file manager) 우회
    action.params = ToTaskParams(
        name="t", project=8, agent=4, method=method, model=1, pre_processor=13
    )
    action.ctx = RuntimeContext(
        logger=NoOpLogger(), env=PluginEnvironment(), client=None
    )
    return action


def test_file_method_injects_fixed_batch_size() -> None:
    context = _action("file").create_context()
    assert context.params["batch_size"] == ToTask._FIXED_BATCH_SIZE == 10


def test_inference_method_does_not_inject_fixed_batch_size() -> None:
    """INFERENCE 는 고정값 미주입 → 기본 1 유지(SDK 가 pre-processor config 따름)."""
    context = _action("inference").create_context()
    assert context.params["batch_size"] == 1
    assert context.params["batch_size"] != ToTask._FIXED_BATCH_SIZE
