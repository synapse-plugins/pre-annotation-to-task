"""To task action for pre-annotation-to-task-v2."""

from __future__ import annotations

from typing import Any

from synapse_sdk.plugins.actions.to_task import ToTaskAction, ToTaskMethod
from synapse_sdk.plugins.actions.to_task.context import ToTaskContext
from synapse_sdk.utils.converters.dm.to_v1 import DMV2ToV1Converter

from .inference_params_registry import InferenceParamsBuilderRegistry
from .registry import ConverterRegistry
from .utils.file_manager import FileManager

# Schema to log event name mapping
_SCHEMA_LOG_EVENTS = {
    "yolo": "conversion_yolo_processing",
    "coco": "conversion_coco_processing",
    "pascal": "conversion_pascal_processing",
    "dm_schema_ver_1": "conversion_dm_v1_processing",
    "dm_schema_ver_2": "conversion_dm_v2_processing",
    "sonar": "conversion_sonar_processing",
    "ke": "conversion_ke_processing",
}


class ToTask(ToTaskAction):
    """To task action for pre-annotation-to-task-v2.

    Converts annotation data from various formats (YOLO, COCO, Pascal, DM Schema v1/v2)
    to the DM v1 format used by the Synapse platform.
    """

    action_name = "to_task"

    # SYN-7198 — FILE 방식의 배치 윈도우 크기를 사용자에게 노출하지 않고(ui_schema 미포함)
    # 코드로 고정한다. SDK PrepareStep 이 context.params['batch_size'] 를 읽어 사용한다.
    # INFERENCE 방식에는 적용하지 않는다 — 추론 배치 크기는 모델 capacity 를 아는
    # pre-processor 의 serve_options.batch.max_batch_size 를 따른다.
    _FIXED_BATCH_SIZE = 10

    def __init__(self, *args, **kwargs) -> None:
        """Initialize the ToTask action with a file manager."""
        super().__init__(*args, **kwargs)
        self._file_manager = FileManager()

    def create_context(self) -> ToTaskContext:
        """Seed the context, pinning a fixed (hidden) batch window size for FILE.

        ``batch_size`` is intentionally not exposed in ``config.yaml`` ui_schema.
        For the **FILE** method it is forced here so file-conversion jobs always
        batch at a fixed window — the SDK ``PrepareStep`` reads
        ``context.params['batch_size']``.

        For the **INFERENCE** method it is *not* injected: inference batch size
        follows the pre-processor's ``serve_options.batch.max_batch_size``
        (the model's serve capacity), resolved by the SDK ``PrepareStep``.
        """
        context = super().create_context()
        if context.params.get("method") == ToTaskMethod.FILE:
            context.params["batch_size"] = self._FIXED_BATCH_SIZE
        # SYN-7340 — config custom param ``schema_to_convert`` 이 ``any`` 이면 임의 스키마
        # 데이터로 간주하여, SDK 가 backend 에 ``?schema=any`` 로 제출해 DM 스키마 검증을
        # 스킵하도록 top-level ``schema`` 를 세팅한다. SDK AnnotateTaskDataStep 이 이 값을
        # 읽어 ``any`` 일 때만 쿼리 파라미터를 전송한다.
        pre_processor_params = context.params.get("pre_processor_params") or {}
        if pre_processor_params.get("schema_to_convert") == "any":
            context.params["schema"] = "any"
        return context

    def convert_data_from_file(
        self,
        primary_file_url: str,
        primary_file_name: str | None,
        data_file_url: str,
        data_file_name: str | None,
        task_data: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Convert file-based data into task data payload.

        Args:
            primary_file_url: URL of the primary file (e.g., image).
            primary_file_name: Original name of the primary file.
            data_file_url: URL of the annotation data file.
            data_file_name: Original name of the annotation data file.
            task_data: Optional task payload for additional context.

        Returns:
            dict[str, Any]: The converted data in DM v1 format.
        """
        params = self.context.params.get("pre_processor_params", {})
        schema_to_convert = params.get("schema_to_convert")

        # SYN-7340 — ``any`` 는 임의 스키마 pass-through: DM 변환 없이 원본 데이터 파일을
        # 그대로 task data 로 사용한다. SDK 가 ``?schema=any`` 로 제출해 backend DM 스키마
        # 검증도 스킵되므로, 여기서는 변환/정규화 없이 raw JSON 을 반환한다.
        if schema_to_convert == "any":
            try:
                return self._file_manager.download_json(data_file_url)
            except Exception as e:
                self.ctx.log(
                    "conversion_file_failed",
                    {"error": str(e)},
                )
                raise

        # Log schema-specific processing message
        if schema_to_convert in _SCHEMA_LOG_EVENTS:
            self.ctx.log(_SCHEMA_LOG_EVENTS[schema_to_convert], {})
        else:
            self.ctx.log(
                "conversion_unsupported_schema",
                {"schema": schema_to_convert},
            )

        try:
            converter = ConverterRegistry.get_converter(
                schema_to_convert, self._file_manager
            )
            result = converter.convert(
                primary_file_url,
                primary_file_name or "",
                data_file_url,
                data_file_name or "",
                params,
            )
            return result
        except Exception as e:
            self.ctx.log(
                "conversion_file_failed",
                {"error": str(e)},
            )
            raise

    def convert_data_from_inference(
        self,
        inference_data: Any,
        task_data: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Convert inference output into task data payload.

        Args:
            inference_data: Raw output returned by the pre-processor.
            task_data: Optional task payload for additional context.

        Returns:
            dict[str, Any]: The converted data in DM v1 format.
        """
        self.ctx.log("conversion_dm_v2_processing", {})

        try:
            dm_v2_to_v1_converter = DMV2ToV1Converter()
            result = dm_v2_to_v1_converter.convert(inference_data)
            # SYN-7201 — 추론 실패 시 response data 가 비어있으면 변환 결과의 annotations 가
            # 비게 된다. 이를 그대로 submit 하면 백엔드가 annotations 를 필수로 요구해 400
            # ("이 필드는 필수 항목입니다.") 이 발생한다. 빈 결과는 작업에 업데이트하지 않고
            # 추론 실패로 기록되도록 예외를 발생시킨다 (SDK per-item isolation 이 실패 집계).
            if not result.get("annotations"):
                raise ValueError(
                    "추론 결과가 비어있습니다 — 변환된 annotation 이 없어 작업 업데이트를 건너뜁니다 (추론 실패). "
                    "/ Inference returned no annotations; task update skipped (inference failed)."
                )
            return result
        except Exception as e:
            self.ctx.log(
                "conversion_inference_failed",
                {"error": str(e)},
            )
            raise

    def setup_inference_params(
        self,
        primary_file_url: str,
        primary_file_name: str | None,
        data_files: list[dict[str, Any]],
        *,
        model_id: int | None = None,
        pre_processor_params: dict[str, Any] | None = None,
        pre_processor_config: dict[str, Any] | None = None,
        task_data: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build params dict for inference request to serve application.

        Override to customize the entire ``params`` field of the inference
        request payload sent to the pre-processor.

        Args:
            primary_file_url: URL of the primary file.
            primary_file_name: Original name of the primary file.
            data_files: Non-primary file info list, each with:
                - url: File URL
                - file_name: Original filename
                - specification_name: File specification name
            model_id: Model ID from ToTaskParams.
            pre_processor_params: Pre-processor parameters from ToTaskParams.
            pre_processor_config: Pre-processor plugin release config dict
                (e.g. code, actions, required_resources).
            task_data: Optional task payload for additional context.

        Returns:
            The entire params dict for the inference request payload.
        """
        data_type = (pre_processor_config or {}).get("data_type")
        json_payload = self._build_json_payload(
            data_type, primary_file_url, pre_processor_params
        )

        code = (pre_processor_config or {}).get("code")
        builder = InferenceParamsBuilderRegistry.get_builder(code, self._file_manager)
        try:
            json_payload = builder.build(
                json_payload,
                primary_file_url,
                primary_file_name,
                data_files,
                pre_processor_params=pre_processor_params,
                pre_processor_config=pre_processor_config,
                task_data=task_data,
            )
        except ValueError as e:
            self.ctx.log(
                "inference_missing_required_params",
                {"builder": type(builder).__name__, "missing": str(e)},
            )
            raise

        return {
            "model": model_id,
            "method": "post",
            "json": json_payload,
        }

    def _build_json_payload(
        self,
        data_type: str | None,
        primary_file_url: str,
        pre_processor_params: dict[str, Any] | None,
    ) -> dict[str, Any]:
        if data_type == "image":
            payload = {"image_path": primary_file_url}
        elif data_type == "audio":
            payload = {"audio_path": primary_file_url}
        else:
            self.ctx.log(
                "inference_unsupported_data_type",
                {"data_type": data_type},
            )
            raise ValueError(f"Unsupported data_type: {data_type}")

        return {**payload, **(pre_processor_params or {})}
