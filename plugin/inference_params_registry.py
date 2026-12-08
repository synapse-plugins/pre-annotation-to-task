"""Registry for plugin code to inference params builder mapping."""

from __future__ import annotations

from typing import TYPE_CHECKING, Type

from .inference_params.base import BaseInferenceParamsBuilder
from .inference_params.default_builder import DefaultInferenceParamsBuilder
from .inference_params.sam3_builder import Sam3SonarInferenceParamsBuilder
from .inference_params.yoloe_builder import YOLOEInferenceParamsBuilder

if TYPE_CHECKING:
    from .utils.file_manager import FileManager


class InferenceParamsBuilderRegistry:
    """Registry for inference params builders.

    Maps plugin code names to their corresponding builder classes.
    Use get_builder() to obtain an instance of the appropriate builder.
    Falls back to DefaultInferenceParamsBuilder for unregistered codes.
    """

    _builders: dict[str, Type[BaseInferenceParamsBuilder]] = {
        "yoloe": YOLOEInferenceParamsBuilder,
        # LIG fork registered under its own code on the LIG server; same InferenceInput (prompt_info required).
        "lig-yoloe": YOLOEInferenceParamsBuilder,
        "sam3-sonar": Sam3SonarInferenceParamsBuilder,
    }

    _default: Type[BaseInferenceParamsBuilder] = DefaultInferenceParamsBuilder

    @classmethod
    def get_builder(
        cls, code: str | None, file_manager: FileManager
    ) -> BaseInferenceParamsBuilder:
        """Get builder instance for the specified plugin code.

        Args:
            code: The plugin code (e.g. "yoloe").
                Falls back to default builder if None or unregistered.
            file_manager: The file manager instance to pass to the builder.

        Returns:
            BaseInferenceParamsBuilder: An instance of the appropriate builder.
        """
        builder_cls = cls._builders.get(code, cls._default) if code else cls._default
        return builder_cls(file_manager)

    @classmethod
    def supported_codes(cls) -> list[str]:
        """Get list of registered plugin codes.

        Returns:
            list[str]: List of registered plugin code names.
        """
        return list(cls._builders.keys())
