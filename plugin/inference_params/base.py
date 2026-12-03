"""Base inference params builder abstract class."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..utils.file_manager import FileManager


class BaseInferenceParamsBuilder(ABC):
    """Abstract base class for inference params builders.

    Builders customize the json payload constructed by data_type layer,
    allowing plugin-specific parameter configuration per pre_processor_config code.

    Subclasses can define REQUIRED_KEYS to automatically validate that
    required parameters are present in base_payload before build() is called.
    """

    REQUIRED_KEYS: tuple[str, ...] = ()

    def __init__(self, file_manager: FileManager) -> None:
        """Initialize the builder with a file manager.

        Args:
            file_manager: The file manager for handling file downloads.
        """
        self.file_manager = file_manager

    def _validate_required_keys(self, base_payload: dict[str, Any]) -> None:
        """Validate that all REQUIRED_KEYS are present in base_payload.

        Args:
            base_payload: The json payload to validate.

        Raises:
            ValueError: If any required keys are missing.
        """
        if not self.REQUIRED_KEYS:
            return
        missing = [k for k in self.REQUIRED_KEYS if k not in base_payload]
        if missing:
            raise ValueError(
                f"Missing required parameters: {', '.join(missing)}"
            )

    @abstractmethod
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
        """Customize the base json payload for a specific plugin code.

        Args:
            base_payload: The json payload already built by data_type layer
                (includes primary file path + pre_processor_params).
            primary_file_url: URL of the primary file.
            primary_file_name: Original name of the primary file.
            data_files: Non-primary file info list, each with:
                - url: File URL
                - file_name: Original filename
                - specification_name: File specification name
            pre_processor_params: Pre-processor parameters from ToTaskParams.
            pre_processor_config: Pre-processor plugin release config dict
                (e.g. code, actions, data_type).
            task_data: Optional task payload for additional context.

        Returns:
            dict[str, Any]: The customized json payload.
        """
        pass
