"""Default inference params builder (pass-through)."""

from __future__ import annotations

from typing import Any

from .base import BaseInferenceParamsBuilder


class DefaultInferenceParamsBuilder(BaseInferenceParamsBuilder):
    """Default builder that returns base_payload unchanged.

    Used as fallback when no code-specific builder is registered.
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
        """Return base_payload as-is without modification."""
        return base_payload
