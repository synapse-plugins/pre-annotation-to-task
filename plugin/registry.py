"""Converter registry for schema type to converter mapping."""

from __future__ import annotations

from typing import TYPE_CHECKING, Type

from .converters.base import BaseConverter
from .converters.coco_converter import COCOConverter
from .converters.dm_v1_loader import DMV1Loader
from .converters.dm_v2_converter import DMV2Converter
from .converters.ke_converter import KEConverter
from .converters.pascal_converter import PascalConverter
from .converters.sonar_converter import SonarConverter
from .converters.yolo_converter import YOLOConverter

if TYPE_CHECKING:
    from .utils.file_manager import FileManager


class ConverterRegistry:
    """Registry for schema converters.

    Maps schema type names to their corresponding converter classes.
    Use get_converter() to obtain an instance of the appropriate converter.
    """

    _converters: dict[str, Type[BaseConverter]] = {
        "yolo": YOLOConverter,
        "coco": COCOConverter,
        "pascal": PascalConverter,
        "dm_schema_ver_1": DMV1Loader,
        "dm_schema_ver_2": DMV2Converter,
        "sonar": SonarConverter,
        "ke": KEConverter,
    }

    @classmethod
    def get_converter(
        cls, schema_type: str, file_manager: FileManager
    ) -> BaseConverter:
        """Get converter instance for the specified schema type.

        Args:
            schema_type: The schema type (yolo, coco, pascal, dm_schema_ver_1, dm_schema_ver_2).
            file_manager: The file manager instance to pass to the converter.

        Returns:
            BaseConverter: An instance of the appropriate converter.

        Raises:
            ValueError: If the schema type is not supported.
        """
        if schema_type not in cls._converters:
            raise ValueError(f"Unsupported schema_to_convert: {schema_type}")
        return cls._converters[schema_type](file_manager)

    @classmethod
    def supported_schemas(cls) -> list[str]:
        """Get list of supported schema types.

        Returns:
            list[str]: List of supported schema type names.
        """
        return list(cls._converters.keys())
