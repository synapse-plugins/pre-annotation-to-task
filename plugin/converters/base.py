"""Base converter abstract class."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..utils.file_manager import FileManager


class BaseConverter(ABC):
    """Abstract base class for all data converters.

    All converters must implement the convert method to transform annotation
    data from their specific format to DM v1 format.
    """

    def __init__(self, file_manager: FileManager) -> None:
        """Initialize the converter with a file manager.

        Args:
            file_manager: The file manager for handling downloads and temp files.
        """
        self.file_manager = file_manager

    @abstractmethod
    def convert(
        self,
        primary_file_url: str,
        primary_file_original_name: str,
        data_file_url: str,
        data_file_original_name: str,
        params: dict[str, Any],
    ) -> dict:
        """Convert annotation data to DM v1 format.

        Args:
            primary_file_url: URL of the primary file (e.g., image).
            primary_file_original_name: Original name of the primary file.
            data_file_url: URL of the annotation data file.
            data_file_original_name: Original name of the data file.
            params: Additional parameters from pre_processor_params.

        Returns:
            dict: The converted data in DM v1 format.
        """
        pass
