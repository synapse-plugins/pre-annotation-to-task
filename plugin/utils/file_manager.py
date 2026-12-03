"""File management utilities for downloading and handling temporary files."""

from __future__ import annotations

import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Generator
from urllib.parse import urlparse

import requests

if TYPE_CHECKING:
    from typing import Any


class FileManager:
    """Handles file downloads and temporary directory management."""

    @contextmanager
    def temp_context(self) -> Generator[Path, None, None]:
        """Create and cleanup temporary directory with images/ and labels/ subdirs.

        Yields:
            Path: The temporary directory path.
        """
        temp_dir = Path(tempfile.mkdtemp())
        try:
            (temp_dir / "images").mkdir()
            (temp_dir / "labels").mkdir()
            yield temp_dir
        finally:
            self._cleanup(temp_dir)

    def download(self, url: str, target_dir: Path) -> Path:
        """Download file from URL to target directory.

        Args:
            url: The URL to download from.
            target_dir: The directory to save the file to.

        Returns:
            Path: The path to the downloaded file.

        Raises:
            requests.HTTPError: If the download fails.
        """
        filename = os.path.basename(urlparse(url).path) or "file"
        target_path = target_dir / filename

        response = requests.get(url)
        response.raise_for_status()
        target_path.write_bytes(response.content)

        return target_path

    def download_text(self, url: str) -> str:
        """Download and return text content from URL.

        Args:
            url: The URL to download from.

        Returns:
            str: The text content.

        Raises:
            requests.HTTPError: If the download fails.
        """
        response = requests.get(url)
        response.raise_for_status()
        return response.content.decode("utf-8")

    def download_text_lines(self, url: str) -> list[str]:
        """Download and return text content as lines from URL.

        Args:
            url: The URL to download from.

        Returns:
            list[str]: The text content split into lines.

        Raises:
            requests.HTTPError: If the download fails.
        """
        return self.download_text(url).splitlines()

    def download_json(self, url: str) -> Any:
        """Download and return JSON content from URL.

        Args:
            url: The URL to download from.

        Returns:
            Any: The parsed JSON content.

        Raises:
            requests.HTTPError: If the download fails.
            ValueError: If JSON parsing fails.
        """
        response = requests.get(url)
        response.raise_for_status()
        return response.json()

    def _cleanup(self, temp_dir: Path) -> None:
        """Clean up temporary directory.

        Args:
            temp_dir: The directory to clean up.
        """
        try:
            shutil.rmtree(temp_dir)
        except OSError:
            pass  # Ignore cleanup errors
