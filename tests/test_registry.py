"""Tests for ConverterRegistry with Sonar support."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from plugin.converters.ke_converter import KEConverter
from plugin.converters.sonar_converter import SonarConverter
from plugin.registry import ConverterRegistry


@pytest.fixture
def file_manager():
    return MagicMock()


class TestRegistrySonarSupport:
    """Tests for Sonar converter registration in ConverterRegistry."""

    def test_get_converter_returns_sonar_converter(self, file_manager):
        """ConverterRegistry.get_converter('sonar') → SonarConverter 인스턴스 반환."""
        converter = ConverterRegistry.get_converter("sonar", file_manager)
        assert isinstance(converter, SonarConverter)

    def test_supported_schemas_includes_sonar(self):
        """ConverterRegistry.supported_schemas()에 'sonar' 포함."""
        schemas = ConverterRegistry.supported_schemas()
        assert "sonar" in schemas

    def test_sonar_converter_receives_file_manager(self, file_manager):
        """SonarConverter가 file_manager를 정상적으로 전달받는다."""
        converter = ConverterRegistry.get_converter("sonar", file_manager)
        assert converter.file_manager is file_manager


class TestRegistryKESupport:
    """Tests for KE (Korean Air time-series) converter registration."""

    def test_get_converter_returns_ke_converter(self, file_manager):
        """ConverterRegistry.get_converter('ke') → KEConverter 인스턴스 반환."""
        converter = ConverterRegistry.get_converter("ke", file_manager)
        assert isinstance(converter, KEConverter)

    def test_supported_schemas_includes_ke(self):
        """ConverterRegistry.supported_schemas()에 'ke' 포함."""
        assert "ke" in ConverterRegistry.supported_schemas()
