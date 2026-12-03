"""Tests for ToTask._build_json_payload data_type → inference payload mapping.

Covers the audio data_type restoration: an ``audio`` pre-processor (STT plugins
such as ``stt-vibevoice`` / ``stt-whisper`` whose inference input is
``audio_path``) must produce an ``{"audio_path": <url>}`` payload rather than
raising ``Unsupported data_type``.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from plugin.to_task import ToTask


@pytest.fixture()
def action():
    """A ToTask instance with only ``ctx`` wired up (bypasses heavy __init__)."""
    inst = ToTask.__new__(ToTask)
    inst.ctx = MagicMock()
    return inst


_IMAGE_URL = "http://example.com/image.jpg"
_AUDIO_URL = "http://example.com/audio.wav"


class TestBuildJsonPayload:
    """data_type routing in ToTask._build_json_payload."""

    def test_image_data_type_maps_to_image_path(self, action):
        result = action._build_json_payload("image", _IMAGE_URL, None)
        assert result == {"image_path": _IMAGE_URL}

    def test_audio_data_type_maps_to_audio_path(self, action):
        """STT pre-processors (data_type='audio') → {'audio_path': url}."""
        result = action._build_json_payload("audio", _AUDIO_URL, None)
        assert result == {"audio_path": _AUDIO_URL}

    def test_audio_merges_pre_processor_params(self, action):
        """pre_processor_params (e.g. language/prompt) merge into the payload."""
        result = action._build_json_payload(
            "audio", _AUDIO_URL, {"language": "ko", "prompt": "회의록"}
        )
        assert result == {
            "audio_path": _AUDIO_URL,
            "language": "ko",
            "prompt": "회의록",
        }

    def test_unsupported_data_type_raises_and_logs(self, action):
        with pytest.raises(ValueError, match="Unsupported data_type: video"):
            action._build_json_payload("video", "http://example.com/v.mp4", None)
        action.ctx.log.assert_called_once()

    def test_none_data_type_raises(self, action):
        with pytest.raises(ValueError, match="Unsupported data_type: None"):
            action._build_json_payload(None, _IMAGE_URL, None)
