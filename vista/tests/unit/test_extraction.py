"""Unit tests — action term extraction and frame logic."""

import pytest
from unittest.mock import patch, MagicMock
from pipeline.extraction.extractor import (
    extract_action_terms,
    _strip_markdown_fences,
    _parse_json_safe,
)
from pipeline.models import ActionTerm


class TestStripMarkdownFences:
    def test_strips_json_fence(self):
        raw = "```json\n[{\"timestamp\": 1.0}]\n```"
        assert _strip_markdown_fences(raw) == '[{"timestamp": 1.0}]'

    def test_passthrough_clean_json(self):
        raw = '[{"timestamp": 1.0}]'
        assert _strip_markdown_fences(raw) == raw


class TestParseJsonSafe:
    def test_valid_json(self):
        result = _parse_json_safe('[{"timestamp": 1.0}]', fallback=[])
        assert result == [{"timestamp": 1.0}]

    def test_recovers_from_preamble(self):
        raw = 'Here is the JSON:\n[{"timestamp": 2.5}]'
        result = _parse_json_safe(raw, fallback=[])
        assert result[0]["timestamp"] == 2.5

    def test_returns_fallback_on_failure(self):
        result = _parse_json_safe("not json at all", fallback=[])
        assert result == []


class TestExtractActionTerms:
    @patch("pipeline.extraction.extractor.ollama")
    def test_returns_sorted_action_terms(self, mock_ollama):
        mock_ollama.chat.return_value = {
            "message": {
                "content": '[{"timestamp": 5.0, "term": "click", "context": "Click submit", "speaker": "SPEAKER_00"}, {"timestamp": 2.0, "term": "navigate", "context": "Navigate to page", "speaker": "SPEAKER_00"}]'
            }
        }
        terms = extract_action_terms("dummy transcript")
        assert terms[0].timestamp == 2.0
        assert terms[1].timestamp == 5.0

    @patch("pipeline.extraction.extractor.ollama")
    def test_caps_at_max_frames(self, mock_ollama):
        items = [
            {"timestamp": float(i), "term": "click", "context": "ctx", "speaker": "SPEAKER_00"}
            for i in range(100)
        ]
        import json
        mock_ollama.chat.return_value = {
            "message": {"content": json.dumps(items)}
        }
        from config.settings import Config
        terms = extract_action_terms("transcript")
        assert len(terms) <= Config.frames.MAX_FRAMES
