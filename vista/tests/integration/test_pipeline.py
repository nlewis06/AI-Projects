"""
Integration test — full pipeline end-to-end with mocked external calls.
Verifies stage handoffs without requiring GPU / Ollama / ffmpeg.
"""

import json
import pytest
from unittest.mock import patch, MagicMock
from pathlib import Path
from pipeline.orchestrator import process_video


MOCK_TRANSCRIPT_SEGMENTS = [
    {"start": 0.5, "end": 3.0, "text": "Navigate to the dashboard.", "speaker": "SPEAKER_00"},
    {"start": 3.0, "end": 6.5, "text": "Click the Settings button.", "speaker": "SPEAKER_00"},
    {"start": 6.5, "end": 10.0, "text": "Enter your username and password.", "speaker": "SPEAKER_00"},
]

MOCK_ACTION_TERMS = json.dumps([
    {"timestamp": 3.0, "term": "navigate", "context": "Navigate to the dashboard.", "speaker": "SPEAKER_00"},
    {"timestamp": 6.0, "term": "click", "context": "Click the Settings button.", "speaker": "SPEAKER_00"},
    {"timestamp": 8.0, "term": "enter", "context": "Enter your username and password.", "speaker": "SPEAKER_00"},
])

MOCK_SOP = json.dumps({
    "title": "Dashboard Login Procedure",
    "summary": "How to log in and access the dashboard.",
    "scope": "New users",
    "notes": "",
    "steps": [
        {"step_number": 1, "instruction": "Navigate to the dashboard.", "rationale": "", "timestamp_source": 3.0, "speaker": "SPEAKER_00", "frame_count": 3},
        {"step_number": 2, "instruction": "Click the Settings button.", "rationale": "", "timestamp_source": 6.0, "speaker": "SPEAKER_00", "frame_count": 3},
        {"step_number": 3, "instruction": "Enter your username and password.", "rationale": "", "timestamp_source": 8.0, "speaker": "SPEAKER_00", "frame_count": 3},
    ]
})


@pytest.fixture
def mock_video(tmp_path):
    v = tmp_path / "test_video.mp4"
    v.write_bytes(b"fake video content")
    return str(v)


@patch("pipeline.audio.extractor.subprocess.run")
@patch("pipeline.diarization.diarizer.Config")
@patch("pipeline.extraction.extractor.ollama")
@patch("pipeline.synthesis.synthesizer.ollama")
def test_full_pipeline_success(
    mock_synth_ollama,
    mock_extract_ollama,
    mock_diarize_config,
    mock_subprocess,
    mock_video,
    tmp_path,
):
    # Mock ffmpeg calls (audio extraction + frame grabs)
    mock_subprocess.return_value = MagicMock(returncode=0, stderr="")

    # Mock diarization disabled
    mock_diarize_config.diarization.ENABLED = False

    # Mock Whisper
    with patch("pipeline.transcription.transcriber.whisper") as mock_whisper:
        mock_model = MagicMock()
        mock_model.transcribe.return_value = {"segments": MOCK_TRANSCRIPT_SEGMENTS}
        mock_whisper.load_model.return_value = mock_model

        # Mock LLaMA — action extraction
        mock_extract_ollama.chat.return_value = {
            "message": {"content": MOCK_ACTION_TERMS}
        }

        # Mock LLaMA — SOP synthesis
        mock_synth_ollama.chat.return_value = {
            "message": {"content": MOCK_SOP}
        }

        result = process_video(mock_video, output_dir=str(tmp_path / "out"))

    assert result.status == "success"
    assert result.sop_title == "Dashboard Login Procedure"
    assert result.step_count == 3
    assert result.whisper_model == "large-v3"
    assert Path(result.json_path).exists()
    assert Path(result.markdown_path).exists()
