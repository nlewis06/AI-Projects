"""Unit tests — transcription and speaker assignment."""

from pipeline.transcription.transcriber import segments_to_text
from pipeline.diarization.diarizer import assign_speaker
from pipeline.models import TranscriptSegment


class TestSegmentsToText:
    def test_formats_correctly(self):
        segs = [
            TranscriptSegment(start=0.0, end=2.5, text="Click the button.", speaker="SPEAKER_00"),
            TranscriptSegment(start=2.5, end=5.0, text="Then navigate to settings.", speaker="SPEAKER_01"),
        ]
        text = segments_to_text(segs)
        assert "[0.0s] SPEAKER_00: Click the button." in text
        assert "[2.5s] SPEAKER_01: Then navigate to settings." in text


class TestAssignSpeaker:
    def test_assigns_correct_speaker(self):
        speaker_map = {
            (0.0, 5.0): "SPEAKER_00",
            (5.0, 10.0): "SPEAKER_01",
        }
        assert assign_speaker(3.0, speaker_map) == "SPEAKER_00"
        assert assign_speaker(7.5, speaker_map) == "SPEAKER_01"

    def test_falls_back_when_no_match(self):
        assert assign_speaker(99.0, {}) == "SPEAKER_00"

    def test_empty_map_returns_default(self):
        assert assign_speaker(1.0, {}) == "SPEAKER_00"
