"""
VISTA — Stage 3: Transcription
Whisper large-v3 transcribes audio with word-level timestamps.
Speaker labels from pyannote are merged onto each segment.

Task 84584 accuracy notes:
  - Low WER on clear audio
  - Degrades on: noisy audio, heavy jargon/acronyms, overlapping speakers
  - Collect frames just prior to, on, and after timestamps to offset audio/video drift
"""

from loguru import logger
from pipeline.models import TranscriptSegment
from pipeline.diarization.diarizer import SpeakerMap, assign_speaker
from config.settings import Config


def transcribe(audio_path: str, speaker_map: SpeakerMap) -> list[TranscriptSegment]:
    """
    Transcribe audio with Whisper large-v3.
    Merges pyannote speaker labels onto segments.

    Args:
        audio_path:   Path to 16kHz mono WAV
        speaker_map:  Output from diarize() — empty dict = single speaker

    Returns:
        List of TranscriptSegment with start, end, text, speaker
    """
    try:
        import whisper
    except ImportError:
        raise ImportError("Install Whisper: pip install openai-whisper")

    logger.info(f"[whisper] Loading {Config.whisper.MODEL} on {Config.whisper.DEVICE}...")
    model = whisper.load_model(
        Config.whisper.MODEL,
        device=Config.whisper.DEVICE
    )

    logger.info(f"[whisper] Transcribing {audio_path}...")
    result = model.transcribe(
        audio_path,
        language=Config.whisper.LANGUAGE,
        word_timestamps=Config.whisper.WORD_TIMESTAMPS,  # word-level timestamps per task spec
        beam_size=Config.whisper.BEAM_SIZE,
        verbose=False,
    )

    segments: list[TranscriptSegment] = []
    for seg in result["segments"]:
        speaker = (
            assign_speaker(seg["start"], speaker_map)
            if speaker_map
            else "SPEAKER_00"
        )
        segments.append(TranscriptSegment(
            start=round(seg["start"], 3),
            end=round(seg["end"], 3),
            text=seg["text"].strip(),
            speaker=speaker,
        ))

    word_count = sum(len(s.text.split()) for s in segments)
    logger.info(f"[whisper] {len(segments)} segments · ~{word_count} words transcribed.")
    return segments


def segments_to_text(segments: list[TranscriptSegment]) -> str:
    """
    Flatten transcript segments into a timestamped string for LLaMA.

    Format:
        [12.5s] SPEAKER_00: Navigate to the dashboard and click Settings.

    Args:
        segments: Output from transcribe()

    Returns:
        Formatted transcript string
    """
    lines = [
        f"[{seg.start:.1f}s] {seg.speaker}: {seg.text}"
        for seg in segments
    ]
    return "\n".join(lines)
