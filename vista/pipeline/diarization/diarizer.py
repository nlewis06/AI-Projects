"""
VISTA — Stage 2: Speaker diarization
pyannote-audio segments audio by speaker before Whisper transcription.
Blocker mitigation: Task 84584 notes multiple speakers require diarization.

Requires:
    pip install pyannote.audio
    HUGGINGFACE_TOKEN set in environment
    Accept pyannote terms at https://huggingface.co/pyannote/speaker-diarization-3.1
"""

from loguru import logger
from config.settings import Config


SpeakerMap = dict[tuple[float, float], str]  # (start, end) → speaker label


def diarize(audio_path: str) -> SpeakerMap:
    """
    Run pyannote speaker diarization on an audio file.

    Args:
        audio_path: Path to 16kHz mono WAV file

    Returns:
        Dict mapping (start_sec, end_sec) tuples to speaker labels.
        Empty dict if diarization is disabled or unavailable.
    """
    if not Config.diarization.ENABLED:
        logger.info("[diarize] Disabled — single-speaker mode.")
        return {}

    if not Config.diarization.HF_TOKEN:
        logger.warning("[diarize] No HUGGINGFACE_TOKEN set. Skipping diarization.")
        return {}

    try:
        from pyannote.audio import Pipeline
    except ImportError:
        logger.warning("[diarize] pyannote.audio not installed. Skipping.")
        return {}

    logger.info(f"[diarize] Loading {Config.diarization.MODEL}...")
    pipeline = Pipeline.from_pretrained(
        Config.diarization.MODEL,
        use_auth_token=Config.diarization.HF_TOKEN
    )

    logger.info("[diarize] Running diarization...")
    diarization = pipeline(
        audio_path,
        min_speakers=Config.diarization.MIN_SPEAKERS,
        max_speakers=Config.diarization.MAX_SPEAKERS,
    )

    speaker_map: SpeakerMap = {}
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        speaker_map[(round(turn.start, 3), round(turn.end, 3))] = speaker

    unique_speakers = len(set(speaker_map.values()))
    logger.info(f"[diarize] Found {unique_speakers} speaker(s) across {len(speaker_map)} segments.")
    return speaker_map


def assign_speaker(timestamp: float, speaker_map: SpeakerMap) -> str:
    """
    Find which speaker was active at a given timestamp.

    Args:
        timestamp:   Time in seconds
        speaker_map: Output from diarize()

    Returns:
        Speaker label string (e.g. "SPEAKER_01")
    """
    for (start, end), speaker in speaker_map.items():
        if start <= timestamp <= end:
            return speaker
    return "SPEAKER_00"
