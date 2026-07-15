"""
VISTA — Stage 1: Audio extraction
ffmpeg strips audio from video and normalizes to 16kHz mono WAV for Whisper.
"""

import json
import subprocess
from pathlib import Path

from loguru import logger


def extract_audio(video_path: str, output_dir: str) -> str:
    """
    Extract audio from a video file using ffmpeg.
    Output: 16kHz mono WAV (Whisper requirement).

    Args:
        video_path:  Path to input video (MP4, MOV, AVI, etc.)
        output_dir:  Directory to write the WAV file

    Returns:
        Path to the extracted WAV file
    """
    video_path  = Path(video_path)
    output_path = Path(output_dir) / f"{video_path.stem}_audio.wav"

    logger.info(f"[audio] Extracting audio from {video_path.name}")

    cmd = [
        "ffmpeg", "-y",
        "-i",      str(video_path),
        "-vn",                       # strip video
        "-acodec", "pcm_s16le",      # 16-bit PCM
        "-ar",     "16000",          # 16kHz — Whisper requirement
        "-ac",     "1",              # mono
        str(output_path)
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg audio extraction failed for {video_path.name}:\n{result.stderr}"
        )

    logger.info(f"[audio] WAV saved → {output_path} ({output_path.stat().st_size // 1024}KB)")
    return str(output_path)


def get_video_duration(video_path: str) -> float:
    """
    Get video duration in seconds via ffprobe.

    Args:
        video_path: Path to video file

    Returns:
        Duration in seconds as float
    """
    cmd = [
        "ffprobe", "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        str(video_path)
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        logger.warning(f"[audio] ffprobe failed — defaulting duration to 0")
        return 0.0

    data = json.loads(result.stdout)
    return float(data.get("format", {}).get("duration", 0.0))
