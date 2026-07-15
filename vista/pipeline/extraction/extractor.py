"""
VISTA — Stage 4 + 5: Action term extraction and frame grabs

Stage 4: LLaMA 70B reads transcript → identifies action terms + timestamps
Stage 5: ffmpeg grabs 3 frames per action (before / on / after)

Task 84584 blocker: No action-term library exists.
Mitigation: Prompt engineering with LLaMA to detect action words.

Task 84584 frame strategy: Capture frame just prior to, on, and just after
timestamps to compensate for audio/video offset drift.
"""

import json
import subprocess
from pathlib import Path

from loguru import logger
from tenacity import retry, stop_after_attempt, wait_fixed

from config.settings import Config
from config.prompts import ACTION_EXTRACTION_V1, PROMPT_VERSIONS
from pipeline.models import ActionTerm


# ─────────────────────────────────────────────────────────────────────────────
# Stage 4 — LLaMA action term extraction
# ─────────────────────────────────────────────────────────────────────────────

@retry(
    stop=stop_after_attempt(Config.llama.MAX_RETRIES),
    wait=wait_fixed(Config.llama.RETRY_WAIT)
)
def extract_action_terms(transcript_text: str) -> list[ActionTerm]:
    """
    Send transcript to LLaMA 70B via Ollama (on-prem).
    Returns list of ActionTerm with timestamps.

    Args:
        transcript_text: Formatted transcript from segments_to_text()

    Returns:
        List of ActionTerm objects sorted by timestamp
    """
    try:
        import ollama
    except ImportError:
        raise ImportError("Install Ollama client: pip install ollama")

    prompt = ACTION_EXTRACTION_V1.format(transcript=transcript_text)
    logger.info(f"[extract] Sending transcript to {Config.llama.MODEL} "
                f"({len(transcript_text)} chars)...")

    response = ollama.chat(
        model=Config.llama.MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={
            "temperature": Config.llama.TEMPERATURE,
            "num_ctx":     Config.llama.CTX_WINDOW,
        }
    )

    raw = response["message"]["content"].strip()
    raw = _strip_markdown_fences(raw)

    items = _parse_json_safe(raw, fallback=[])
    if not items:
        logger.warning("[extract] LLaMA returned no action terms.")
        return []

    action_terms = [
        ActionTerm(
            timestamp=float(item.get("timestamp", 0)),
            term=item.get("term", ""),
            context=item.get("context", ""),
            speaker=item.get("speaker", "SPEAKER_00"),
        )
        for item in items
        if item.get("timestamp") is not None
    ]

    # Sort by timestamp, cap to MAX_FRAMES
    action_terms.sort(key=lambda a: a.timestamp)
    if len(action_terms) > Config.frames.MAX_FRAMES:
        logger.warning(f"[extract] Capping {len(action_terms)} → {Config.frames.MAX_FRAMES} actions.")
        action_terms = action_terms[:Config.frames.MAX_FRAMES]

    logger.info(f"[extract] {len(action_terms)} action terms extracted "
                f"(prompt version: {PROMPT_VERSIONS['action_extraction']})")
    return action_terms


# ─────────────────────────────────────────────────────────────────────────────
# Stage 5 — ffmpeg frame extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_frames(
    video_path: str,
    action_terms: list[ActionTerm],
    output_dir: str,
) -> list[ActionTerm]:
    """
    Grab 3 frames per action term from the video using ffmpeg.

    Per Task 84584 spec:
        "collect frame just prior to, on, and just after the timestamps
         of action-oriented words to make up for possible audio/video offsets."

    Offsets:
        before → timestamp − FRAME_BEFORE_MS (default 500ms)
        on     → timestamp exactly
        after  → timestamp + FRAME_AFTER_MS  (default 500ms)

    Args:
        video_path:   Path to original video file
        action_terms: Output from extract_action_terms()
        output_dir:   Directory to store extracted frames

    Returns:
        action_terms with frame_paths populated
    """
    frames_dir = Path(output_dir) / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"[frames] Extracting frames for {len(action_terms)} action terms...")

    before_sec = Config.frames.BEFORE_MS / 1000
    after_sec  = Config.frames.AFTER_MS  / 1000

    for i, action in enumerate(action_terms):
        offsets = {
            "before": max(0.0, action.timestamp - before_sec),
            "on":     action.timestamp,
            "after":  action.timestamp + after_sec,
        }

        captured = []
        for label, ts in offsets.items():
            frame_name = (
                f"action_{i:03d}_{label}_{ts:.3f}s.{Config.frames.FORMAT}"
            )
            frame_path = frames_dir / frame_name

            success = _grab_frame(str(video_path), ts, str(frame_path))
            if success:
                captured.append(str(frame_path))

        action.frame_paths = captured

    total = sum(len(a.frame_paths) for a in action_terms)
    logger.info(f"[frames] {total} frames captured → {frames_dir}")
    return action_terms


def _grab_frame(video_path: str, timestamp: float, output_path: str) -> bool:
    """Run a single ffmpeg frame-grab command. Returns True on success."""
    cmd = [
        "ffmpeg", "-y",
        "-ss",      str(timestamp),
        "-i",       video_path,
        "-frames:v", "1",
        "-q:v",     str(Config.frames.QUALITY),
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        logger.warning(f"[frames] Frame grab failed at {timestamp:.3f}s — {result.stderr[:80]}")
        return False
    return True


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _strip_markdown_fences(text: str) -> str:
    return text.replace("```json", "").replace("```", "").strip()


def _parse_json_safe(text: str, fallback):
    """Attempt JSON parse; try array recovery on failure."""
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        logger.warning(f"[extract] JSON parse failed ({e}). Attempting recovery...")
        start = text.find("[")
        end   = text.rfind("]") + 1
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end])
            except json.JSONDecodeError:
                pass
        logger.error("[extract] JSON recovery failed. Returning fallback.")
        return fallback
