"""
VISTA — Stage 6: SOP synthesis
LLaMA 70B merges transcript + action terms + frame metadata into a structured SOP.
This is a second, separate LLaMA call from the action extraction step.
"""

import json
import time

from loguru import logger
from tenacity import retry, stop_after_attempt, wait_fixed

from config.settings import Config
from config.prompts import SOP_SYNTHESIS_V1, PROMPT_VERSIONS
from pipeline.models import ActionTerm, SOPDocument, SOPStep, TranscriptSegment


@retry(
    stop=stop_after_attempt(Config.llama.MAX_RETRIES),
    wait=wait_fixed(Config.llama.RETRY_WAIT)
)
def synthesize_sop(
    segments:     list[TranscriptSegment],
    action_terms: list[ActionTerm],
    transcript_text: str,
    video_path:   str,
    duration_sec: float = 0.0,
) -> SOPDocument:
    """
    Send transcript + action terms to LLaMA 70B and return a structured SOPDocument.

    Args:
        segments:        Transcript segments from Whisper
        action_terms:    Action terms with frame paths from extraction stage
        transcript_text: Formatted transcript string
        video_path:      Original video file path (for metadata)
        duration_sec:    Video duration in seconds

    Returns:
        SOPDocument with all steps populated
    """
    try:
        import ollama
    except ImportError:
        raise ImportError("Install Ollama client: pip install ollama")

    action_list = json.dumps(
        [
            {
                "timestamp":   a.timestamp,
                "term":        a.term,
                "context":     a.context,
                "speaker":     a.speaker,
                "frame_count": len(a.frame_paths),
            }
            for a in action_terms
        ],
        indent=2,
    )

    prompt = SOP_SYNTHESIS_V1.format(
        transcript=transcript_text,
        action_terms=action_list,
    )

    logger.info(f"[synth] Sending to {Config.llama.MODEL} "
                f"({len(prompt)} char prompt, {len(action_terms)} actions)...")

    response = ollama.chat(
        model=Config.llama.MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={
            "temperature": Config.llama.TEMPERATURE,
            "num_ctx":     Config.llama.CTX_WINDOW,
        }
    )

    raw = response["message"]["content"].strip()
    raw = raw.replace("```json", "").replace("```", "").strip()

    data = _parse_json_safe(raw)

    steps = _build_steps(data.get("steps", []), action_terms)

    doc = SOPDocument(
        title=data.get("title", _infer_title(video_path)),
        summary=data.get("summary", ""),
        scope=data.get("scope", ""),
        notes=data.get("notes", ""),
        video_source=str(video_path),
        generated_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        whisper_model=Config.whisper.MODEL,
        llama_model=Config.llama.MODEL,
        prompt_versions=PROMPT_VERSIONS,
        duration_seconds=duration_sec,
        steps=steps,
        raw_transcript=transcript_text,
    )

    logger.info(f"[synth] SOP generated: '{doc.title}' — {len(steps)} steps "
                f"(prompt version: {PROMPT_VERSIONS['sop_synthesis']})")
    return doc


def _build_steps(
    raw_steps: list[dict],
    action_terms: list[ActionTerm],
) -> list[SOPStep]:
    """
    Map raw LLaMA step dicts to SOPStep objects, attaching frame paths.

    Each action term is assigned to its single temporally-nearest step
    (rather than each step searching for a nearby action term). This
    guarantees every action term's frames end up on exactly one step —
    no step steals frames from another, and none get silently dropped
    when synthesis paraphrases a timestamp that drifts from extraction.
    Steps naturally accumulate multiple action terms' frames when LLaMA
    merges several micro-actions into a single step, per the prompt's
    merge instruction.
    """
    steps = [
        SOPStep(
            step_number=int(s.get("step_number", 0)),
            instruction=s.get("instruction", ""),
            rationale=s.get("rationale", ""),
            timestamp_source=float(s.get("timestamp_source", 0)),
            speaker=s.get("speaker", "SPEAKER_00"),
        )
        for s in raw_steps
    ]

    if not steps:
        return steps

    for action in action_terms:
        nearest = min(steps, key=lambda step: abs(step.timestamp_source - action.timestamp))
        nearest.frame_paths.extend(action.frame_paths)

    for step in steps:
        step.frame_count = len(step.frame_paths)

    return steps


def _infer_title(video_path: str) -> str:
    """Fall back to video filename if LLaMA doesn't return a title."""
    from pathlib import Path
    return Path(video_path).stem.replace("_", " ").replace("-", " ").title()


def _parse_json_safe(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        logger.warning(f"[synth] JSON parse failed ({e}). Attempting recovery...")
        start = text.find("{")
        end   = text.rfind("}") + 1
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end])
            except json.JSONDecodeError:
                pass
        logger.error("[synth] JSON recovery failed. Returning empty SOP.")
        return {}
