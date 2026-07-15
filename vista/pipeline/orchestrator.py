"""
VISTA — Pipeline orchestrator
Runs all 7 stages end-to-end for a single video file.
Called from the Foundry Code Workbook or the CLI runner.
"""

import tempfile
import time
from pathlib import Path

from loguru import logger

from config.settings import Config
from pipeline.audio.extractor      import extract_audio, get_video_duration
from pipeline.diarization.diarizer import diarize
from pipeline.transcription.transcriber import transcribe, segments_to_text
from pipeline.extraction.extractor  import extract_action_terms, extract_frames
from pipeline.synthesis.synthesizer import synthesize_sop
from pipeline.output.writer         import save_sop, to_foundry_row
from pipeline.models                import PipelineResult


def process_video(video_path: str, output_dir: str = None) -> PipelineResult:
    """
    Run the full VISTA pipeline for a single video.

    Stages:
        1. ffmpeg      → audio extraction
        2. pyannote    → speaker diarization
        3. Whisper     → transcription + timestamps
        4. LLaMA 70B   → action term extraction
        5. ffmpeg      → timestamp-driven frame grabs
        6. LLaMA 70B   → SOP synthesis
        7. Writer      → JSON + Markdown + Foundry row

    Args:
        video_path:  Path to input video (MP4, MOV, AVI)
        output_dir:  Where to write SOP files (defaults to Config.paths.OUTPUT_DIR)

    Returns:
        PipelineResult — a Foundry Dataset row dict
    """
    video_path = str(video_path)
    output_dir = output_dir or str(
        Config.paths.OUTPUT_DIR / Path(video_path).stem
    )
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    logger.info(f"\n{'='*60}")
    logger.info(f"VISTA — Processing: {Path(video_path).name}")
    logger.info(f"{'='*60}\n")

    try:
        Config.paths.TEMP_DIR.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=Config.paths.TEMP_DIR) as tmp:
            # ── Stage 1: Audio extraction ──────────────────────────────────
            audio_path   = extract_audio(video_path, tmp)
            duration_sec = get_video_duration(video_path)

            # ── Stage 2: Speaker diarization ───────────────────────────────
            speaker_map  = diarize(audio_path)

            # ── Stage 3: Transcription ─────────────────────────────────────
            segments     = transcribe(audio_path, speaker_map)
            transcript   = segments_to_text(segments)

            # ── Stage 4: Action term extraction ────────────────────────────
            action_terms = extract_action_terms(transcript)

            # ── Stage 5: Frame extraction ──────────────────────────────────
            action_terms = extract_frames(video_path, action_terms, output_dir)

            # ── Stage 6: SOP synthesis ─────────────────────────────────────
            sop_doc      = synthesize_sop(
                segments=segments,
                action_terms=action_terms,
                transcript_text=transcript,
                video_path=video_path,
                duration_sec=duration_sec,
            )

            # ── Stage 7: Write outputs ─────────────────────────────────────
            output_paths = save_sop(sop_doc, output_dir)
            result       = to_foundry_row(sop_doc, output_paths)

        elapsed = time.time() - t0
        logger.info(
            f"\n[VISTA] ✓ Done in {elapsed:.1f}s — "
            f"'{sop_doc.title}' — {len(sop_doc.steps)} steps\n"
        )
        return result

    except Exception as e:
        elapsed = time.time() - t0
        logger.error(f"[VISTA] ✗ Pipeline failed after {elapsed:.1f}s: {e}")
        return PipelineResult(
            sop_title="",
            video_source=video_path,
            generated_at="",
            whisper_model=Config.whisper.MODEL,
            llama_model=Config.llama.MODEL,
            duration_seconds=0.0,
            step_count=0,
            status="error",
            error_message=str(e),
        )


def run_batch(video_paths: list[str], output_base_dir: str = None) -> list[PipelineResult]:
    """
    Run the pipeline for a list of videos.
    Returns a list of PipelineResult objects ready to write to a Foundry Dataset.

    Args:
        video_paths:     List of video file paths
        output_base_dir: Base directory — each video gets its own subdirectory

    Returns:
        List of PipelineResult objects
    """
    base = Path(output_base_dir or Config.paths.OUTPUT_DIR)
    results = []

    for i, video_path in enumerate(video_paths):
        logger.info(f"\n[batch] Video {i+1}/{len(video_paths)}: {video_path}")
        result = process_video(
            video_path,
            output_dir=str(base / Path(video_path).stem),
        )
        results.append(result)

    success = sum(1 for r in results if r.status == "success")
    logger.info(f"\n[batch] Complete — {success}/{len(results)} succeeded.")
    return results
