"""
VISTA — CLI runner for local testing before Foundry deployment.

Usage:
    python scripts/run_pipeline.py --video path/to/video.mp4
    python scripts/run_pipeline.py --video v1.mp4 v2.mp4 --output ./output
    python scripts/run_pipeline.py --video demo.mp4 --no-diarize --model medium
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger
from config.settings import Config
from pipeline.orchestrator import process_video, run_batch


def main():
    parser = argparse.ArgumentParser(
        description="VISTA — Video Intelligence for SOP Transcription and Assembly"
    )
    parser.add_argument(
        "--video", nargs="+", required=True,
        help="Path(s) to video file(s)"
    )
    parser.add_argument(
        "--output", default="./output",
        help="Output directory (default: ./output)"
    )
    parser.add_argument(
        "--model", default=None,
        help="Whisper model override (large-v3, medium, small)"
    )
    parser.add_argument(
        "--llama", default=None,
        help="LLaMA model override (llama3:70b, llama3:8b)"
    )
    parser.add_argument(
        "--no-diarize", action="store_true",
        help="Skip pyannote diarization (single-speaker video confirmed)"
    )
    args = parser.parse_args()

    # Apply overrides
    if args.model:
        Config.whisper.MODEL = args.model
    if args.llama:
        Config.llama.MODEL = args.llama
    if args.no_diarize:
        Config.diarization.ENABLED = False

    logger.info(f"VISTA — Whisper: {Config.whisper.MODEL} · LLaMA: {Config.llama.MODEL}")

    if len(args.video) == 1:
        result = process_video(args.video[0], output_dir=args.output)
        _print_summary([result])
    else:
        results = run_batch(args.video, output_base_dir=args.output)
        _print_summary(results)


def _print_summary(results):
    print(f"\n{'─'*60}")
    print("  VISTA RESULTS")
    print(f"{'─'*60}")
    for r in results:
        status = "✓" if r.status == "success" else "✗"
        print(f"  {status} {r.sop_title or r.video_source}")
        if r.status == "success":
            print(f"    Steps: {r.step_count}  |  Duration: {r.duration_seconds:.0f}s")
            print(f"    Output: {r.json_path}")
        else:
            print(f"    Error: {r.error_message}")
    print(f"{'─'*60}\n")
    print("⚠  FOR EDUCATIONAL / INTERNAL USE — NOT FOR PUBLIC RELEASE\n")


if __name__ == "__main__":
    main()
