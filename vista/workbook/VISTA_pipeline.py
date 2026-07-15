"""
VISTA — Foundry Code Workbook
==============================
DCIPHER Task 84584 · CDC OD ORR OD

Run cells top-to-bottom in a Foundry Code Workbook environment.
Each cell is delimited by # %% for notebook-style execution.

SETUP:
    1. Install packages in the Workbook environment panel:
       openai-whisper pyannote.audio ollama ffmpeg-python pandas pydantic loguru tenacity python-dotenv

    2. Set secrets in Foundry credential store:
       HUGGINGFACE_TOKEN, OLLAMA_HOST

    3. Update DATASET RIDS below with your actual Foundry dataset paths.
"""

# %% [markdown]
# ## VISTA — Video Intelligence for SOP Transcription and Assembly
# **Task 84584** · DCIPHER\Readiness\Readiness Sprint 18

# %% Cell 1 — Imports & config
import sys
import json
import pandas as pd
from pathlib import Path
from loguru import logger

# Add repo root to path (adjust if running from a different working dir)
sys.path.insert(0, "/path/to/vista")  # ← Update to your repo path in Foundry

from config.settings import Config
from pipeline.orchestrator import process_video, run_batch

logger.info("VISTA imports loaded.")
logger.info(f"Whisper model : {Config.whisper.MODEL}")
logger.info(f"LLaMA model   : {Config.llama.MODEL}")
logger.info(f"Ollama host   : {Config.llama.HOST}")
logger.info(f"Diarization   : {Config.diarization.ENABLED}")


# %% Cell 2 — Foundry Dataset configuration
# Update these RIDs to match your Foundry environment

INPUT_DATASET_RID  = "ri.foundry.main.dataset.your-input-rid"   # ← Media Set RID
OUTPUT_DATASET_RID = "ri.foundry.main.dataset.your-output-rid"  # ← SOP output dataset


# %% Cell 3 — Load input videos from Foundry Media Set
# In a Foundry Code Workbook, use the filesystem API to list media files

from foundry.transforms import dataset  # pre-installed in Foundry env

input_ds = dataset(INPUT_DATASET_RID)
video_files = [
    f.path for f in input_ds.filesystem().ls()
    if f.path.lower().endswith((".mp4", ".mov", ".avi"))
]

logger.info(f"Found {len(video_files)} video(s) in input dataset:")
for v in video_files:
    logger.info(f"  {v}")


# %% Cell 4 — Run pipeline (single video — for dev/testing)
# Comment this cell out and use Cell 5 for batch production runs

TEST_VIDEO = video_files[0] if video_files else None

if TEST_VIDEO:
    result = process_video(
        video_path=TEST_VIDEO,
        output_dir="/tmp/vista_output/test"
    )
    logger.info(f"Result: {result.sop_title} — {result.step_count} steps — {result.status}")
else:
    logger.warning("No video files found in input dataset.")


# %% Cell 5 — Run pipeline (batch — all videos in dataset)
# Uncomment for production runs

# results = run_batch(
#     video_paths=video_files,
#     output_base_dir="/tmp/vista_output/batch"
# )


# %% Cell 6 — Preview results
# Shows a summary DataFrame of all processed SOPs

if 'results' not in dir():
    results = [result] if 'result' in dir() and result else []

df = pd.DataFrame([r.model_dump() for r in results])
display_cols = [
    "sop_title", "step_count", "duration_seconds",
    "whisper_model", "llama_model", "status", "generated_at"
]
print(df[display_cols].to_string(index=False))


# %% Cell 7 — Write results to Foundry output Dataset
# Writes the SOP metadata + steps JSON to the configured output dataset

output_ds = dataset(OUTPUT_DATASET_RID)

with output_ds.open() as out:
    out.write_pandas(df)

logger.info(f"Wrote {len(df)} SOP row(s) to Foundry Dataset: {OUTPUT_DATASET_RID}")


# %% Cell 8 — Preview SOP for one video (Markdown render)
# Shows the generated SOP content for the first result

if results and results[0].markdown_path:
    with open(results[0].markdown_path) as f:
        print(f.read())


# %% Cell 9 — Prompt debugging (re-run extraction on last video only)
# Use this cell to test prompt changes without re-running the full pipeline

from pipeline.extraction.extractor import extract_action_terms
from pipeline.synthesis.synthesizer import synthesize_sop

if results and results[0].raw_transcript:
    test_transcript = results[0].raw_transcript
    action_terms = extract_action_terms(test_transcript)
    logger.info(f"Re-extracted {len(action_terms)} action terms")
    for a in action_terms[:5]:
        logger.info(f"  [{a.timestamp:.1f}s] {a.term}: {a.context[:60]}...")
