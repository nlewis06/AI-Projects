# VISTA Architecture
## DCIPHER Task 84584 — OpenSense/Llama Integration for Video-Based SOP Generation

## Pipeline Stages

| Stage | Module | Model / Tool | Notes |
|-------|--------|-------------|-------|
| 1 | `pipeline/audio/extractor.py` | ffmpeg | 16kHz mono WAV |
| 2 | `pipeline/diarization/diarizer.py` | pyannote-audio 3.1 | Blocker mitigation: multi-speaker |
| 3 | `pipeline/transcription/transcriber.py` | Whisper large-v3 | Word-level timestamps |
| 4 | `pipeline/extraction/extractor.py` | LLaMA 70B (Ollama) | Action term extraction via prompt engineering |
| 5 | `pipeline/extraction/extractor.py` | ffmpeg | −500ms / on / +500ms frames |
| 6 | `pipeline/synthesis/synthesizer.py` | LLaMA 70B (Ollama) | SOP synthesis |
| 7 | `pipeline/output/writer.py` | — | JSON + Markdown + Foundry row |

## Blockers & Mitigations (from Task 84584)

### Blocker 1: Multiple speakers
- **Problem:** Whisper alone cannot distinguish speakers
- **Mitigation:** pyannote-audio runs before Whisper, assigns speaker labels per time segment

### Blocker 2: No action-term library
- **Problem:** No predefined list of action words exists for the domain
- **Mitigation:** Prompt engineering — LLaMA is given a broad set of example action verbs and tasked with identifying similar terms contextually

## Compute Requirements
- Whisper large-v3: ~10GB VRAM
- LLaMA 70B: ~40GB VRAM (or offloaded across GPU+CPU with Ollama)
- Recommended: NVIDIA A100 80GB or equivalent
- Fallback: LLaMA 8B runs on 8GB VRAM with accuracy tradeoff

## Data Flow
```
MP4/MOV
  ↓ ffmpeg
WAV (16kHz mono)
  ↓ pyannote
SpeakerMap {(start,end) → speaker}
  ↓ Whisper large-v3
List[TranscriptSegment]
  ↓ LLaMA 70B
List[ActionTerm] with timestamps
  ↓ ffmpeg (3 frames per action)
List[ActionTerm] with frame_paths
  ↓ LLaMA 70B
SOPDocument
  ↓ Writer
JSON + Markdown + PipelineResult (→ Foundry Dataset)
```

## Prompt Versioning
All prompts are in `config/prompts.py` and versioned via `PROMPT_VERSIONS`.
When prompts are updated, bump the version string so Foundry Dataset rows
are traceable to the exact prompt that generated them.
