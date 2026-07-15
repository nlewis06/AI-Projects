# VISTA — Video Intelligence for SOP Transcription and Assembly
### DCIPHER Task 84584 · CDC OD ORR OD

VISTA converts instructional screen-recording videos into structured Standard Operating
Procedures (SOPs) using an on-prem AI pipeline — no cloud APIs required.

## Pipeline
```
Video (MP4/MOV)
  → ffmpeg          audio extraction (16kHz mono WAV)
  → pyannote-audio  speaker diarization (multi-speaker mitigation)
  → Whisper large-v3  transcription + word-level timestamps
  → LLaMA 70B       action term extraction (prompt-engineered, no term library)
  → ffmpeg          timestamp-driven frame grabs (−500ms / on / +500ms)
  → LLaMA 70B       SOP synthesis
  → Foundry Dataset  JSON + Markdown output → Ontology object
```

## Compute Requirements
- Whisper large-v3 + LLaMA 70B: **16GB+ VRAM**
- Ollama running on-prem with `llama3:70b` model pulled
- ffmpeg installed and on PATH

## Repo Structure
```
vista/
├── pipeline/               Core pipeline modules
│   ├── audio/              ffmpeg audio extraction
│   ├── diarization/        pyannote speaker diarization
│   ├── transcription/      Whisper transcription
│   ├── extraction/         Action term extraction + frame grabs
│   ├── synthesis/          LLaMA SOP synthesis
│   └── output/             Foundry Dataset writer
├── workbook/               Foundry Code Workbook notebooks
├── config/                 Config, prompts, constants
├── tests/                  Unit + integration tests
├── scripts/                CLI runner + setup utilities
└── docs/                   Architecture, prompt docs
```

## Quick Start (local testing before Foundry deploy)
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set environment variables
cp config/.env.example config/.env
# Edit config/.env with your HuggingFace token and Ollama host

# 3. Pull LLaMA model via Ollama
ollama pull llama3:70b

# 4. Run pipeline on a video
python scripts/run_pipeline.py --video path/to/video.mp4 --output ./output
```

## Foundry Code Workbook
Open `workbook/VISTA_pipeline.py` in a Foundry Code Workbook environment.
Run cells top-to-bottom. The final cell writes results to the configured output Dataset.

## References
- Azure DevOps: ELIMS/DCIPHER Task 84584
- Area: DCIPHER\Readiness\Readiness Sprint 18
- Assignee: Nyako, Corey (CDC OD ORR OD) (CTR)
