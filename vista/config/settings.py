"""
VISTA — Central configuration
All tuneable parameters live here. Override via environment variables or .env file.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")


class WhisperConfig:
    MODEL       = os.getenv("WHISPER_MODEL", "large-v3")
    LANGUAGE    = os.getenv("WHISPER_LANGUAGE", "en")
    DEVICE      = os.getenv("WHISPER_DEVICE", "cuda")   # "cpu" fallback
    BEAM_SIZE   = int(os.getenv("WHISPER_BEAM_SIZE", "5"))
    WORD_TIMESTAMPS = os.getenv("WHISPER_WORD_TIMESTAMPS", "true").lower() == "true"


class LlamaConfig:
    HOST        = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    MODEL       = os.getenv("LLAMA_MODEL", "llama3:70b")
    TEMPERATURE = float(os.getenv("LLAMA_TEMPERATURE", "0.1"))
    CTX_WINDOW  = int(os.getenv("LLAMA_CTX_WINDOW", "8192"))
    # Retry settings for Ollama calls
    MAX_RETRIES = int(os.getenv("LLAMA_MAX_RETRIES", "3"))
    RETRY_WAIT  = int(os.getenv("LLAMA_RETRY_WAIT", "5"))


class DiarizationConfig:
    ENABLED     = os.getenv("DIARIZE_ENABLED", "true").lower() == "true"
    HF_TOKEN    = os.getenv("HUGGINGFACE_TOKEN", "")
    MODEL       = "pyannote/speaker-diarization-3.1"
    MIN_SPEAKERS = int(os.getenv("DIARIZE_MIN_SPEAKERS", "1"))
    MAX_SPEAKERS = int(os.getenv("DIARIZE_MAX_SPEAKERS", "5"))


class FrameConfig:
    BEFORE_MS   = int(os.getenv("FRAME_BEFORE_MS", "500"))   # per task spec
    AFTER_MS    = int(os.getenv("FRAME_AFTER_MS", "500"))    # per task spec
    FORMAT      = os.getenv("FRAME_FORMAT", "png")
    MAX_FRAMES  = int(os.getenv("MAX_FRAMES", "50"))
    QUALITY     = int(os.getenv("FRAME_QUALITY", "2"))       # ffmpeg -q:v


class FoundryConfig:
    # Override these with your Foundry dataset RIDs
    INPUT_DATASET_RID  = os.getenv("FOUNDRY_INPUT_RID", "")
    OUTPUT_DATASET_RID = os.getenv("FOUNDRY_OUTPUT_RID", "")
    ONTOLOGY_RID       = os.getenv("FOUNDRY_ONTOLOGY_RID", "")


class PathConfig:
    OUTPUT_DIR  = Path(os.getenv("VISTA_OUTPUT_DIR", "./output"))
    TEMP_DIR    = Path(os.getenv("VISTA_TEMP_DIR", "/tmp/vista"))


# Convenience accessor
class Config:
    whisper      = WhisperConfig
    llama        = LlamaConfig
    diarization  = DiarizationConfig
    frames       = FrameConfig
    foundry      = FoundryConfig
    paths        = PathConfig
