"""
VISTA — Pydantic data models
Typed contracts between pipeline stages.
"""

from __future__ import annotations
from dataclasses import field
from pydantic import BaseModel
from typing import Optional


class TranscriptSegment(BaseModel):
    start:   float
    end:     float
    text:    str
    speaker: str = "SPEAKER_00"


class ActionTerm(BaseModel):
    timestamp:   float
    term:        str
    context:     str
    speaker:     str = "SPEAKER_00"
    frame_paths: list[str] = field(default_factory=list)

    class Config:
        arbitrary_types_allowed = True


class SOPStep(BaseModel):
    step_number:       int
    instruction:       str
    rationale:         str = ""
    timestamp_source:  float
    speaker:           str = "SPEAKER_00"
    frame_paths:       list[str] = []
    frame_count:       int = 0


class SOPDocument(BaseModel):
    title:            str
    summary:          str = ""
    scope:            str = ""
    notes:            str = ""
    video_source:     str
    generated_at:     str
    whisper_model:    str
    llama_model:      str
    prompt_versions:  dict[str, str] = {}
    duration_seconds: float = 0.0
    steps:            list[SOPStep] = []
    raw_transcript:   str = ""


class PipelineResult(BaseModel):
    """Row written to Foundry Dataset."""
    sop_title:        str
    video_source:     str
    generated_at:     str
    whisper_model:    str
    llama_model:      str
    duration_seconds: float
    step_count:       int
    summary:          str = ""
    json_path:        str = ""
    markdown_path:    str = ""
    raw_transcript:   str = ""
    steps_json:       str = ""
    status:           str = "success"
    error_message:    str = ""
    prompt_versions:  str = ""
