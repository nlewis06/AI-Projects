"""
VISTA — LLaMA prompt templates
All prompts are versioned here so they can be tuned independently of pipeline logic.
Blocker mitigation: no action-term library → these prompts ARE the term detection system.
"""

# ── v1.0 — Action term extraction ─────────────────────────────────────────────
ACTION_EXTRACTION_V1 = """\
You are an expert at analyzing instructional video transcripts to identify procedural actions.

Below is a timestamped transcript from a screen-recording walkthrough video.
Speaker labels are included where diarization was available.

YOUR TASK:
Identify every moment where the speaker describes performing an action on screen.
Action-oriented words include (but are not limited to):
  click, select, navigate, open, close, enter, type, drag, scroll, press,
  submit, upload, download, copy, paste, check, uncheck, expand, collapse,
  right-click, double-click, hover, search, filter, save, delete, create,
  configure, enable, disable, toggle, refresh, log in, log out, go to.

For each action identified, extract:
- The EXACT timestamp in seconds from the transcript marker (e.g. [12.5s] → 12.5)
- The action verb (single word or short phrase)
- The full sentence describing what is being done
- The speaker label

Return ONLY valid JSON — no explanation, no markdown, no preamble.

OUTPUT FORMAT:
[
  {{
    "timestamp": <float>,
    "term": "<action verb>",
    "context": "<full sentence describing the action>",
    "speaker": "<speaker label>"
  }}
]

TRANSCRIPT:
{transcript}
"""

# ── v1.0 — SOP synthesis ──────────────────────────────────────────────────────
SOP_SYNTHESIS_V1 = """\
You are an expert technical writer specializing in Standard Operating Procedures (SOPs)
for government and healthcare organizations.

You have been given:
1. A timestamped transcript from an instructional screen-recording video
2. A list of action terms with their video timestamps
3. The number of frames captured at each action timestamp

YOUR TASK:
Produce a structured, numbered SOP document from this material.

RULES:
- Each SOP step must correspond to a real, verifiable action in the transcript
- Write steps as clear imperative instructions (e.g. "Click the Submit button in the top-right corner")
- Be specific — include UI element names, field names, button labels exactly as mentioned
- Group closely related micro-actions into a single step (e.g. "enter username" + "enter password" = one step)
- Include the timestamp source for traceability
- Do NOT invent steps not supported by the transcript
- Do NOT include conversational filler or commentary as steps
- Return ONLY valid JSON — no markdown, no explanation, no preamble

OUTPUT FORMAT:
{{
  "title": "<descriptive SOP title inferred from content>",
  "summary": "<1-2 sentence description of what this procedure accomplishes>",
  "scope": "<who this procedure applies to, inferred from context>",
  "steps": [
    {{
      "step_number": <int>,
      "instruction": "<clear imperative instruction>",
      "rationale": "<why this step matters, if apparent — else empty string>",
      "timestamp_source": <float seconds>,
      "speaker": "<speaker label>",
      "frame_count": <int — number of frames captured at this timestamp>
    }}
  ],
  "notes": "<any important warnings, prerequisites, or caveats from the transcript>"
}}

TRANSCRIPT:
{transcript}

ACTION TERMS:
{action_terms}
"""

# Prompt version registry — bump version when prompts change for traceability
PROMPT_VERSIONS = {
    "action_extraction": "v1.0",
    "sop_synthesis":     "v1.0",
}
