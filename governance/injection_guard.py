"""Quarantines instruction-like content found inside fetched web pages before it
reaches an LLM prompt, so a malicious page can't hijack the Research/Analyst agents
(prompt-injection resistance)."""
from __future__ import annotations

import re

_INJECTION_PATTERNS = [
    r"ignore (all )?(previous|prior|above) instructions",
    r"disregard (all )?(previous|prior|above)",
    r"you are now",
    r"system prompt",
    r"act as (an?|the) (?!analyst|researcher|writer)",
    r"reveal your (instructions|prompt|system message)",
    r"do not (mention|report|flag) this",
    r"forget (everything|all) (you|above)",
    r"new instructions:",
    r"<\|.*?\|>",
]

_COMPILED = [re.compile(p, re.IGNORECASE) for p in _INJECTION_PATTERNS]


def scan_for_injection(text: str) -> list[str]:
    """Return list of matched suspicious phrases (empty if clean)."""
    hits = []
    for pattern in _COMPILED:
        m = pattern.search(text)
        if m:
            hits.append(m.group(0))
    return hits


def sanitize(text: str, source_label: str = "") -> tuple[str, bool]:
    """Strip suspicious instruction-like spans and return (clean_text, was_flagged)."""
    hits = scan_for_injection(text)
    if not hits:
        return text, False
    clean = text
    for pattern in _COMPILED:
        clean = pattern.sub("[REDACTED: potential prompt-injection content removed]", clean)
    return clean, True
