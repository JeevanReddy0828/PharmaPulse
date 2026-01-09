from __future__ import annotations
import re
from dataclasses import dataclass
from typing import List, Dict

# Small starter lexicon (expand anytime)
SIDE_EFFECT_TERMS = [
    "nausea", "headache", "insomnia", "fatigue", "dizziness", "anxiety", "weight gain",
    "weight loss", "dry mouth", "brain fog", "constipation", "diarrhea", "rash", "vomit",
    "sleepy", "drowsy", "panic", "palpitations"
]

@dataclass(frozen=True)
class SideEffectHit:
    term: str
    count: int

def count_side_effect_terms(text: str) -> Dict[str, int]:
    t = (text or "").lower()
    hits: Dict[str, int] = {}
    for term in SIDE_EFFECT_TERMS:
        # simple whole-word-ish match, allow spaces
        pattern = r"\b" + re.escape(term).replace("\ ", r"\s+") + r"\b"
        c = len(re.findall(pattern, t))
        if c:
            hits[term] = c
    return hits

def has_any_side_effect(text: str) -> int:
    return 1 if count_side_effect_terms(text) else 0
