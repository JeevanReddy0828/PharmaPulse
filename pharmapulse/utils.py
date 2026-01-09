from __future__ import annotations
import re
from datetime import datetime
from typing import Optional

_WS = re.compile(r"\s+")

def clean_text(s: str) -> str:
    s = (s or "").strip()
    s = s.replace("\r", " ").replace("\n", " ")
    s = _WS.sub(" ", s)
    return s

def parse_date(s: str) -> Optional[datetime]:
    if not s or not isinstance(s, str):
        return None
    # UCI drug review uses formats like "May 12, 2014"
    try:
        return datetime.strptime(s.strip(), "%B %d, %Y")
    except Exception:
        return None
