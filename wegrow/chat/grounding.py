"""The grounding rules, defined once. [FR-08] [NFR-03] [NFR-05]

Every reading and every requirement the conversation keeps rests on words the
visitor actually wrote. These functions are the single owner of what "rests
on" means; nothing else in the code base re-implements them.
"""
from __future__ import annotations

import hashlib
import re
from typing import Iterable, List, Sequence, Set

MAX_STATEMENT_WORDS = 30
DUPLICATE_THRESHOLD = 0.8

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_NUM = re.compile(r"\d+(?:[.,]\d+)?")


def norm(s: str) -> str:
    """Whitespace collapsed, case folded, straight quotes. The only text
    normalisation used anywhere for matching."""
    s = (s or "").replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip().lower()


ELLIPSIS = re.compile(r"\s*(?:\.\.\.|\u2026)\s*")
MIN_SEGMENT_WORDS = 3


def quote_in(message: str, quote: str) -> bool:
    """A quote is grounded when it is a verbatim substring of the message,
    after norm(). A quote may skip words with an ellipsis, in which case every
    segment must be verbatim and at least three words long. An empty quote
    grounds nothing."""
    q = norm(quote)
    if not q:
        return False
    m = norm(message)
    segments = [seg.strip() for seg in ELLIPSIS.split(q) if seg.strip()]
    if len(segments) > 1:
        return all(seg in m and len(seg.split()) >= MIN_SEGMENT_WORDS for seg in segments)
    return q in m


def numbers(s: str) -> Set[str]:
    return set(_NUM.findall(s or ""))


def words(s: str) -> List[str]:
    return _WORD.findall(norm(s))


def word_count(s: str) -> int:
    return len((s or "").split())


def jaccard(a: str, b: str) -> float:
    wa, wb = set(words(a)), set(words(b))
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def is_duplicate(statement: str, existing: Iterable[str], threshold: float = DUPLICATE_THRESHOLD) -> bool:
    return any(jaccard(statement, e) >= threshold for e in existing)


def statement_findings(statement: str, quote: str, message: str, categories: Sequence[str],
                       category: str, existing: Iterable[str]) -> List[str]:
    """Why a requirement candidate is weak. Empty means it stands."""
    out: List[str] = []
    st = (statement or "").strip()
    if not st:
        out.append("empty statement")
    if word_count(st) > MAX_STATEMENT_WORDS:
        out.append(f"statement over {MAX_STATEMENT_WORDS} words")
    if not quote_in(message, quote):
        out.append("quote not in message")
    extra = numbers(st) - numbers(quote)
    if extra:
        out.append("numbers not in the quote: " + ", ".join(sorted(extra)))
    if category not in categories:
        out.append(f"category not in taxonomy ({category})")
    if st and is_duplicate(st, existing):
        out.append("duplicate of a requirement already captured")
    return out


def requirement_id(session_id: str, group: str, category: str, statement: str) -> str:
    """Content keyed, so the same statement in the same session is one row
    however many turns repeat it. [NFR-01]"""
    blob = "|".join([session_id, group, category, " ".join(words(statement))])
    return hashlib.sha256(blob.encode()).hexdigest()[:16]
