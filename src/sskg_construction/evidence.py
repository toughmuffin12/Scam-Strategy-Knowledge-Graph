"""Exact, deterministic evidence localization; never guesses among matches."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvidenceError(ValueError):
    reason: str
    quote: str

    def __str__(self) -> str:
        return f"{self.reason}: {self.quote!r}"


def locate_quote(text: str, quote: str) -> dict:
    if not isinstance(quote, str) or not quote.strip():
        raise EvidenceError("empty_quote", str(quote))
    matches: list[int] = []
    start = 0
    while True:
        found = text.find(quote, start)
        if found < 0:
            break
        matches.append(found)
        start = found + 1
    if not matches:
        raise EvidenceError("quote_not_found", quote)
    if len(matches) != 1:
        raise EvidenceError("ambiguous_quote", quote)
    begin = matches[0]
    return {"quote": quote, "start_char": begin, "end_char": begin + len(quote),
            "offset_unit": "unicode_codepoint", "end_inclusive": False}


def validate_span(text: str, span: dict) -> bool:
    try:
        start=span["start_char"]; end=span["end_char"]; quote=span["quote"]
        if isinstance(start,bool) or isinstance(end,bool) or not isinstance(start,int) or not isinstance(end,int): return False
        if not isinstance(quote,str) or not quote.strip() or start<0 or end<=start or end>len(text): return False
        return end-start==len(quote) and text[start:end]==quote
    except (KeyError, TypeError):
        return False
