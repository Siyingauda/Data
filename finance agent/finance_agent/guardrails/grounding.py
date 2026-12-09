"""Deterministic grounding check for composed answers.

Rule: every number in the answer must appear in tool output (allowing for
display rounding and k/million scaling), and every citation must be one the
tools actually returned. The model is NOT allowed to do its own arithmetic:
a total or difference it computed itself fails the check by design.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

CITE = re.compile(r"\[([A-Za-z0-9_:\-#@./]+)\]")
LIST_MARK = re.compile(r"^\s*\d+[.)]\s", re.M)
SMALL_INT_MAX = 12  # bare integers up to 12 ("top 3", "5 suppliers") are treated as counts, not figures
DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
ID = re.compile(r"\b[A-Z]{2,5}-\d{3,5}(?:-\d{2,5})?(?:#\d+)?\b")   # CON-2025-004#5, SUP-007, INV-00012
NUM = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?(?:\s?(?:million|m\b|k\b|%))?", re.I)


@dataclass
class GroundingReport:
    ok: bool
    unsupported_numbers: list[str] = field(default_factory=list)
    unknown_citations: list[str] = field(default_factory=list)


def _numbers_in(obj) -> list[float]:
    text = json.dumps(obj, default=str)
    text = DATE.sub(" ", text)
    out = []
    for tok in re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", "")):
        try:
            out.append(float(tok))
        except ValueError:
            pass
    return out


def _parse(tok: str) -> tuple[float, int, float]:
    """-> (value as written, decimals shown, scale)"""
    t = tok.lower().replace(",", "").strip()
    scale = 1.0
    if t.endswith("million"):
        scale, t = 1e6, t[:-7]
    elif t.endswith("m"):
        scale, t = 1e6, t[:-1]
    elif t.endswith("k"):
        scale, t = 1e3, t[:-1]
    t = t.rstrip("%").strip()
    dec = len(t.split(".")[1]) if "." in t else 0
    return float(t), dec, scale


def _supported(tok: str, allowed: list[float]) -> bool:
    v, dec, scale = _parse(tok)
    for a in allowed:
        for cand in (a, abs(a)):  # sign may be stated in words ("a credit balance of 466,488")
            if round(cand / scale, dec) == round(v, dec) or abs(cand - v) < 0.005:
                return True
    return False


def check(answer: str, tool_results: list[dict], allowed_citations: set[str], question: str = "") -> GroundingReport:
    # Figures the user stated themselves ("45 days overdue") may be echoed back.
    allowed = _numbers_in(tool_results) + _numbers_in(question)
    cites = CITE.findall(answer)
    body = CITE.sub(" ", answer)
    body = LIST_MARK.sub(" ", DATE.sub(" ", ID.sub(" ", body)))
    bad_nums = []
    for t in NUM.findall(body):
        t = t.strip()
        if re.fullmatch(r"\d+", t) and int(t) <= SMALL_INT_MAX:
            continue
        if not _supported(t, allowed):
            bad_nums.append(t)
    bad_cites = [c for c in cites if c not in allowed_citations]
    return GroundingReport(not bad_nums and not bad_cites, bad_nums, bad_cites)
