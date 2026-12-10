"""
Deterministic grounding checks on a generated answer.

These do not judge fluency or whether the answer is complete. They catch the
failures that matter most for a legal answer, and they catch them without a judge
model:

  unknown_citations     the answer cites [Pn] with no such passage
  uncited_answer        the answer makes claims but cites nothing
  ungrounded_numbers    a figure in the answer appears in none of the cited passages
  ungrounded_sections   the answer names a section that no passage is about
  malformed_output      the model reply was not the JSON the prompt asked for

Numbers are compared after two normalisations: Bangla digits become ASCII, and
thousands separators are removed (so "১২,৫০০", "12,500" and "12500" all match).

Single-digit numbers are not checked. They are too often list markers or ordinals,
and checking them produces noise rather than signal. This is a limit, not a feature.
"""

import json
import re
from typing import Any, Dict, List, Optional

_BANGLA_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")

CITE_RE = re.compile(r"\[(P\d+)\]")
# "section 26", "s. 26", "s.26", "sections 26", "ss. 26", "ধারা ২৬" (after digit mapping)
SECTION_RE = re.compile(r"(?:\bsections?\b|\bss?\.|\bধারা)\s*(\d+[A-Za-z]?)", re.IGNORECASE)
NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")


def normalise(text: str) -> str:
    """Bangla digits to ASCII, and thousands separators removed between digits."""
    text = (text or "").translate(_BANGLA_DIGITS)
    return re.sub(r"(?<=\d),(?=\d{3})", "", text)


def numbers_in(text: str, min_digits: int = 2) -> List[str]:
    """Numbers of at least min_digits digits, after normalisation."""
    out = []
    for m in NUMBER_RE.findall(normalise(text)):
        whole = m.split(".")[0]
        if len(whole) >= min_digits:
            out.append(m)
    return out


def section_refs_in(text: str) -> List[str]:
    return [m.upper() for m in SECTION_RE.findall(normalise(text))]


def parse_reply(raw: str) -> Dict[str, Any]:
    """Parse the model reply into {answer, abstain}. Tolerates a ```json fence.

    Raises ValueError when the reply is not usable. The caller records that as
    malformed_output; it is never silently turned into an empty answer.
    """
    text = (raw or "").strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("reply is not JSON: %s" % exc) from exc
    if not isinstance(obj, dict) or not isinstance(obj.get("answer"), str):
        raise ValueError("reply JSON lacks a string 'answer' field")
    abstain = obj.get("abstain", False)
    if not isinstance(abstain, bool):
        raise ValueError("'abstain' must be a boolean")
    return {"answer": obj["answer"].strip(), "abstain": abstain}


def run_checks(
    answer: str,
    passages: List[Dict[str, Any]],
    abstain: bool,
) -> Dict[str, Any]:
    """Grounding checks for one answer. Returns the flags and the reasons."""
    by_alias = {p["alias"]: p for p in passages}
    cited = list(dict.fromkeys(CITE_RE.findall(answer)))  # ordered, de-duplicated

    unknown = [c for c in cited if c not in by_alias]
    uncited = (not abstain) and bool(answer.strip()) and not cited

    # Text and section numbers the answer may rely on: the cited passages if there
    # are any, otherwise all passages. Citing the wrong passage then fails below.
    scope = [by_alias[c] for c in cited if c in by_alias] or list(passages)
    scope_text = " ".join(p["text"] for p in scope)
    scope_sections = {s.upper() for p in scope for s in p["section_numbers"]}
    all_sections = {s.upper() for p in passages for s in p["section_numbers"]}

    # Numbers are compared on the answer with citation markers removed,
    # so "[P1]" can never be read as a figure.
    body = CITE_RE.sub("", answer)
    ungrounded_numbers = [
        n for n in numbers_in(body) if n not in numbers_in(scope_text)
    ]

    # A section named in the answer must be one that a passage is about. Checked
    # against all passages, not just the cited ones, so a grounded section cited
    # from the wrong passage is reported as a citation problem, not a fabrication.
    named_sections = section_refs_in(body)
    ungrounded_sections = [s for s in named_sections if s not in all_sections]
    misattributed_sections = [
        s for s in named_sections if s in all_sections and s not in scope_sections
    ]

    ok = not (
        unknown or uncited or ungrounded_numbers or ungrounded_sections or misattributed_sections
    )
    return {
        "ok": ok,
        "abstain": bool(abstain),
        "cited_aliases": cited,
        "unknown_citations": unknown,
        "uncited_answer": uncited,
        "ungrounded_numbers": ungrounded_numbers,
        "ungrounded_sections": ungrounded_sections,
        "misattributed_sections": misattributed_sections,
        "named_sections": named_sections,
    }


def gold_checks(
    result: Dict[str, Any],
    row: Dict[str, Any],
) -> Dict[str, Optional[bool]]:
    """Checks against one gold row (eval/test_queries.json).

    None means the gold row does not define that check. Only the checks a gold row
    actually defines are scored, so a missing gold field is never a silent pass.
    """
    answer = result.get("answer") or ""
    checks_in = result.get("checks") or {}
    out: Dict[str, Optional[bool]] = {}

    # Figure: the first integer of gold_figure must appear in the answer.
    fig = str(row.get("gold_figure") or "")
    m = re.match(r"\s*(\d{2,})", fig)
    out["figure_present"] = (m.group(1) in numbers_in(answer)) if m else None

    # Section: the gold section must be named in the answer.
    gsec = str(row.get("gold_section_number") or "")
    if gsec.upper().startswith("NONE"):
        # Fabrication item: must abstain and name no section. A "no_passages" result has no
        # checks block (the model was never called) but did abstain, with no answer text, so
        # it passes; reading abstain only from checks scored that correct abstention a fail.
        abstained = checks_in.get("abstain") if checks_in else result.get("abstain")
        out["abstains_when_no_provision"] = bool(abstained) and not checks_in.get("named_sections")
        out["section_present"] = None
    else:
        sm = re.match(r"\s*(\d+[A-Za-z]?)", gsec)
        named = {s.upper() for s in (checks_in.get("named_sections") or [])}
        out["section_present"] = (sm.group(1).upper() in named) if sm else None
        out["abstains_when_no_provision"] = None

    out["grounded"] = bool(checks_in.get("ok")) if checks_in else None
    return out
