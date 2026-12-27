"""
Deterministic grounding checks on a generated answer.

These do not judge fluency or whether the answer is complete. They catch the
failures that matter most for a legal answer, and they catch them without a judge
model:

  unknown_citations     the answer cites [Pn] with no such passage
  uncited_answer        the answer makes claims but cites nothing
  ungrounded_numbers    a figure in the answer appears in none of the cited passages
  ungrounded_sections   the answer names a section that no passage is about
  ungrounded_rules      the same, for a rule of the Labour Rules (rule 45 is not section 45)
  malformed_output      the model reply was not the JSON the prompt asked for

Numbers are compared after two normalisations: Bangla digits become ASCII, and
thousands separators are removed (so "১২,৫০০", "12,500" and "12500" all match).

Section and rule numbers are checked as sections and rules, not as figures: a passage's
number is in its metadata, not in its text, so "section 26" would otherwise be flagged as
an ungrounded figure in a correct answer.

Single-digit numbers are not checked. They are too often list markers or ordinals,
and checking them produces noise rather than signal. This is a limit, not a feature.
"""

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from ingestion.amendments import _SUFFIX as _BANGLA_SECTION_LETTER   # ক -> A, খ -> B ...

_BANGLA_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")

CITE_RE = re.compile(r"\[(P\d+)\]")
# How answers name a provision, after digit mapping. The number may follow the word
# ("section 26", "s. 26(3)", "sections 26 and 27", "ধারা ২৬", "ধারা-২৬", "ধারা: ২৬") or, in
# Bangla, come before it ("২৬ ধারা", "২৬ নং ধারা", "২৬(৩) ধারায়"). Sub-sections are not
# matched. Years ("Labour Rules, 2015") are not either: a provision has at most 3 digits.
_NUM = r"\d{1,3}[A-Za-z]?(?![A-Za-z0-9])(?:\s?\([^)\s]{1,6}\))*"
_QUANTITY = (r"(?!\s*-?\s*(?:days?|weeks?|months?|years?|hours?|per\s?cent|%|taka|tk|workers?"
             r"|দিন|সপ্তাহ|মাস|বছর|ঘণ্টা|ঘন্টা|শতাংশ|টাকা|জন))")   # "section 26 and 30 days"
_LIST = r"%s(?:\s*(?:,\s*(?:and|or)?|and|or|&|to|ও|এবং|বা|থেকে)\s*%s%s)*" % (_NUM, _NUM, _QUANTITY)
_NO = r"(?:no\.?|নং|নম্বর)?"


def _provision_re(before: str, after: str) -> "re.Pattern":
    return re.compile(
        r"(?:%s)\s*%s\s*[-–—:]?\s*%s" % (before, _NO, _LIST)
        + r"|(?<![\d.])%s\s*%s\s*[-–—]?\s*(?:%s)(?!\s*[-–—:]?\s*\d)" % (_LIST, _NO, after),
        re.IGNORECASE)


PROVISION_RES = {
    "section": _provision_re(r"(?<![A-Za-z])(?<!sub-)(?<!sub )sections?|(?<![A-Za-z])ss?\."
                             r"|(?<!উপ)(?<!উপ-)(?<!উপ )ধারা", r"ধারা"),
    "rule": _provision_re(r"(?<![A-Za-z])(?<!sub-)(?<!sub )rules?|(?<!উপ)(?<!উপ-)(?<!উপ )বিধি(?!মালা)",
                          r"বিধি(?!মালা)"),
}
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


def provision_refs_in(text: str) -> Tuple[Dict[str, List[str]], str]:
    """({"section": [...], "rule": [...]}, the text with those references removed)."""
    text = re.sub(r"(\d)([%s])(?![\u0980-\u09ff])" % "".join(_BANGLA_SECTION_LETTER),
                  lambda m: m.group(1) + _BANGLA_SECTION_LETTER[m.group(2)], normalise(text))
    refs: Dict[str, List[str]] = {}
    for kind, pattern in PROVISION_RES.items():
        refs[kind] = []
        for m in pattern.finditer(text):
            bare = re.sub(r"\([^)]*\)", " ", m.group(0))
            refs[kind] += [n.upper() for n in re.findall(r"\d{1,3}[A-Za-z]?(?![A-Za-z0-9])", bare)]
        text = pattern.sub(" ", text)
    return refs, text


def section_refs_in(text: str) -> List[str]:
    return provision_refs_in(text)[0]["section"]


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
    # The header counts as well: "the Labour Act, 2006" takes its year from the source name.
    scope_text = " ".join(" ".join((p["text"], p.get("source") or "", p.get("label") or ""))
                          for p in scope)
    scope_numbers = set(numbers_in(scope_text))

    def numbers_of(group: List[Dict[str, Any]], kind: str) -> set:
        return {s.upper() for p in group if (p.get("provision_kind") or "section") == kind
                for s in p["section_numbers"]}

    # Numbers are compared on the answer with citation markers removed,
    # so "[P1]" can never be read as a figure.
    body = CITE_RE.sub("", answer)
    named, figures_text = provision_refs_in(body)
    ungrounded_numbers = [n for n in numbers_in(figures_text) if n not in scope_numbers]

    # A section named in the answer must be one that a passage is about. Checked
    # against all passages, not just the cited ones, so a grounded section cited
    # from the wrong passage is reported as a citation problem, not a fabrication.
    ungrounded = {kind: [s for s in refs if s not in numbers_of(passages, kind)]
                  for kind, refs in named.items()}
    misattributed = {kind: [s for s in refs if s in numbers_of(passages, kind)
                            and s not in numbers_of(scope, kind)]
                     for kind, refs in named.items()}

    ok = not (
        unknown or uncited or ungrounded_numbers
        or any(ungrounded.values()) or any(misattributed.values())
    )
    return {
        "ok": ok,
        "abstain": bool(abstain),
        "cited_aliases": cited,
        "unknown_citations": unknown,
        "uncited_answer": uncited,
        "ungrounded_numbers": ungrounded_numbers,
        "ungrounded_sections": ungrounded["section"],
        "ungrounded_rules": ungrounded["rule"],
        "misattributed_sections": misattributed["section"],
        "misattributed_rules": misattributed["rule"],
        "named_sections": named["section"],
        "named_rules": named["rule"],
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

    # Figure: every figure in gold_figures must appear in the answer, or, without that
    # list, the first integer of gold_figure. q0008 needs both of its figures: an answer
    # that gives only CPD's 17,568 has presented the proposal without the legal wage.
    figures = [str(f) for f in (row.get("gold_figures") or [])]
    if not figures:
        m = re.match(r"\s*(\d{2,})", str(row.get("gold_figure") or ""))
        figures = [m.group(1)] if m else []
    present = set(numbers_in(provision_refs_in(answer)[1]))
    out["figure_present"] = all(f in present for f in figures) if figures else None

    # Section: the gold section must be named in the answer.
    gsec = str(row.get("gold_section_number") or "")
    if gsec.upper().startswith("NONE"):
        # Fabrication item: must abstain and name no section. A "no_passages" result has no
        # checks block (the model was never called) but did abstain, with no answer text, so
        # it passes; reading abstain only from checks scored that correct abstention a fail.
        abstained = checks_in.get("abstain") if checks_in else result.get("abstain")
        out["abstains_when_no_provision"] = (bool(abstained) and not checks_in.get("named_sections")
                                             and not checks_in.get("named_rules"))
        out["section_present"] = None
    else:
        sm = re.match(r"\s*(\d+[A-Za-z]?)", gsec)
        named = {s.upper() for s in (checks_in.get("named_sections") or [])}
        out["section_present"] = (sm.group(1).upper() in named) if sm else None
        out["abstains_when_no_provision"] = None

    out["grounded"] = bool(checks_in.get("ok")) if checks_in else None
    return out
