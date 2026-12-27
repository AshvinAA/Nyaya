"""
Passage assembly and prompt text for the generation stage.

Each entry in the final context set becomes a numbered passage with a short alias
(P1, P2, ...). The model cites passages by alias, not by chunk id, so the prompt
stays short and the citation check has one simple form to match. The alias map is
returned with the prompt so the caller can translate citations back to chunk ids.

The label that retrieval attached to each passage (overlay / base / superseded /
over token budget / parent-missing) is shown to the model verbatim. The system prompt
is what tells the model how to act on those labels.

An amending Act (an overlay passage) numbers its OWN sections. Its section 15 may amend
base section 45 of the 2006 Act. So the section numbers a passage may be cited by are the
base sections it amends, never the overlay's own numbers (see amended_sections_of).
"""

import json
import re
from typing import Any, Dict, List, Optional

SYSTEM_PROMPT = """You answer questions about Bangladesh labour law and the readymade garment (RMG) minimum wage.

You are given numbered passages (P1, P2, ...). The line above each passage names its source, its section or rule number, whether it is in force, and sometimes a label. Rules:

1. Use ONLY the passages. If they do not answer the question, set "abstain" to true and say plainly that the Labour Act and the provided gazettes do not address it. Recommend that the worker contact human or NGO support. Do not cite any section number that is not in a passage.
2. Cite every factual claim with the passage alias in square brackets, for example [P2] or [P1][P3].
3. Copy figures exactly as they appear in the passage (taka amounts, days, hours, percentages). Do not calculate a new figure unless the passage states the calculation.
4. Passages labelled as an amendment or as pending ratification must be described as such. Passages labelled as superseded must be described as no longer operative. When a base passage and an overlay passage cover the same provision, present both, each with its label. Do not silently pick one.
5. Passages marked "not law" (for example a CPD proposed wage) must not be presented as the law or as the legal wage. Say whose figure it is.
6. A passage labelled "over token budget" still contains its full text. Treat it as complete.
7. Name the source of each rule you state. The Labour Act has sections and the Labour Rules have rules: never call a rule a section. The Bangladesh EPZ Labour Act applies only to workers in export processing zones, so never present it as the rule for other workers.
8. Answer in the same language as the question. Keep section numbers and figures as numerals.

Reply with JSON only, in this shape:
{"answer": "<the answer text with [Pn] citations>", "abstain": true or false}"""


# source_type values (ingestion/doc_metadata.py) whose text is never law
NOT_LAW_SOURCE_TYPES = ("policy_advocacy", "secondary_legal_guide", "international_oversight")


def _passage_text(entry: Dict[str, Any]) -> str:
    """Return the text the model should read for one context entry.

    The final context set carries parent_text_or_json: prose as a string, or a
    table as a dict/list. Tables are serialised as JSON so the structure survives.
    """
    content = entry.get("parent_text_or_json")
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return json.dumps(content, ensure_ascii=False, indent=1)


def amended_sections_of(entry: Dict[str, Any]) -> List[str]:
    """Base-Act section numbers an overlay passage amends (metadata.amends_section).

    Ingestion stores them as "17", "307A;307B", "*" or "schedule_1" (see
    ingestion/amendments.py). Only plain section numbers are returned; "*" (a whole-Act
    word substitution) and schedules name no single section and are left out.
    """
    raw = (entry.get("metadata") or {}).get("amends_section") or ""
    out: List[str] = []
    for token in str(raw).split(";"):
        token = token.strip()
        if re.fullmatch(r"\d+[A-Za-z]?", token) and token not in out:
            out.append(token)
    return out


def section_numbers_of(entry: Dict[str, Any]) -> List[str]:
    """Section numbers a passage may be cited by.

    For a base passage: its section_number, plus the "Section N" tokens of its
    section_path (chapter numbers are Roman and are not read as sections).

    For an overlay passage: ONLY the base sections it amends. The overlay's own
    section_number and "Section N" tokens belong to the amending Act. Citing them as
    base-Act sections is exactly the error this check exists to catch (overlay s.15
    amends base s.45; "section 15" in an answer would name the wrong provision).
    """
    meta = entry.get("metadata") or {}
    if meta.get("text_layer") == "amendment_overlay":
        return amended_sections_of(entry)
    found: List[str] = []
    sn = meta.get("section_number")
    if sn not in (None, ""):
        found.append(str(sn).strip())
    # section_path looks like "CHAPTER I · Section 1 · Sub-section (3)". Only the
    # "Section N" token counts: chapter numbers are Roman and must not be read as sections.
    path = meta.get("section_path")
    if isinstance(path, list):
        path = " · ".join(str(p) for p in path)
    if isinstance(path, str):
        found.extend(re.findall(r"Section\s+(\d+[A-Za-z]?)", path))
    seen: List[str] = []
    for x in found:
        if x and x not in seen:
            seen.append(x)
    return seen


def _source_name(meta: Dict[str, Any]) -> str:
    """The law a passage comes from, or the document's own name when it is not a law."""
    if meta.get("source_act"):
        return str(meta["source_act"])
    return str(meta.get("doc") or "").replace("_", " ").strip()


def _status_text(meta: Dict[str, Any]) -> str:
    """Whether the passage is law today, in words ("" when the metadata does not say)."""
    if meta.get("source_type") in NOT_LAW_SOURCE_TYPES:
        return "not law"
    if meta.get("legal_status") == "superseded":
        return "no longer in force"
    if meta.get("legal_status") == "pending_ratification":
        return "in force, ratification pending"
    if meta.get("in_force") is True:
        return "in force"
    return "not in force" if meta.get("in_force") is False else ""


def build_passages(context_set: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One passage record per context entry, in retrieval's order (never reordered)."""
    passages = []
    for i, entry in enumerate(context_set, start=1):
        meta = entry.get("metadata") or {}
        # a report's paragraph 26 is not section 26 of anything
        citable = [] if meta.get("source_type") in NOT_LAW_SOURCE_TYPES else section_numbers_of(entry)
        passages.append(
            {
                "alias": "P%d" % i,
                "chunk_id": entry.get("chunk_id"),
                "label": entry.get("label") or "",
                "text": _passage_text(entry),
                "section_numbers": citable,
                # the Labour Rules, 2015 are divided into rules, not sections
                "provision_kind": ("rule" if re.search(r"\bRules\b", str(meta.get("source_act") or ""))
                                   else "section"),
                "is_overlay": meta.get("text_layer") == "amendment_overlay",
                "source": _source_name(meta),
                "status": _status_text(meta),
                "source_act": meta.get("source_act"),
                "legal_status": meta.get("legal_status"),
                "in_force": meta.get("in_force"),
            }
        )
    return passages


def user_prompt(query: str, passages: List[Dict[str, Any]]) -> str:
    """The user turn: the question, then each passage under a line that says what it is.

    The passage text alone does not: ingestion strips the section number from the heading,
    and nothing in s.26 of the EPZ Act says it is not s.26 of the Labour Act.
    """
    blocks = []
    for p in passages:
        facts = []
        if p["label"]:
            facts.append("label: %s" % p["label"])
        if p.get("source"):
            facts.append("source: %s" % p["source"])
        if p.get("is_overlay"):
            if p["section_numbers"]:
                facts.append("amending Act; it amends base section(s) %s of the Bangladesh Labour Act, 2006"
                             % ", ".join(p["section_numbers"]))
            else:
                facts.append("amending Act; it amends no single base section")
        elif p["section_numbers"]:
            facts.append("%s %s" % (p.get("provision_kind") or "section", ", ".join(p["section_numbers"])))
        if p.get("status"):
            facts.append("status: %s" % p["status"])
        header = ("[%s] %s" % (p["alias"], " | ".join(facts))).strip()
        blocks.append("%s\n%s" % (header, p["text"]))
    body = "\n\n".join(blocks) if blocks else "(no passages were retrieved)"
    return "QUESTION:\n%s\n\nPASSAGES:\n%s" % (query, body)
