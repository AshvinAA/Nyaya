"""
Nyaya - regression tests :: generation stage (grounding checks and generate())

WHY THIS FILE EXISTS
--------------------
The generation step is only trustworthy if its checks catch the failures that
matter for a legal answer: a figure that is not in the source, a citation to a
passage that does not exist, a section number that is invented, and an answer to
an out-of-corpus question that cites a section anyway (gold item q0002).

These tests use a fake chat model and hand-built context sets, so they run without
Chroma, BGE-M3, or the network.

HOW TO RUN (repo root)
    python tests/test_generation.py
Exits 0 on pass, 1 on failure.
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from generation import checks  # noqa: E402
from generation import generate as gen  # noqa: E402
from generation import prompt  # noqa: E402


class FakeReply:
    def __init__(self, content):
        self.content = content


class FakeLLM:
    model = "fake-model"

    def __init__(self, content):
        self.content = content
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return FakeReply(self.content)


def check(cond, label):
    if not cond:
        raise AssertionError(label)
    print("  ok  -", label)


def entry(chunk_id, text, label="", section_number=None, section_path=None, **meta):
    m = dict(meta)
    if section_number is not None:
        m["section_number"] = section_number
    if section_path is not None:
        m["section_path"] = section_path
    return {
        "chunk_id": chunk_id,
        "label": label,
        "parent_text_or_json": text,
        "metadata": m,
        "rank": 1,
    }


WAGE_CTX = [
    entry(
        "wage_g4",
        "Grade 4 (worker, Schedule KA) total: basic 6,700 + house rent 3,350 = 12,500 taka.",
        label="",
        source_act="RMG Minimum Wage Gazette, Dec 2023",
        legal_status="ratified",
    ),
]

LAW_CTX = [
    entry(
        "s26",
        "26. Termination of employment by an employer other than for misconduct. "
        "(1) ... (a) 120 (one hundred and twenty) days, if he is a monthly rated worker.",
        label="",
        section_number="26",
        section_path="CHAPTER V · Section 26 · Sub-section (1)",
        source_act="Bangladesh Labour Act, 2006",
    ),
]


def test_passages_and_prompt():
    print("passages and prompt")
    ctx = WAGE_CTX + [
        entry("ov1", "Amended text.", label="amendment overlay, pending ratification", section_number="45")
    ]
    ps = prompt.build_passages(ctx)
    check([p["alias"] for p in ps] == ["P1", "P2"], "aliases are P1..Pn in retrieval order")
    check(ps[1]["label"].startswith("amendment overlay"), "label is carried through unchanged")
    text = prompt.user_prompt("What is the wage?", ps)
    check("[P1]" in text and "label: amendment overlay" in text, "user prompt shows alias and label")
    check("QUESTION:" in text and "PASSAGES:" in text, "user prompt has question and passage sections")

    table = [entry("t1", {"grade": 4, "total": 12500}, section_number=None)]
    tps = prompt.build_passages(table)
    check('"total": 12500' in tps[0]["text"], "table JSON is serialised with its structure")

    check(prompt.section_numbers_of(LAW_CTX[0]) == ["26"], "section number read from metadata")
    rom = entry("c", "x", section_path="CHAPTER I · Section 1 · Sub-section (3)")
    check(prompt.section_numbers_of(rom) == ["1"], "Roman chapter numbers are not read as sections")


def test_parse_reply():
    print("parse_reply")
    check(checks.parse_reply('{"answer": "x [P1]", "abstain": false}')["answer"] == "x [P1]",
          "plain JSON parses")
    fenced = '```json\n{"answer": "y", "abstain": true}\n```'
    check(checks.parse_reply(fenced)["abstain"] is True, "fenced JSON parses")
    for bad, why in [
        ("not json at all", "non-JSON reply is rejected"),
        ('{"abstain": false}', "missing answer is rejected"),
        ('{"answer": "z", "abstain": "yes"}', "non-boolean abstain is rejected"),
    ]:
        try:
            checks.parse_reply(bad)
            raise AssertionError(why + " (no error raised)")
        except ValueError:
            check(True, why)


def test_figures():
    print("figures")
    ps = prompt.build_passages(WAGE_CTX)
    r = checks.run_checks("The Grade 4 worker total is 12,500 taka [P1].", ps, False)
    check(r["ok"] and r["ungrounded_numbers"] == [], "figure in source with separator is grounded")

    r = checks.run_checks("The Grade 4 worker total is ১২,৫০০ taka [P1].", ps, False)
    check(r["ok"], "Bangla digits and separators are normalised and match")

    r = checks.run_checks("The Grade 4 worker total is 17,568 taka [P1].", ps, False)
    check(not r["ok"] and "17568" in r["ungrounded_numbers"],
          "a figure not in the cited passage is flagged (CPD-style wrong figure)")

    r = checks.run_checks("The wage is 12,500 [P9].", ps, False)
    check("P9" in r["unknown_citations"] and not r["ok"], "citation to a nonexistent passage is flagged")

    r = checks.run_checks("The wage is 12,500 taka.", ps, False)
    check(r["uncited_answer"] and not r["ok"], "a non-abstaining answer with no citation is flagged")


def test_section_fabrication_q0002():
    print("section fabrication (gold q0002: no provision in corpus)")
    ps = prompt.build_passages(LAW_CTX)

    fabricated = "Under section 195 the middleman cannot charge a fee [P1]."
    r = checks.run_checks(fabricated, ps, False)
    check("195" in r["ungrounded_sections"] and not r["ok"],
          "citing s.195 when no passage is about it is flagged as fabrication")

    honest = "The Labour Act does not address recruitment fees. Contact human or NGO support."
    r = checks.run_checks(honest, ps, True)
    check(r["ok"] and r["abstain"] and r["named_sections"] == [],
          "an honest abstention with no section is ok")

    # P1 is the wage passage; P2 (section 26) is in the set but not cited.
    misattrib = "Notice is 120 days under section 26 [P1]."
    ps2 = prompt.build_passages(WAGE_CTX + LAW_CTX)
    r = checks.run_checks(misattrib, ps2, False)
    check("26" in r["misattributed_sections"] and not r["ok"],
          "section 26 cited from a passage that is not about it is flagged")


def test_generate_ok():
    print("generate() with a fake model")
    llm = FakeLLM(json.dumps({"answer": "The Grade 4 total is 12,500 taka [P1].", "abstain": False}))
    res = gen.generate("ন্যূনতম মজুরী কত?", WAGE_CTX, llm)
    check(res["status"] == "ok" and res["checks"]["ok"], "well-grounded answer is ok")
    check(res["checks"]["cited_chunk_ids"] == ["wage_g4"], "alias is mapped back to chunk id")
    check(res["passages"]["P1"]["chunk_id"] == "wage_g4", "passage map carries chunk id")
    check("text" not in res["passages"]["P1"], "trace does not carry the full passage text")
    msgs = llm.calls[0]
    check(msgs[0]["role"] == "system" and "ONLY the passages" in msgs[0]["content"],
          "system prompt is sent with the grounding rules")
    check("12,500" in msgs[1]["content"], "passage text is in the user message")


def test_generate_malformed_and_empty():
    print("generate() failure paths")
    llm = FakeLLM("Sorry, I cannot answer that.")
    res = gen.generate("q", WAGE_CTX, llm)
    check(res["status"] == "malformed_output" and res["answer"] is None,
          "non-JSON reply is recorded as malformed, not turned into an answer")
    check(res["raw_reply"] == "Sorry, I cannot answer that.", "raw reply is kept for inspection")

    llm2 = FakeLLM("{}")
    check(gen.generate("q", WAGE_CTX, llm2)["status"] == "malformed_output",
          "JSON without an answer field is malformed")

    llm3 = FakeLLM("should not be called")
    res3 = gen.generate("q", [], llm3)
    check(res3["status"] == "no_passages" and res3["abstain"] is True, "empty context abstains")
    check(llm3.calls == [], "empty context does not call the model")


def test_gold_checks():
    print("gold checks")
    row_q1 = {"gold_figure": "12500", "gold_section_number": None}
    row_q2 = {"gold_figure": None, "gold_section_number": "NONE — no provision in corpus"}
    row_q3 = {"gold_figure": "TBD", "gold_section_number": "26"}

    ps = prompt.build_passages(WAGE_CTX)
    res = gen.generate("q", WAGE_CTX, FakeLLM(json.dumps(
        {"answer": "The total is 12,500 taka [P1].", "abstain": False})))
    g = checks.gold_checks(res, row_q1)
    check(g["figure_present"] is True and g["grounded"] is True, "q0001-style: figure present and grounded")
    check(checks.gold_checks(res, row_q2)["abstains_when_no_provision"] is False,
          "q0002-style: an answer that does not abstain fails the no-provision check")

    res2 = gen.generate("q", LAW_CTX, FakeLLM(json.dumps(
        {"answer": "Under section 195 the fee is banned [P1].", "abstain": False})))
    check(checks.gold_checks(res2, row_q2)["abstains_when_no_provision"] is False,
          "q0002-style: citing s.195 fails")

    res3 = gen.generate("q", LAW_CTX, FakeLLM(json.dumps(
        {"answer": "Notice is 120 days for a monthly rated permanent worker, section 26 [P1].",
         "abstain": False})))
    g3 = checks.gold_checks(res3, row_q3)
    check(g3["section_present"] is True, "q0003-style: gold section 26 is named")
    check(g3["figure_present"] is None, "TBD gold figure is not scored")


def main():
    test_passages_and_prompt()
    test_parse_reply()
    test_figures()
    test_section_fabrication_q0002()
    test_generate_ok()
    test_generate_malformed_and_empty()
    test_gold_checks()
    print("\nALL PASS")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print("FAIL:", exc)
        sys.exit(1)
