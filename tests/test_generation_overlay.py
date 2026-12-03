"""
Nyaya - regression tests :: generation cites base-Act sections for amendment overlays

WHY THIS FILE EXISTS
--------------------
The 2026 Amendment Act numbers its own sections. Its section 15 amends section 45 of the
2006 Act. The first version of the generation checks treated the overlay's own number as a
citable section, so an answer that said "section 15" (meaning the base section 45) passed
the grounding check. Overlay passages now expose only the base sections they amend, and the
prompt says so.

HOW TO RUN (repo root)
    python tests/test_generation_overlay.py
Exits 0 on pass, 1 on failure.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from generation import checks, prompt  # noqa: E402


def check(cond, label):
    if not cond:
        raise AssertionError(label)
    print("  ok  -", label)


OVERLAY_S15 = {
    "chunk_id": "ov15",
    "label": "[current text — enacted amendment]",
    "parent_text_or_json": "Amended section 45 (maternity work): sixty days replaces eight weeks.",
    "metadata": {"text_layer": "amendment_overlay", "section_number": "15",
                 "section_path": "Section 15 · Sub-section (1)", "amends_section": "45",
                 "legal_status": "ratified", "source_act": "Bangladesh Labour (Amendment) Act, 2026"},
}

OVERLAY_WHOLE_ACT = {
    "chunk_id": "ovstar",
    "label": "",
    "parent_text_or_json": "Words substituted throughout the Act.",
    "metadata": {"text_layer": "amendment_overlay", "section_number": "2",
                 "amends_section": "*", "legal_status": "ratified"},
}

BASE_S26 = {
    "chunk_id": "b26",
    "label": "",
    "parent_text_or_json": "26. Termination of employment by an employer. (1) 120 days notice.",
    "metadata": {"text_layer": "consolidated_base", "section_number": "26",
                 "section_path": "CHAPTER V · Section 26 · Sub-section (1)"},
}


def test_overlay_exposes_only_amended_base_sections():
    print("an overlay exposes the base section it amends, not its own number")
    check(prompt.section_numbers_of(OVERLAY_S15) == ["45"], "overlay s.15 is citable only as base s.45")
    ps = prompt.build_passages([OVERLAY_S15])
    check(ps[0]["is_overlay"] is True and ps[0]["section_numbers"] == ["45"], "the passage record agrees")


def test_whole_act_overlay_has_no_citable_section():
    print("an overlay that amends the whole Act names no single section")
    check(prompt.section_numbers_of(OVERLAY_WHOLE_ACT) == [], "'*' is not a section number")
    text = prompt.user_prompt("q", prompt.build_passages([OVERLAY_WHOLE_ACT]))
    check("amends no single base section" in text, "the prompt says so")


def test_prompt_tells_the_model_which_section_to_cite():
    print("the prompt names the base section")
    text = prompt.user_prompt("q", prompt.build_passages([OVERLAY_S15]))
    check("amending Act; it amends base section(s) 45" in text, "the header names base section 45")


def test_base_passages_are_unchanged():
    print("base passages keep their own section numbers")
    check(prompt.section_numbers_of(BASE_S26) == ["26"], "base s.26 is citable as 26")
    check("Section" not in " ".join(prompt.section_numbers_of(BASE_S26)), "no label text leaks into the numbers")


def test_citing_the_overlays_own_number_is_flagged():
    print("the grounding check flags an answer that cites the amending Act's number")
    ps = prompt.build_passages([OVERLAY_S15])
    wrong = "Maternity leave is sixty days under section 15 [P1]."
    r = checks.run_checks(wrong, ps, False)
    check("15" in r["ungrounded_sections"] and r["ok"] is False,
          "'section 15' (the overlay's own number) is not grounded")
    right = "Under the amendment, section 45 now says sixty days [P1]."
    r2 = checks.run_checks(right, ps, False)
    check(r2["ok"] is True, "'section 45' (the base section it amends) is grounded")


def main():
    test_overlay_exposes_only_amended_base_sections()
    test_whole_act_overlay_has_no_citable_section()
    test_prompt_tells_the_model_which_section_to_cite()
    test_base_passages_are_unchanged()
    test_citing_the_overlays_own_number_is_flagged()
    print("\nALL PASS")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print("FAIL:", exc)
        sys.exit(1)
