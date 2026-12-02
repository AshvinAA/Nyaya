"""
Nyaya - regression tests :: dual-layer check must test the gold pair, not any pair

WHY THIS FILE EXISTS
--------------------
On the first gold run, q0007 (the 2026 amendment query) reported dual_layer_ok=True
because Stage 7 paired base s.1 with overlay s.3. The gold row asks for the pair built on
base s.45 (overlay s.15). The check accepted any labelled pair, so it passed the wrong one.
These tests pin the stricter rule: the first base section named in gold_section_number must
be among the pairs, and both sides of a pair must be in the final set.

HOW TO RUN (repo root)
    python tests/test_dual_layer_gold.py
Exits 0 on pass, 1 on failure.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval import metrics  # noqa: E402

Q7 = {
    "query_id": "q0007",
    "dual_layer_expected": True,
    "gold_section_number": "45 (overlay s.15); also 27(4)/s.13, 19/s.11, 32/s.14, 17/s.10",
}
Q2 = {
    "query_id": "q0002",
    "dual_layer_expected": False,
    "gold_section_number": "NONE — no provision in corpus",
}


def check(cond, label):
    if not cond:
        raise AssertionError(label)
    print("  ok  -", label)


def trace_with(pairs, final_ids):
    return {
        "final_context_set": [{"chunk_id": c} for c in final_ids],
        "stages": {"5": {"final_topk": [{"chunk_id": c} for c in final_ids]},
                   "7": {"dual_layer_pairs": pairs}},
    }


def pair(base_sec, base_id, overlay_id):
    return {"base_chunk_id": base_id, "overlay_chunk_id": overlay_id,
            "base_label": "[earlier text]", "overlay_label": "[current text]",
            "section_number": base_sec, "amends_section": base_sec}


def test_gold_base_sections_parsed():
    print("gold base sections")
    got = metrics.gold_base_sections(Q7)
    check(got == ["45", "27", "19", "32", "17"], "all base sections named in the gold row are parsed")
    check(metrics.gold_base_sections(Q2) == [], "a no-provision row names no base section")


def test_wrong_pair_fails():
    print("a labelled pair on the wrong section fails")
    tr = trace_with([pair("1", "c10", "c1839")], ["c10", "c1839"])
    r = metrics.dual_layer_check(tr, Q7)
    check(r["primary_pair_found"] is False and r["ok"] is False,
          "base s.1 is not the gold primary (s.45): the check fails")


def test_gold_pair_passes():
    print("the gold primary pair passes")
    tr = trace_with([pair("45", "c45", "c15")], ["c45", "c15"])
    r = metrics.dual_layer_check(tr, Q7)
    check(r["primary_pair_found"] is True and r["ok"] is True, "base s.45 with overlay s.15 passes")


def test_pair_sides_must_be_final():
    print("a pair whose side is not in the final set fails")
    tr = trace_with([pair("45", "c45", "c15")], ["c45"])
    r = metrics.dual_layer_check(tr, Q7)
    check(r["ok"] is False, "overlay side missing from the final set: the check fails")


def test_no_pair_fails_when_expected():
    print("no pair fails when a pair is expected")
    r = metrics.dual_layer_check(trace_with([], ["c45"]), Q7)
    check(r["ok"] is False, "an expected pair that never forms fails")


def test_unexpected_pair_is_not_failed():
    print("an unexpected pair is recorded, not failed")
    tr = trace_with([pair("1", "c10", "c1839")], ["c10", "c1839"])
    r = metrics.dual_layer_check(tr, Q2)
    check(r["ok"] is True and r["pairs"] == 1, "non-dual-layer query: an extra pair does not fail it")


def main():
    test_gold_base_sections_parsed()
    test_wrong_pair_fails()
    test_gold_pair_passes()
    test_pair_sides_must_be_final()
    test_no_pair_fails_when_expected()
    test_unexpected_pair_is_not_failed()
    print("\nALL PASS")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print("FAIL:", exc)
        sys.exit(1)
