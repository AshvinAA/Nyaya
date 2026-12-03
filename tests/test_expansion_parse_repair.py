"""
Nyaya - regression tests :: expansion reply parsing (stray backslash-u escape)

WHY THIS FILE EXISTS
--------------------
On 2026-12-03 the model replied to q0006 with a valid JSON object except for the echoed "original"
field, which held a stray backslash-u that is not a JSON escape. json.loads rejected the whole reply,
so the expansion fell back and the query was marked malformed_json, even though the variants and the
flags were fine. The parser now escapes stray backslash-u sequences and parses once more.

These tests use raw strings, so the backslashes reach the parser exactly as the model sent them.

HOW TO RUN (repo root)
    python tests/test_expansion_parse_repair.py
Exits 0 on pass, 1 on failure.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from retrieval import stage1_expand  # noqa: E402


def check(cond, label):
    if not cond:
        raise AssertionError(label)
    print("  ok  -", label)


# The shape of the reply that failed: a stray \u (followed by a non-hex character) in "original".
BAD_ORIGINAL = (r'{"original": "২০১৮ \u09ꯑর আগে আইনে '
                r'কী বলা ছিল?", '
                r'"variants": ["What were the provisions of the labour law prior to the year 2018?", '
                r'"২০১৮ সালের একেবারে '
                r'পূর্ববর্তী সময়ে"], '
                r'"multi_aspect": false, "historical": true}')

VALID = (r'{"original": "x", "variants": ["one", "two"], "multi_aspect": false, "historical": false}')


def test_reply_with_stray_escape_now_parses():
    print("a reply with a stray \\u in the echoed field parses, and its variants are kept")
    env = stage1_expand._parse_envelope(BAD_ORIGINAL, "query text", 3)
    check(env is not None, "the reply is no longer rejected as malformed")
    check(len(env["variants"]) == 2 and env["variants"][0].startswith("What were"),
          "the English and Bangla variants are read correctly")
    check(env["historical"] is True and env["multi_aspect"] is False, "the flags are read correctly")
    check(env["original"] == "query text", "the envelope's original is the query as received, not the echo")


def test_valid_reply_is_unchanged():
    print("a valid reply parses as before")
    env = stage1_expand._parse_envelope(VALID, "query", 3)
    check(env == {"original": "query", "variants": ["one", "two"], "multi_aspect": False,
                  "historical": False}, "the envelope matches the plain parse")


def test_fenced_reply_with_stray_escape_parses():
    print("a fenced reply with a stray escape parses too")
    fenced = "```json\n" + BAD_ORIGINAL + "\n```"
    env = stage1_expand._parse_envelope(fenced, "q", 3)
    check(env is not None and len(env["variants"]) == 2, "the fence is stripped and the repair applies")


def test_unrepairable_reply_is_still_rejected():
    print("a reply that is not JSON even after repair is still rejected")
    check(stage1_expand._parse_envelope("not json at all", "q", 3) is None, "plain text is rejected")
    check(stage1_expand._parse_envelope(r'{"variants": [', "q", 3) is None, "a truncated reply is rejected")
    check(stage1_expand._parse_envelope(r'{"variants": []}', "q", 3) is None,
          "a reply with no variants is still treated as malformed")


def main():
    test_reply_with_stray_escape_now_parses()
    test_valid_reply_is_unchanged()
    test_fenced_reply_with_stray_escape_parses()
    test_unrepairable_reply_is_still_rejected()
    print("\nALL PASS")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print("FAIL:", exc)
        sys.exit(1)
