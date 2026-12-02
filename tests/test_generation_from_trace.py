"""
Nyaya - regression tests :: generation from saved retrieval traces

WHY THIS FILE EXISTS
--------------------
The laptop answers the gold set from the traces the Kaggle run saved. The one thing that
must never happen is an answer paired with a context set built for a different question.
These tests check that a trace for other query text is refused, that a missing trace is an
error and not an empty answer, and that the trace's expansion source and fallbacks are
carried into the result.

HOW TO RUN (repo root)
    python tests/test_generation_from_trace.py
Exits 0 on pass, 1 on failure.
"""

import json
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from generation import cli  # noqa: E402


class Reply:
    def __init__(self, content):
        self.content = content


class FakeLLM:
    model = "fake"

    def __init__(self, content):
        self.content = content
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        return Reply(self.content)


def check(cond, label):
    if not cond:
        raise AssertionError(label)
    print("  ok  -", label)


QUERY = "ন্যূনতম মজুরী কত?"
CONTEXT = [{
    "chunk_id": "wage_g4",
    "label": "",
    "parent_text_or_json": "Grade 4 worker total: 12,500 taka.",
    "metadata": {"source_act": "RMG Minimum Wage Gazette, Dec 2023", "legal_status": "ratified"},
}]


def write_trace(root, qid, original, context, expansion_source="cache", fallbacks=None):
    d = os.path.join(root, "retrieval_traces")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "%s.json" % qid), "w", encoding="utf-8") as fh:
        json.dump({
            "query_id": qid,
            "original": original,
            "expansion_source": expansion_source,
            "final_context_set": context,
            "overall_fallbacks": fallbacks or [],
        }, fh, ensure_ascii=False)


def test_answers_from_trace(tmp, saved_root):
    print("answer from a saved trace")
    write_trace(tmp, "q0001", QUERY, CONTEXT, expansion_source="cache")
    cli.ROOT = tmp
    llm = FakeLLM(json.dumps({"answer": "The Grade 4 total is 12,500 taka [P1].", "abstain": False}))
    res = cli.run_from_trace(QUERY, "q0001", llm)
    check(res["status"] == "ok" and res["checks"]["ok"], "the answer is grounded in the trace's context set")
    check(res["checks"]["cited_chunk_ids"] == ["wage_g4"], "citations map to the trace's chunk ids")
    check(res["source"] == "retrieval_trace", "the result says it came from a saved trace")
    check(res["expansion_source"] == "cache", "the expansion source is carried through")
    check(llm.calls == 1, "the model is called once")


def test_fallbacks_are_carried(tmp, saved_root):
    print("retrieval fallbacks are carried")
    fb = [{"stage": "1", "reason": "llm_skipped_by_caller", "used_instead": "original"}]
    write_trace(tmp, "q0002", QUERY, CONTEXT, expansion_source="skipped", fallbacks=fb)
    cli.ROOT = tmp
    llm = FakeLLM(json.dumps({"answer": "x [P1]", "abstain": False}))
    res = cli.run_from_trace(QUERY, "q0002", llm)
    check(res["retrieval_fallbacks"] == fb, "the trace's fallbacks reach the result")
    check(res["expansion_source"] == "skipped", "a skipped expansion is shown as skipped")


def test_refuses_mismatched_query(tmp, saved_root):
    print("a trace for other query text is refused")
    write_trace(tmp, "q0003", "a different question", CONTEXT)
    cli.ROOT = tmp
    llm = FakeLLM("{}")
    try:
        cli.run_from_trace(QUERY, "q0003", llm)
        raise AssertionError("a mismatched trace was accepted")
    except ValueError:
        check(True, "mismatched query text raises instead of answering")
    check(llm.calls == 0, "the model is never called for a mismatched trace")


def test_missing_trace_is_an_error(tmp, saved_root):
    print("missing trace is an error, not an empty answer")
    cli.ROOT = tmp
    llm = FakeLLM("{}")
    try:
        cli.run_from_trace(QUERY, "q9999", llm)
        raise AssertionError("a missing trace produced a result")
    except FileNotFoundError:
        check(True, "a missing trace raises FileNotFoundError")


def main():
    saved_root = cli.ROOT
    tmp = tempfile.mkdtemp(prefix="nyaya_fromtrace_")
    try:
        test_answers_from_trace(tmp, saved_root)
        test_fallbacks_are_carried(tmp, saved_root)
        test_refuses_mismatched_query(tmp, saved_root)
        test_missing_trace_is_an_error(tmp, saved_root)
        print("\nALL PASS")
    finally:
        cli.ROOT = saved_root
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print("FAIL:", exc)
        sys.exit(1)
