"""
Nyaya - regression tests :: LangSmith experiment (offline parts)

WHY THIS FILE EXISTS
--------------------
The LangSmith upload needs the network, so this file tests what can be tested offline:
  - a record is built from the saved trace and generation files, and nothing is invented
    when a file is missing;
  - the evaluators turn a record into named 0/1 scores and drop what was not scored
    (a None is never reported as a pass or a fail).

HOW TO RUN (repo root)
    python tests/test_langsmith_experiment.py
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

from eval import langsmith_experiment as le  # noqa: E402


class FakeRun:
    def __init__(self, outputs):
        self.outputs = outputs


def check(cond, label):
    if not cond:
        raise AssertionError(label)
    print("  ok  -", label)


def gold_row(qid="q0001"):
    rows = {r["query_id"]: r for r in le._load_gold()}
    return rows[qid]


def test_missing_files_are_reported_not_invented():
    print("a query with no saved files is marked not_generated, with no scores")
    tmp = tempfile.mkdtemp(prefix="nyaya_ls_")
    saved = le.ROOT
    le.ROOT = tmp
    try:
        rec = le.build_record("q0001", {"q0001": gold_row("q0001")})
        check(rec["status"] == "not_generated" and rec["gold"] is None, "no generation means no gold scores")
        check(rec["retrieval"] is None and rec["judge"] is None, "no trace and no judge means none invented")
        scores = le.evaluate_example(FakeRun(rec))["results"]
        check(scores == [], "nothing is scored when nothing was produced")
    finally:
        le.ROOT = saved
        shutil.rmtree(tmp, ignore_errors=True)


def test_record_from_saved_files():
    print("a record is built from the saved trace and generation files")
    tmp = tempfile.mkdtemp(prefix="nyaya_ls_")
    saved = le.ROOT
    le.ROOT = tmp
    try:
        os.makedirs(os.path.join(tmp, "retrieval_traces"))
        os.makedirs(os.path.join(tmp, "generation_runs"))
        trace = {
            "query_id": "q0001", "original": "x", "expansion_source": "cache", "overall_fallbacks": [],
            "variants": ["x"], "flags": {"multi_aspect": False, "historical": False},
            "stages": {"7": {"dual_layer_pairs": []}},
            "final_context_set": [{"chunk_id": "c1", "metadata": {"source_act": "RMG Gazette"}}],
        }
        with open(os.path.join(tmp, "retrieval_traces", "q0001.json"), "w", encoding="utf-8") as fh:
            json.dump(trace, fh, ensure_ascii=False)
        gen = {"status": "ok", "answer": "12,500 taka [P1]", "abstain": False,
               "checks": {"ok": True, "unknown_citations": [], "ungrounded_numbers": []},
               "passages": {}}
        with open(os.path.join(tmp, "generation_runs", "q0001.json"), "w", encoding="utf-8") as fh:
            json.dump(gen, fh, ensure_ascii=False)
        rec = le.build_record("q0001", {"q0001": gold_row("q0001")})
        check(rec["retrieval"]["expansion_source"] == "cache", "the expansion source is carried")
        check(rec["answer"] == "12,500 taka [P1]", "the answer is the saved one, not regenerated")
        check(rec["gold"] is not None and "figure_present" in rec["gold"], "gold checks run on the saved answer")
    finally:
        le.ROOT = saved
        shutil.rmtree(tmp, ignore_errors=True)


def test_evaluators_score_only_what_was_measured():
    print("evaluators report 0/1 only for measured items")
    outputs = {
        "status": "ok",
        "retrieval": {"doc_hit_final": True, "section_hit_final": None, "dual_layer_ok": True,
                      "flags_ok": False, "expansion_source": "cache"},
        "checks": {"ok": False},
        "gold": {"figure_present": True, "section_present": None, "abstains_when_no_provision": None},
        "judge": None,
    }
    results = {r["key"]: r["score"] for r in le.evaluate_example(FakeRun(outputs))["results"]}
    check(results.get("retrieval.doc_hit_final") == 1, "a hit scores 1")
    check(results.get("retrieval.flags_ok") == 0, "a miss scores 0")
    check(results.get("answer.grounded") == 0, "an ungrounded answer scores 0")
    check(results.get("answer.figure_present") == 1, "a present figure scores 1")
    check("retrieval.section_hit_final" not in results, "an unmeasured item (None) is not reported")
    check("answer.section_present" not in results, "an unmeasured gold check is not reported")


def test_judge_scores_are_passed_through():
    print("judge scores are passed through with a judge. prefix")
    outputs = {"status": "ok", "retrieval": {}, "checks": {}, "gold": {},
               "judge": {"scores": {"faithfulness": 0.75, "answers_question": True}}}
    results = {r["key"]: r["score"] for r in le.evaluate_example(FakeRun(outputs))["results"]}
    check(results.get("judge.faithfulness") == 0.75, "a numeric judge score is kept as a float")
    check(results.get("judge.answers_question") == 1, "a boolean judge score is kept as 0/1")


def main():
    test_missing_files_are_reported_not_invented()
    test_record_from_saved_files()
    test_evaluators_score_only_what_was_measured()
    test_judge_scores_are_passed_through()
    print("\nALL PASS")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print("FAIL:", exc)
        sys.exit(1)
