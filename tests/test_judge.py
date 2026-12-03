"""
Nyaya - regression tests :: answer judge (offline)

WHY THIS FILE EXISTS
--------------------
The judge's numbers are only useful if they are computed exactly and never invented:
  - a malformed verdict is an error, not a pass;
  - faithfulness is supported claims over all claims, and is left out when there are no claims
    (an abstention makes no factual claim, so it cannot be scored as faithful);
  - a query with no generated answer is skipped and not judged.

The Gemini call is faked, so nothing is sent anywhere.

HOW TO RUN (repo root)
    python tests/test_judge.py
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

from eval import judge  # noqa: E402


def check(cond, label):
    if not cond:
        raise AssertionError(label)
    print("  ok  -", label)


GOOD = {"claims": [{"claim": "a", "supported": True, "passages": ["P1"]},
                   {"claim": "b", "supported": True, "passages": ["P2"]},
                   {"claim": "c", "supported": False, "passages": []}],
        "answers_question": True, "covers_reference": True, "labels_respected": None}


def test_parse_verdict():
    print("verdict parsing")
    check(judge.parse_verdict(json.dumps(GOOD))["answers_question"] is True, "plain JSON parses")
    fenced = "```json\n" + json.dumps(GOOD) + "\n```"
    check(judge.parse_verdict(fenced)["covers_reference"] is True, "a fenced reply parses")
    for bad, why in [
        ("not json", "non-JSON is rejected"),
        ('{"answers_question": true, "covers_reference": true}', "a missing claims list is rejected"),
        ('{"claims": [], "answers_question": "yes", "covers_reference": true}', "a non-boolean answer is rejected"),
        ('{"claims": [], "answers_question": true, "covers_reference": true, "labels_respected": "maybe"}',
         "an invalid labels value is rejected"),
    ]:
        try:
            judge.parse_verdict(bad)
            raise AssertionError(why + " (no error)")
        except ValueError:
            check(True, why)


def test_scores_are_exact():
    print("scores are computed exactly")
    s = judge.scores_from_verdict(GOOD)
    check(s["faithfulness"] == round(2 / 3, 3), "faithfulness is supported claims over all claims")
    check("labels_respected" not in s, "labels_respected is left out when the verdict has no label to judge")
    labelled = dict(GOOD, labels_respected=False)
    check(judge.scores_from_verdict(labelled)["labels_respected"] is False, "a labels verdict is kept")
    abstain = {"claims": [], "answers_question": True, "covers_reference": False, "labels_respected": None}
    s2 = judge.scores_from_verdict(abstain)
    check("faithfulness" not in s2, "no claims means no faithfulness score, never a pass")
    check(s2["covers_reference"] is False, "a miss is reported as a miss")


def test_prompt_shows_labels_and_aliases():
    print("the judge prompt shows the passages with their labels")
    text = judge.judge_prompt("q", "ref", "ans", [
        {"alias": "P1", "label": "[current text — enacted amendment]", "text": "t1"},
        {"alias": "P2", "label": "", "text": "t2"},
    ])
    check("[P1] label: [current text" in text and "[P2]\nt2" in text, "aliases and labels are in the prompt")
    check("REFERENCE:\nref" in text and "ANSWER:\nans" in text, "reference and answer are in the prompt")


def test_judge_one_uses_saved_answer_and_context():
    print("judge_one judges the saved answer against its saved context")
    tmp = tempfile.mkdtemp(prefix="nyaya_judge_")
    saved_root = judge.ROOT
    judge.ROOT = tmp
    try:
        os.makedirs(os.path.join(tmp, "generation_runs"))
        os.makedirs(os.path.join(tmp, "retrieval_traces"))
        with open(os.path.join(tmp, "generation_runs", "q0001.json"), "w", encoding="utf-8") as fh:
            json.dump({"status": "ok", "answer": "12,500 taka [P1]."}, fh, ensure_ascii=False)
        with open(os.path.join(tmp, "retrieval_traces", "q0001.json"), "w", encoding="utf-8") as fh:
            json.dump({"final_context_set": [{"chunk_id": "c1", "label": "",
                                              "parent_text_or_json": "Grade 4: 12,500",
                                              "metadata": {}}]}, fh, ensure_ascii=False)
        row = {"query_id": "q0001", "query_bangla": "q", "gold_answer_gist": "12500"}
        sent = {}

        def fake_call(model, body):
            sent["model"] = model
            sent["text"] = body["contents"][0]["parts"][0]["text"]
            return {"candidates": [{"content": {"parts": [{"text": json.dumps(GOOD)}]}}]}

        res = judge.judge_one(row, "judge-model", fake_call)
        check(sent["model"] == "judge-model", "the judge model is the one asked for")
        check("ANSWER:\n12,500 taka [P1]." in sent["text"] and "[P1]" in sent["text"],
              "the saved answer and its passage are what the judge reads")
        check(res["scores"]["faithfulness"] == round(2 / 3, 3) and res["judge_model"] == "judge-model",
              "the scores and the judge model are saved with the result")
        row2 = {"query_id": "q0002", "query_bangla": "q", "gold_answer_gist": "x"}
        check("skipped" in judge.judge_one(row2, "judge-model", fake_call),
              "a query with no generated answer is skipped, not judged")
    finally:
        judge.ROOT = saved_root
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    test_parse_verdict()
    test_scores_are_exact()
    test_prompt_shows_labels_and_aliases()
    test_judge_one_uses_saved_answer_and_context()
    print("\nALL PASS")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print("FAIL:", exc)
        sys.exit(1)
