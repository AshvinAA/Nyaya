"""
============================================================================
 Nyaya - answer judge (RAGAS-style, custom)
============================================================================
 Scores each gold answer against the passages it was generated from. The metric names follow
 RAGAS, but the judge prompt is our own, so this is NOT the ragas package. The judge is a
 different Gemini model from the generator, to avoid a model grading its own answers.

   faithfulness       share of the answer's factual claims that a cited passage supports
   answers_question   the answer addresses what was asked (judge's reading)
   covers_reference   the passages contain the facts in the gold reference (context recall)
   labels_respected   the answer describes overlay/superseded labels as the labels say
                      (only scored when a labelled passage is in the context)

 Limits, stated plainly:
   - The judge reads Bangla answers. It has NOT been validated against human labels yet.
     Every raw verdict is saved in judge_runs/ for a human to check before any number from
     this module is reported as a result.
   - Each query costs one request on the judge model's daily free quota.

   python -m eval.judge --model gemini-3.1-flash-lite
============================================================================
"""

import argparse
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(EVAL_DIR)
for path in (ROOT, EVAL_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

JUDGE_OUT = os.path.join(ROOT, "judge_runs")

JUDGE_SYSTEM = """You are checking an answer about Bangladesh labour law against the passages it was written from. You do not answer the question yourself.

You get: the QUESTION, a REFERENCE (a short human summary of the correct answer), the ANSWER, and numbered PASSAGES (P1, P2, ...) with their labels.

Reply with JSON only, in this shape:
{"claims": [{"claim": "<one factual claim made in the ANSWER>", "supported": true or false, "passages": ["P1"]}],
 "answers_question": true or false,
 "covers_reference": true or false,
 "labels_respected": true, false, or null}

Rules:
- List each factual claim in the ANSWER once. A claim is supported only if a named passage states it. An abstention ("the Act does not address this") makes no factual claim: return an empty list.
- answers_question: does the ANSWER address what the QUESTION asked?
- covers_reference: do the PASSAGES, taken together, contain the facts in the REFERENCE?
- labels_respected: if a passage is labelled (amendment, pending ratification, superseded, earlier text), does the ANSWER describe it that way? Return null when no passage carries a label.
"""


def judge_prompt(question: str, reference: str, answer: str, passages: List[Dict[str, Any]]) -> str:
    blocks = []
    for p in passages:
        head = "[%s]" % p["alias"]
        if p.get("label"):
            head += " label: %s" % p["label"]
        blocks.append("%s\n%s" % (head, p["text"]))
    return ("QUESTION:\n%s\n\nREFERENCE:\n%s\n\nANSWER:\n%s\n\nPASSAGES:\n%s"
            % (question, reference, answer, "\n\n".join(blocks) or "(none)"))


def parse_verdict(raw: str) -> Dict[str, Any]:
    """The judge's JSON. Tolerates a code fence. Raises ValueError on anything else."""
    text = (raw or "").strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("judge reply is not JSON: %s" % exc) from exc
    if not isinstance(obj, dict) or not isinstance(obj.get("claims"), list):
        raise ValueError("judge reply lacks a 'claims' list")
    for key in ("answers_question", "covers_reference"):
        if not isinstance(obj.get(key), bool):
            raise ValueError("judge reply: '%s' must be true or false" % key)
    if obj.get("labels_respected") not in (True, False, None):
        raise ValueError("judge reply: 'labels_respected' must be true, false or null")
    return obj


def scores_from_verdict(verdict: Dict[str, Any]) -> Dict[str, Any]:
    """Named scores. A metric the verdict cannot support is left out, never set to a pass."""
    scores: Dict[str, Any] = {}
    claims = [c for c in verdict.get("claims", []) if isinstance(c, dict)]
    if claims:
        supported = sum(1 for c in claims if c.get("supported") is True)
        scores["faithfulness"] = round(supported / len(claims), 3)
    scores["answers_question"] = verdict["answers_question"]
    scores["covers_reference"] = verdict["covers_reference"]
    if verdict.get("labels_respected") is not None:
        scores["labels_respected"] = verdict["labels_respected"]
    return scores


def _load_json(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def judge_one(row: Dict[str, Any], model: str, call) -> Dict[str, Any]:
    """Judge one gold query. `call(model, body)` makes the Gemini request (injected in tests)."""
    from generation import prompt as prompt_mod

    qid = row["query_id"]
    gen = _load_json(os.path.join(ROOT, "generation_runs", "%s.json" % qid))
    trace = _load_json(os.path.join(ROOT, "retrieval_traces", "%s.json" % qid))
    if gen is None or trace is None or gen.get("status") != "ok" or not gen.get("answer"):
        return {"query_id": qid, "skipped": "no generated answer to judge"}
    # The answer was generated for gen["query"] (Bangla or English, per generation.cli --lang).
    # Judge that question, and only against a trace built for the same text: otherwise the
    # judge would read an English answer against the Bangla question, or score it against
    # passages it was never given.
    question = gen.get("query") or row["query_bangla"]
    if trace.get("original") and gen.get("query") and trace["original"] != gen["query"]:
        return {"query_id": qid, "skipped": "retrieval trace was built for a different query text"}

    passages = prompt_mod.build_passages(trace.get("final_context_set") or [])
    user_text = judge_prompt(question, row.get("gold_answer_gist") or "", gen["answer"], passages)
    body = {
        "systemInstruction": {"parts": [{"text": JUDGE_SYSTEM}]},
        "contents": [{"role": "user", "parts": [{"text": user_text}]}],
        "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
    }
    payload = call(model, body)
    try:
        raw = payload["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("judge returned no text: %s" % str(payload)[:200]) from exc
    verdict = parse_verdict(raw)
    result = {
        "query_id": qid,
        "judge_model": model,
        "reference": row.get("gold_answer_gist"),
        "answer": gen["answer"],
        "verdict": verdict,
        "scores": scores_from_verdict(verdict),
        "labelled_passages": [p["alias"] for p in passages if p.get("label")],
        "note": "raw verdict kept for human review; judge not yet validated on Bangla",
    }
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="judge model; should differ from the generator")
    parser.add_argument("--only", nargs="*", default=None, help="gold query ids (default: all)")
    args = parser.parse_args(argv)

    # A model must not grade its own answers. Refuse before any request is sent.
    from generation.cli import GEN_MODEL
    if args.model == GEN_MODEL:
        parser.error("the judge must not be the generator model (%s); choose another model" % GEN_MODEL)

    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(ROOT, ".env"))
    except ImportError:
        pass
    from retrieval.stage1_expand import gemini_generate

    with open(os.path.join(EVAL_DIR, "test_queries.json"), encoding="utf-8") as fh:
        gold = json.load(fh)
    os.makedirs(JUDGE_OUT, exist_ok=True)
    failures = 0
    for row in gold:
        if args.only and row["query_id"] not in args.only:
            continue
        try:
            result = judge_one(row, args.model, gemini_generate)
        except Exception as exc:  # one failed call must not hide the others
            print("%s ERROR %s: %s" % (row["query_id"], type(exc).__name__, exc))
            failures += 1
            continue
        out = os.path.join(JUDGE_OUT, "%s.json" % row["query_id"])
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(result, fh, ensure_ascii=False, indent=2)
        if "skipped" in result:
            print("%s skipped: %s" % (row["query_id"], result["skipped"]))
        else:
            print("%s %s" % (row["query_id"], json.dumps(result["scores"], ensure_ascii=False)))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
