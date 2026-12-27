"""
============================================================================
 Nyaya - LangSmith experiment for the gold set
============================================================================
 Logs one gold run to LangSmith so each query's retrieval and answer checks can be read
 side by side in the LangSmith UI.

   python -m eval.langsmith_experiment --experiment expansion-on-2026-12-03

 What is sent: the 8 gold queries (the test set, not worker data) and the saved results for
 each one: the retrieval trace's metrics, the generated answer, and its grounding checks.
 No model is called. The "target" replays saved results, so the experiment is repeatable and
 costs no quota.

 Inputs read from disk (created by earlier steps; all gitignored):
   retrieval_traces/<qid>.json   retrieval output (metrics are computed from it)
   generation_runs/<qid>.json    generation output (answer and grounding checks)
   judge_runs/<qid>.json         optional judge verdicts (RAGAS-style; see eval/judge.py)

 Needs LANGSMITH_API_KEY in the environment or in .env. Tracing is switched on by this
 script only for its own run; nothing else in the pipeline sends data to LangSmith.

 Re-running with the same --experiment name is allowed; LangSmith keeps each run as its
 own experiment, so a new name is best for each new configuration.
============================================================================
"""

import argparse
import json
import os
import sys

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(EVAL_DIR)
for path in (ROOT, EVAL_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

DEFAULT_DATASET = "nyaya-gold-v1"
GOLD_PATH = os.path.join(EVAL_DIR, "test_queries.json")


def _load_gold():
    with open(GOLD_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def _load_json(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def ensure_dataset(client, name, gold):
    """Create the dataset once; reuse it on later runs. Returns the number of examples."""
    if not client.has_dataset(dataset_name=name):
        client.create_dataset(
            dataset_name=name,
            description="Nyaya gold set: 8 queries with reference answers (Bangla query text).",
        )
        client.create_examples(
            dataset_name=name,
            examples=[
                {
                    "inputs": {
                        "query_id": row["query_id"],
                        "query_bangla": row["query_bangla"],
                        "query_english": row["query_english"],
                    },
                    "outputs": {
                        "category": row["category"],
                        "gold_section_number": row.get("gold_section_number"),
                        "gold_figure": row.get("gold_figure"),
                        "gold_figures": row.get("gold_figures"),
                        "gold_answer_gist": row.get("gold_answer_gist"),
                    },
                }
                for row in gold
            ],
        )
    return len(gold)


def build_record(query_id, gold_by_id):
    """Everything the evaluators need for one query, from the saved files."""
    from generation import checks as checks_mod  # noqa: E402  (after sys.path setup)
    import metrics  # noqa: E402  (eval/metrics.py)

    row = gold_by_id[query_id]
    record = {"query_id": query_id, "category": row["category"]}

    trace = _load_json(os.path.join(ROOT, "retrieval_traces", "%s.json" % query_id))
    if trace is not None and trace.get("error"):
        record["retrieval_error"] = trace["error"]   # a crash is not a miss: not scored
    elif trace is not None:
        rec = metrics.evaluate_query(trace, row)
        record["retrieval"] = {
            "doc_hit_final": rec["gold_doc_hit"].get("final"),
            "section_hit_final": rec["gold_section_hit"].get("final"),
            "dual_layer_ok": rec["dual_layer"]["ok"],
            "flags_ok": rec["flags_ok"],
            "filter_violations": rec["filter_violations"],
            "expansion_source": trace.get("expansion_source"),
            "fallbacks": [f.get("reason") for f in trace.get("overall_fallbacks", [])],
        }
    else:
        record["retrieval"] = None

    gen = _load_json(os.path.join(ROOT, "generation_runs", "%s.json" % query_id))
    if gen is not None:
        record["answer"] = gen.get("answer")
        record["status"] = gen.get("status")
        record["abstain"] = gen.get("abstain")
        record["checks"] = gen.get("checks")
        record["gold"] = checks_mod.gold_checks(gen, row) if gen.get("status") == "ok" else None
    else:
        record["status"] = "not_generated"
        record["gold"] = None

    judge = _load_json(os.path.join(ROOT, "judge_runs", "%s.json" % query_id))
    record["judge"] = judge
    return record


def make_target(gold_by_id):
    def target(inputs):
        return build_record(inputs["query_id"], gold_by_id)
    return target


def _result(key, value):
    if value is None:
        return None
    return {"key": key, "score": 1 if value is True else (0 if value is False else float(value))}


def evaluate_example(run, example=None):
    """Turn one replayed record into named scores. None entries are dropped (not scored)."""
    out = run.outputs or {}
    results = []
    retr = out.get("retrieval") or {}
    gold = out.get("gold") or {}
    checks = out.get("checks") or {}
    judge = out.get("judge") or {}

    candidates = [
        ("retrieval.doc_hit_final", retr.get("doc_hit_final")),
        ("retrieval.section_hit_final", retr.get("section_hit_final")),
        ("retrieval.dual_layer_ok", retr.get("dual_layer_ok")),
        ("retrieval.flags_ok", retr.get("flags_ok")),
        # A query that was never generated is not a failed answer: it is not scored at all.
        ("answer.status_ok", None if out.get("status") in (None, "not_generated")
         else out.get("status") == "ok"),
        ("answer.grounded", checks.get("ok") if checks else None),
        ("answer.figure_present", gold.get("figure_present")),
        ("answer.section_present", gold.get("section_present")),
        ("answer.abstains_when_no_provision", gold.get("abstains_when_no_provision")),
    ]
    for name, verdict in (judge.get("scores") or {}).items():
        candidates.append(("judge." + name, verdict))
    for key, value in candidates:
        item = _result(key, value)
        if item is not None:
            results.append(item)
    return {"results": results}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", required=True, help="experiment name prefix, e.g. expansion-on-2026-12-03")
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    args = parser.parse_args(argv)

    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(ROOT, ".env"))
    except ImportError:
        pass
    if not os.environ.get("LANGSMITH_API_KEY"):
        print("LANGSMITH_API_KEY is not set (environment or .env). Nothing was sent.")
        return 2

    # Tracing is switched on for this script only, and the endpoint is the default one.
    os.environ["LANGSMITH_TRACING"] = "true"

    from langsmith import Client, evaluate

    gold = _load_gold()
    gold_by_id = {row["query_id"]: row for row in gold}
    client = Client()
    n = ensure_dataset(client, args.dataset, gold)
    print("dataset %s: %d examples" % (args.dataset, n))

    results = evaluate(
        make_target(gold_by_id),
        data=args.dataset,
        evaluators=[evaluate_example],
        experiment_prefix=args.experiment,
        metadata={"source": "saved traces and generation runs (replay, no model calls)"},
        max_concurrency=1,
    )
    name = getattr(results, "experiment_name", None)
    print("experiment logged:", name or "(see LangSmith UI, project list)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
