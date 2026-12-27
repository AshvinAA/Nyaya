"""
Retrieve + generate, for one query or for the whole gold set.

    python -m generation.cli --query-id q0001                 # one gold query, Bangla
    python -m generation.cli --query-id q0002 --lang en
    python -m generation.cli --gold                           # all gold queries
    python -m generation.cli "<free query>" --query-id adhoc1
    python -m generation.cli --from-traces --gold             # answer from saved retrieval traces

Needs the retrieval dependencies (BGE-M3 for query embedding, the reranker, the
Chroma index). That is about 5 GB of free RAM, so run it on Kaggle, not on the
8 GB laptop. The generation call uses the hosted Gemini API and needs
GEMINI_API_KEY (env var or .env).

Writes generation_runs/<query_id>.json (answer, passages, checks, raw reply) and
prints one summary line per query. The retrieval trace is written by retrieval as
usual to retrieval_traces/<query_id>.json.
"""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

GOLD_PATH = os.path.join(ROOT, "eval", "test_queries.json")
OUT_DIR = os.path.join(ROOT, "generation_runs")
GEN_MODEL = os.environ.get("GENERATION_GEMINI_MODEL", "gemini-3.6-flash")


def _load_gold() -> List[Dict[str, Any]]:
    with open(GOLD_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def run_one(query: str, query_id: str, use_llm: bool, llm: Any) -> Dict[str, Any]:
    from generation.generate import generate, retrieval_failed
    from retrieval.orchestrator import retrieve

    t0 = time.time()
    context_set, trace = retrieve(query, query_id=query_id, use_llm=use_llm)
    t_retrieve = time.time() - t0

    t1 = time.time()
    if trace.get("error"):
        result = retrieval_failed(query, trace["error"], getattr(llm, "model", None))
    else:
        result = generate(query, context_set, llm)
    t_generate = time.time() - t1

    result["query_id"] = query_id
    result["retrieval_fallbacks"] = trace.get("overall_fallbacks", [])
    result["timings_s"] = {"retrieve": round(t_retrieve, 2), "generate": round(t_generate, 2)}
    return result


def run_from_trace(query: str, query_id: str, llm: Any) -> Dict[str, Any]:
    """Generate from a saved retrieval trace, with no retrieval run.

    This is how the laptop answers the gold set after the Kaggle retrieval run: the
    trace's final_context_set is the exact context retrieval produced. The trace must
    have been built for this query text, or the run fails rather than pairing an
    answer with the wrong context.
    """
    from generation.generate import generate, retrieval_failed

    path = os.path.join(ROOT, "retrieval_traces", "%s.json" % query_id)
    with open(path, encoding="utf-8") as fh:
        trace = json.load(fh)
    if trace.get("original") != query:
        raise ValueError("trace %s was built for a different query text" % path)

    t0 = time.time()
    if trace.get("error"):
        result = retrieval_failed(query, trace["error"], getattr(llm, "model", None))
    else:
        result = generate(query, trace.get("final_context_set") or [], llm)
    result["query_id"] = query_id
    result["source"] = "retrieval_trace"
    result["retrieval_trace"] = os.path.relpath(path, ROOT)
    result["expansion_source"] = trace.get("expansion_source")
    result["retrieval_fallbacks"] = trace.get("overall_fallbacks", [])
    result["timings_s"] = {"generate": round(time.time() - t0, 2)}
    return result


def _save(result: Dict[str, Any]) -> str:
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "%s.json" % result["query_id"])
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    return path


def _summary(result: Dict[str, Any], row: Dict[str, Any] = None) -> str:
    from generation import checks as checks_mod

    status = result["status"]
    chk = result.get("checks") or {}
    flags = []
    if chk:
        flags.append("grounded" if chk.get("ok") else "NOT-grounded")
        if chk.get("abstain"):
            flags.append("abstained")
    if row is not None:
        g = checks_mod.gold_checks(result, row)
        flags += ["%s=%s" % (k, v) for k, v in g.items() if v is not None]
    return "%-6s %-16s %s" % (result["query_id"], status, " ".join(flags))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("query", nargs="?", help="free query text (omit when using --query-id or --gold)")
    parser.add_argument("--query-id", help="gold query id (e.g. q0001) or any label for a free query")
    parser.add_argument("--gold", action="store_true", help="run every gold query")
    parser.add_argument("--lang", choices=["bn", "en"], default="bn",
                        help="which gold query text to use (default: Bangla)")
    parser.add_argument("--no-llm", action="store_true",
                        help="skip retrieval Stage 1 expansion (the original query is used alone)")
    parser.add_argument("--from-traces", action="store_true",
                        help="answer from the saved retrieval_traces/<id>.json context sets (no retrieval)")
    args = parser.parse_args(argv)

    from retrieval.stage1_expand import GeminiChat

    llm = GeminiChat(GEN_MODEL, timeout_s=120)
    gold = {r["query_id"]: r for r in _load_gold()}
    jobs = []
    if args.gold:
        jobs = [(qid, gold[qid]) for qid in gold]
    elif args.query_id and args.query_id in gold and not args.query:
        jobs = [(args.query_id, gold[args.query_id])]
    elif args.query:
        qid = args.query_id or "adhoc"
        jobs = [(qid, None)]
    else:
        parser.error("give a query, --query-id <gold id>, or --gold")

    failures = 0
    for qid, row in jobs:
        if row is not None:
            text = row["query_bangla"] if args.lang == "bn" else row["query_english"]
        else:
            text = args.query
        try:
            if args.from_traces:
                result = run_from_trace(text, qid, llm)
            else:
                result = run_one(text, qid, use_llm=not args.no_llm, llm=llm)
        except Exception as exc:  # one bad query must not stop the gold run
            print("%-6s ERROR  %s: %s" % (qid, type(exc).__name__, exc))
            failures += 1
            continue
        _save(result)
        print(_summary(result, row))
        if result["status"] != "ok":
            failures += 1
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
