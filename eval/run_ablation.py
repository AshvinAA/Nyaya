"""
============================================================================
 Nyaya - retrieval evaluation :: ablation runner
============================================================================
 Runs the gold queries under each config in ablation_config.py and writes
 the ablation table.

   python eval/run_ablation.py                          # all configs, Bangla queries
   python eval/run_ablation.py --configs baseline no_reranker
   python eval/run_ablation.py --queries q0001 q0007    # subset of gold queries
   python eval/run_ablation.py --lang english

 Outputs (eval_runs/ is gitignored):
   eval_runs/<config>/results.json   per-query metrics for one config
   eval_runs/ablation.json           all configs, summary rows
   eval_runs/ablation.md             the same table as markdown
   retrieval_traces/abl_<config>__<qid>.json   one trace per run

 Each config runs in a child process (--worker), because retrieval/config.py
 reads its environment at import time. Each worker loads BGE-M3 and the
 reranker, about 4-5 GB in total, so run this where that much RAM is free
 (Kaggle, or a machine with the memory). On the 8 GB laptop it will crash.
 A crashed worker is reported as FAILED; it is never silently skipped.
============================================================================
"""

import argparse
import json
import os
import subprocess
import sys

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(EVAL_DIR)
RUNS_DIR = os.path.join(ROOT, "eval_runs")
sys.path.insert(0, EVAL_DIR)  # `import metrics` / `import ablation_config` from any cwd

import ablation_config  # noqa: E402  (pure data, no retrieval import)


# ---------------------------------------------------------------------------
# Worker: one config, in its own process
# ---------------------------------------------------------------------------

def run_worker(name: str, qids, lang: str) -> int:
    config = ablation_config.CONFIGS[name]

    # Set the knobs BEFORE importing retrieval, which reads them at import time.
    for key in ablation_config.KNOBS:
        os.environ.pop(key, None)
    os.environ.update(config["env"])
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

    import metrics  # noqa: E402  (eval/metrics.py: no model loading at import)
    from retrieval.orchestrator import retrieve  # noqa: E402  (imports, does not load models)

    gold = {row["query_id"]: row for row in metrics.load_gold()}
    records = []
    for qid in qids:
        row = gold[qid]
        query = row["query_bangla"] if lang == "bangla" else row["query_english"]
        try:
            _, trace = retrieve(query, "abl_%s__%s" % (name, qid), use_llm=config["use_llm"])
            record = metrics.evaluate_query(trace, row)
            # retrieve() records a crash in the trace instead of raising. Without this, a
            # config that ran out of memory scored as misses, with 0 errors.
            record["error"] = trace.get("error")
        except Exception as exc:  # recorded per query, never hidden
            record = {"query_id": qid, "error": "%s: %s" % (type(exc).__name__, exc)}
        records.append(record)
        print("[%s] %s done" % (name, qid), flush=True)

    ok = [r for r in records if not r.get("error")]
    out_dir = os.path.join(RUNS_DIR, name)
    os.makedirs(out_dir, exist_ok=True)
    payload = {
        "config": name,
        "what": config["what"],
        "env": config["env"],
        "use_llm": config["use_llm"],
        "lang": lang,
        "results": records,
        "summary": metrics.summarize(ok) if ok else {},
    }
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    return 0


# ---------------------------------------------------------------------------
# Parent: launch workers, collect, print the table
# ---------------------------------------------------------------------------

COLUMNS = [
    ("config", "config"),
    ("n", "queries"),
    ("doc_hit_2", "doc @stage2"),
    ("doc_hit_3", "doc @stage3"),
    ("doc_hit_5", "doc @stage5"),
    ("doc_hit_final", "doc @final"),
    ("section_hit_final", "section @final"),
    ("filter_violations", "filter viol."),
    ("flag_mismatches", "flag mismatch"),
    ("dual_layer_failures", "dual-layer fail"),
    ("errors", "errors"),
]


def _row_for(name: str, status: str, payload):
    if payload is None:
        return {"config": name, "n": status, **{k: "" for k, _ in COLUMNS[2:]}}
    summary = payload.get("summary") or {}
    errors = sum(1 for r in payload.get("results", []) if r.get("error"))
    row = {"config": name, "n": summary.get("n_queries", 0), "errors": errors}
    for key, _ in COLUMNS[2:]:
        if key != "errors":
            row[key] = summary.get(key)
    return row


def _fmt(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return "%.2f" % value
    return str(value)


def run_parent(names, qids, lang: str) -> int:
    rows = []
    for name in names:
        cmd = [sys.executable, os.path.abspath(__file__), "--worker", name,
               "--queries", *qids, "--lang", lang]
        print("running config %s ..." % name, flush=True)
        results_path = os.path.join(RUNS_DIR, name, "results.json")
        # A results file left by an earlier run must not be read as this run's output: a
        # worker that crashed before writing would otherwise show FAILED beside old numbers.
        if os.path.exists(results_path):
            os.remove(results_path)
        proc = subprocess.run(cmd, cwd=ROOT)
        payload = None
        if os.path.exists(results_path):
            with open(results_path, encoding="utf-8") as fh:
                payload = json.load(fh)
        status = "ok" if proc.returncode == 0 else "FAILED (exit %d)" % proc.returncode
        row = _row_for(name, status, payload)
        if proc.returncode != 0:
            row["n"] = status
        rows.append(row)

    os.makedirs(RUNS_DIR, exist_ok=True)
    with open(os.path.join(RUNS_DIR, "ablation.json"), "w", encoding="utf-8") as fh:
        json.dump(rows, fh, ensure_ascii=False, indent=2)

    header = "| " + " | ".join(label for _, label in COLUMNS) + " |"
    rule = "|" + "---|" * len(COLUMNS)
    lines = [header, rule]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(row.get(key)) for key, _ in COLUMNS) + " |")
    table = "\n".join(lines)
    with open(os.path.join(RUNS_DIR, "ablation.md"), "w", encoding="utf-8") as fh:
        fh.write(table + "\n")
    print(table)
    print("\nwritten: eval_runs/ablation.md, eval_runs/ablation.json")
    return 0 if all(r["n"] != "" and not str(r["n"]).startswith("FAILED") for r in rows) else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run gold queries under each ablation config.")
    parser.add_argument("--configs", nargs="+", default=list(ablation_config.CONFIGS))
    parser.add_argument("--queries", nargs="+", default=None, help="gold query ids; default: all")
    parser.add_argument("--lang", choices=("bangla", "english"), default="bangla")
    parser.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    import metrics
    all_ids = [row["query_id"] for row in metrics.load_gold()]
    qids = args.queries or all_ids
    unknown = [q for q in qids if q not in all_ids]
    if unknown:
        parser.error("unknown gold query ids: %s" % ", ".join(unknown))

    if args.worker:
        return run_worker(args.worker, qids, args.lang)

    unknown_cfg = [c for c in args.configs if c not in ablation_config.CONFIGS]
    if unknown_cfg:
        parser.error("unknown configs: %s" % ", ".join(unknown_cfg))
    return run_parent(args.configs, qids, args.lang)


if __name__ == "__main__":
    raise SystemExit(main())
