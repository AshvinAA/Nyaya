"""
============================================================================
 Nyaya - regression tests :: repo audit fixes (2026-12-10)
============================================================================
 WHY THIS FILE EXISTS
 --------------------
 A full-repo audit found these bugs. Each test fails on the old code:

   1. A live or cached Stage 1 expansion wrote no stages["1"] record, so every real
      trace failed trace.assert_trace_wellformed ("missing stages: ['1']"). A Stage 1
      fallback also left trace["variants"] empty although the original was searched.
   2. Stage 4 kept comparing an entry after it had lost, so a dropped chunk could
      "win" against a later one and drop it too.
   3. generation.checks.gold_checks scored a "no_passages" abstention as a failure.
   4. eval.judge always judged the Bangla question, even for an answer generated from
      the English one, and did not notice a trace built for a different query.
   5. eval.run_ablation read a results.json left by an earlier run, so a crashed
      config showed FAILED beside old numbers.
   6. factory: "20270115" (accepted by date.fromisoformat) was compared as a string
      with "2027-01-31", so an open vacancy read as expired.
   7. ingestion dedup: an exact-text twin's winner depended on file order, so a
      superseded copy could demote the in-force chunk.
   8. ingestion/run_pipeline.py: --stages 123 overwrote parent_store.json with {}, and
      --no-embed replaced it with a store the existing index did not match.
   9. retrieval.cli printed Bangla to a cp1252 pipe on Windows and crashed.

 No model is loaded and no network is used: Stage 4 similarity is stubbed, the
 reranker is off, and the Stage 1 model is a fake.

 HOW TO RUN (repo root)
     python tests/test_repo_audit_fixes.py
 Exits 0 on pass, 1 on failure.
============================================================================
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for path in (ROOT, HERE):
    if path not in sys.path:
        sys.path.insert(0, path)

from retrieval import config as cfg  # noqa: E402
from retrieval import stage1_expand, stage4_dedup  # noqa: E402
from retrieval.trace import PARTIAL_STAGE_CHECK, assert_trace_wellformed  # noqa: E402
import retrieval.orchestrator as orch  # noqa: E402
from test_stage7_overlay_completion import SyntheticRegistry, synthetic_corpus  # noqa: E402

FAILURES = []


def check(cond, msg):
    if cond:
        print("  ok  -", msg)
    else:
        FAILURES.append(msg)
        print("  FAIL -", msg)


# ---------------------------------------------------------------------------
# 1. Stage 1 record on the live / cached / fallback paths
# ---------------------------------------------------------------------------

class _Reply:
    def __init__(self, content):
        self.content = content


class GoodModel:
    def invoke(self, messages):
        return _Reply(json.dumps({"original": "x",
                                  "variants": ["maternity work prohibition before delivery",
                                               "woman worker eight weeks"],
                                  "multi_aspect": False, "historical": False}))


class DownModel:
    def invoke(self, messages):
        raise RuntimeError("model unavailable (test)")


def _retrieve_with(model, query="maternity work prohibition"):
    """The real orchestrator and the real expand_query, with a fake model and no cache."""
    saved = (orch.expand_query, cfg.RERANKER_ENABLED, stage4_dedup._pool_similarity)

    def expand(q, trace):
        return stage1_expand.expand_query(q, trace, model=model, use_cache=False)

    orch.expand_query = expand
    cfg.RERANKER_ENABLED = False
    stage4_dedup._pool_similarity = lambda texts: (np.zeros((len(texts), len(texts)), np.float32), "stub")
    try:
        chunks, parents = synthetic_corpus()
        return orch.retrieve(query, "audit-s1", registry=SyntheticRegistry(chunks, parents),
                             write=False, use_llm=True)
    finally:
        orch.expand_query, cfg.RERANKER_ENABLED, stage4_dedup._pool_similarity = saved


def test_stage1_record_on_successful_expansion():
    print("Stage 1 is recorded when the expansion succeeds")
    final, trace = _retrieve_with(GoodModel())
    s1 = trace["stages"].get("1") or {}
    check("1" in trace["stages"], "stages['1'] exists after a live expansion")
    check(s1.get("expansion_source") == "live" and s1.get("fallback_triggered") is False,
          "the record says live, no fallback")
    check(len(s1.get("variants", [])) == 2, "the record carries the model's variants")
    check(bool(final), "the synthetic query reaches a final context")
    check(assert_trace_wellformed(trace) == [], "the trace is well formed: %s" % assert_trace_wellformed(trace))


def test_stage1_record_and_variant_on_fallback():
    print("Stage 1 fallback is recorded, and the original is the recorded variant")
    query = "maternity work prohibition"
    final, trace = _retrieve_with(DownModel(), query)
    s1 = trace["stages"].get("1") or {}
    check(s1.get("fallback_triggered") is True and s1.get("reason") == "llm_unavailable",
          "the record shows the fallback and why")
    check(trace["variants"] == [query], "trace variants hold the original that was searched")
    check(trace["expansion_source"] == "fallback", "expansion_source says fallback")
    check(assert_trace_wellformed(trace) == [], "the trace is well formed: %s" % assert_trace_wellformed(trace))


def test_partial_stage_check_accepts_a_skipped_mmr_record():
    print("PARTIAL_STAGE_CHECK['5b'] accepts a skipped MMR record that says why")
    rule = PARTIAL_STAGE_CHECK["5b"]
    check(rule({"mmr_applied": False, "reason_if_skipped": "single aspect"}), "skip with a reason passes")
    check(rule({"mmr_applied": True}), "an applied MMR passes")
    check(not rule({"mmr_applied": False}), "a skip with no reason fails")


# ---------------------------------------------------------------------------
# 2. Stage 4: a dropped entry stops comparing
# ---------------------------------------------------------------------------

class _FakeTrace:
    def __init__(self):
        self.stages, self.fallbacks = {}, []

    def record_stage(self, nb, rec):
        self.stages[str(nb)] = rec

    def add_fallback(self, *args):
        self.fallbacks.append(args)


class _DedupRegistry:
    def __init__(self, metas):
        self.metas = metas

    def chunk_metadata_batch(self, ids):
        return {i: self.metas[i] for i in ids}

    def chunk_metadata(self, cid):
        return self.metas[cid]

    def chunk_document(self, cid):
        return "text of " + cid


def test_stage4_loser_does_not_drop_later_entries():
    print("Stage 4: an entry that lost a pair cannot drop a later entry")
    same = {"text_layer": "consolidated_base", "source_act": "Act"}
    metas = {"A": dict(same, authority_rank="advocacy_report"),
             "B": dict(same, authority_rank="official_gazette"),
             "C": dict(same, authority_rank="advocacy_report")}
    # A~B and A~C are near-dups; B~C is not. B beats A on authority, so A goes. C is a
    # near-dup only of A, which is already gone, so C must survive.
    sims = np.array([[1.0, 0.95, 0.95], [0.95, 1.0, 0.5], [0.95, 0.5, 1.0]], np.float32)
    saved = stage4_dedup._pool_similarity
    stage4_dedup._pool_similarity = lambda texts: (sims, "stub")
    try:
        pool = [{"chunk_id": c, "rrf_score": 1.0 / (i + 1), "rank": i + 1} for i, c in enumerate("ABC")]
        rec = stage4_dedup.retrieval_dedup(pool, _DedupRegistry(metas), _FakeTrace())
    finally:
        stage4_dedup._pool_similarity = saved
    kept = [e["chunk_id"] for e in rec["deduped_pool"]]
    check(kept == ["B", "C"], "B and C survive, A is collapsed into B (got %s)" % kept)
    check([(p["winner_id"], p["loser_id"]) for p in rec["collapsed_pairs"]] == [("B", "A")],
          "exactly one collapse is recorded")


# ---------------------------------------------------------------------------
# 3. gold_checks credits a no_passages abstention
# ---------------------------------------------------------------------------

def test_gold_checks_no_passages_abstention():
    print("gold_checks: a no_passages abstention passes the no-provision check")
    from generation import checks, generate as gen

    class NeverCalled:
        def invoke(self, messages):
            raise AssertionError("the model must not be called with no passages")

    row = {"gold_figure": None, "gold_section_number": "NONE — no provision in corpus"}
    res = gen.generate("q", [], NeverCalled())
    check(checks.gold_checks(res, row)["abstains_when_no_provision"] is True,
          "no passages -> abstained, names no section -> pass")
    malformed = {"status": "malformed_output", "answer": None, "abstain": None, "checks": None}
    check(checks.gold_checks(malformed, row)["abstains_when_no_provision"] is False,
          "a malformed reply is still not an abstention")


# ---------------------------------------------------------------------------
# 4. The judge reads the question that was answered
# ---------------------------------------------------------------------------

def test_judge_uses_the_generated_query():
    print("eval.judge judges the generated query, against a matching trace only")
    from eval import judge

    tmp = tempfile.mkdtemp(prefix="nyaya_audit_judge_")
    saved_root = judge.ROOT
    judge.ROOT = tmp
    try:
        os.makedirs(os.path.join(tmp, "generation_runs"))
        os.makedirs(os.path.join(tmp, "retrieval_traces"))
        english = "What is the minimum wage?"

        def write(gen_query, trace_query):
            with open(os.path.join(tmp, "generation_runs", "q0001.json"), "w", encoding="utf-8") as fh:
                json.dump({"status": "ok", "answer": "12,500 taka [P1].", "query": gen_query}, fh)
            with open(os.path.join(tmp, "retrieval_traces", "q0001.json"), "w", encoding="utf-8") as fh:
                json.dump({"original": trace_query, "final_context_set": [
                    {"chunk_id": "c1", "label": "", "parent_text_or_json": "Grade 4: 12,500", "metadata": {}}]}, fh)

        sent = {}

        def fake_call(model, body):
            sent["text"] = body["contents"][0]["parts"][0]["text"]
            return {"candidates": [{"content": {"parts": [{"text": json.dumps(
                {"claims": [], "answers_question": True, "covers_reference": True,
                 "labels_respected": None})}]}}]}

        row = {"query_id": "q0001", "query_bangla": "ন্যূনতম মজুরী কত?", "gold_answer_gist": "12500"}
        write(english, english)
        judge.judge_one(row, "judge-model", fake_call)
        check(sent.get("text", "").startswith("QUESTION:\n" + english),
              "the English answer is judged against the English question")

        sent.clear()
        write(english, row["query_bangla"])
        res = judge.judge_one(row, "judge-model", fake_call)
        check("skipped" in res and not sent, "a trace built for another query is skipped, nothing sent")
    finally:
        judge.ROOT = saved_root
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# 5. The ablation table never shows a previous run's numbers
# ---------------------------------------------------------------------------

def test_ablation_ignores_stale_results():
    print("eval.run_ablation: a crashed config is not shown with old numbers")
    from eval import run_ablation

    tmp = tempfile.mkdtemp(prefix="nyaya_audit_abl_")
    saved = (run_ablation.RUNS_DIR, run_ablation.subprocess.run)
    run_ablation.RUNS_DIR = tmp
    try:
        os.makedirs(os.path.join(tmp, "baseline"))
        with open(os.path.join(tmp, "baseline", "results.json"), "w", encoding="utf-8") as fh:
            json.dump({"summary": {"n_queries": 8, "doc_hit_final": 1.0}, "results": []}, fh)

        class Crashed:
            returncode = 1

        run_ablation.subprocess.run = lambda cmd, cwd=None: Crashed()
        rc = run_ablation.run_parent(["baseline"], ["q0001"], "bangla")
        with open(os.path.join(tmp, "ablation.json"), encoding="utf-8") as fh:
            row = json.load(fh)[0]
        check(rc == 1 and str(row["n"]).startswith("FAILED"), "the crash is reported")
        check(row.get("doc_hit_final") in ("", None), "no stale metric beside it (got %r)" % row.get("doc_hit_final"))
    finally:
        run_ablation.RUNS_DIR, run_ablation.subprocess.run = saved
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# 6. factory dates
# ---------------------------------------------------------------------------

def test_factory_accepts_basic_format_dates():
    print("factory: a basic-format date compares as a date")
    from factory import demo, introductions, matching, store

    tmp = tempfile.mkdtemp(prefix="nyaya_audit_factory_")
    try:
        path = os.path.join(tmp, "f.sqlite")
        demo.init_demo(path)
        conn = store.connect(path)
        iso = [m["vacancy_id"] for m in matching.match(conn, "Gazipur", "sewing_operator", "2027-01-15")["matches"]]
        basic = [m["vacancy_id"] for m in matching.match(conn, "Gazipur", "sewing_operator", "20270115")["matches"]]
        check(iso == ["DEMO-A1"] and basic == iso, "20270115 matches like 2027-01-15 (got %s vs %s)" % (basic, iso))
        introductions.record_consent(conn, "w1", "DEMO-A", "2027-01-01")
        intro = introductions.request_introduction(conn, "w1", "DEMO-A1", "20270115")
        created = conn.execute("SELECT created_on FROM introductions WHERE intro_id = ?", (intro,)).fetchone()[0]
        check(created == "2027-01-15", "the introduction is stored with the canonical date")
        conn.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# 7. ingestion exact dedup keeps the in-force twin
# ---------------------------------------------------------------------------

def test_exact_dedup_keeps_the_in_force_twin():
    print("ingestion dedup: an exact twin never demotes the in-force chunk")
    from ingestion import deduplicator

    text = "Every worker shall be entitled to leave with wages for the period stated in this section."

    def chunk(cid, in_force, status, doc):
        return {"chunk_id": cid, "text": text, "est_tokens": 20, "kind": "leaf", "doc": doc,
                "in_force": in_force, "legal_status": status, "authority_rank": "official_gazette"}

    for order in ("superseded first", "in-force first"):
        old = chunk("old", False, "superseded", "a_2015")
        new = chunk("new", True, "ratified", "b_2018")
        pair = [old, new] if order == "superseded first" else [new, old]
        deduplicator.dedup(pair)
        check(new.get("retrievable", True) is True and old.get("retrievable") is False,
              "%s: the in-force chunk stays retrievable" % order)


# ---------------------------------------------------------------------------
# 8. run_pipeline never clobbers the parent store the live index uses
# ---------------------------------------------------------------------------

def _run_pipeline(argv):
    from ingestion import run_pipeline
    saved = sys.argv
    sys.argv = ["run_pipeline.py"] + argv
    try:
        run_pipeline.main()
        return 0
    except SystemExit as exc:
        return exc.code
    finally:
        sys.argv = saved


def test_run_pipeline_keeps_the_live_parent_store():
    print("run_pipeline: partial and --no-embed runs leave parent_store.json alone")
    tmp = tempfile.mkdtemp(prefix="nyaya_audit_ingest_")
    try:
        docs, out, db = (os.path.join(tmp, d) for d in ("docs", "out", "db"))
        os.makedirs(docs)
        os.makedirs(out)
        with open(os.path.join(docs, "note.txt"), "w", encoding="utf-8") as fh:
            fh.write("A short study note about wages and notice for garment workers in Bangladesh.\n")
        live = {"par0001": {"parent_id": "par0001", "kind": "prose", "text": "the live index's parent"}}
        manifest = {"model": "BAAI/bge-m3", "n_indexed": 1}
        for name, payload in (("parent_store.json", live), ("index_manifest.json", manifest)):
            with open(os.path.join(out, name), "w", encoding="utf-8") as fh:
                json.dump(payload, fh)

        def read(name):
            with open(os.path.join(out, name), encoding="utf-8") as fh:
                return json.load(fh)

        common = ["--docs-dir", docs, "--out-dir", out, "--db-dir", db]
        _run_pipeline(common + ["--stages", "123"])
        check(read("parent_store.json") == live, "--stages 123 leaves parent_store.json untouched")

        _run_pipeline(common + ["--no-embed"])
        check(read("parent_store.json") == live, "--no-embed leaves parent_store.json untouched")
        check(os.path.exists(os.path.join(out, "parent_store.unindexed.json")),
              "--no-embed writes its own store beside it")
        check(read("index_manifest.json") == manifest, "--no-embed leaves the live index manifest alone")
        check(not os.path.exists(db), "no index directory was created")

        code = _run_pipeline(common + ["--stages", "12357"])
        check(code == 2 and read("parent_store.json") == live, "stage 7 without stage 4 is refused up front")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# 9. retrieval.cli prints Bangla to a pipe
# ---------------------------------------------------------------------------

def test_retrieval_cli_prints_bangla_to_a_pipe():
    print("retrieval.cli: Bangla output survives a piped stdout")
    script = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "import retrieval.cli as c\n"
        "def fake(q, qid, use_llm):\n"
        "    t = {'original': q, 'query_id': qid, 'variants': [q], 'stages': {},\n"
        "         'final_context_set': [{'chunk_id': 'c1'}], 'overall_fallbacks': [], 'timings': {}}\n"
        "    return t['final_context_set'], t\n"
        "c.retrieve = fake\n"
        "sys.exit(c.main(['\\u09a8\\u09cd\\u09af\\u09c2\\u09a8\\u09a4\\u09ae', '--no-llm']))\n" % ROOT
    )
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONIOENCODING", "PYTHONUTF8")}
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, env=env, timeout=300)
    out = proc.stdout.decode("utf-8", errors="replace")
    check(proc.returncode == 0, "exit 0 (stderr tail: %s)" % proc.stderr.decode("utf-8", "replace")[-300:])
    check("ন্যূনতম" in out, "the Bangla query is printed as UTF-8")


def main():
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    if FAILURES:
        print("\n%d check(s) failed" % len(FAILURES))
        return 1
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
