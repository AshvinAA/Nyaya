"""
============================================================================
 Nyaya - regression test :: Stage 5 rerank query modes
============================================================================
 WHY THIS FILE EXISTS
 --------------------
 The 2026-12-04 gold run showed the reranker dropping gold sections that Stages 2-4
 had found (the s.26 notice clause, the historical document). The reranker scores
 the Bangla question against English chunks. config.RERANK_QUERY_MODE adds two
 measured alternatives that also score the Stage 1 English variants:
   variants_max  the max over the original query and every variant
   english_max   the max over the original query and the Latin-script variants
 The shipped default is "original", unchanged.

 These tests use a fake cross-encoder, so they run without the BGE reranker.

 HOW TO RUN (repo root)
     python tests/test_stage5_rerank_queries.py
 Exits 0 on pass, 1 on failure.
============================================================================
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from retrieval import config as cfg  # noqa: E402
from retrieval import stage5_rerank as s5  # noqa: E402

FAILURES = []


def check(cond, msg):
    if not cond:
        FAILURES.append(msg)
        print("FAIL:", msg)


ORIGINAL = "চাকরি থেকে অব্যাহতি দেওয়া হলে কত দিনের নোটিশ পাবো?"
EN_VARIANT = "What is the statutory notice period required for termination of employment?"
EN_VARIANT_2 = "Notice of termination and statutory notice period under the Act."
BN_VARIANT = "চাকরি হতে অব্যাহতির ক্ষেত্রে কত দিনের নোটিশ বাধ্যতামূলক?"


class FakeCrossEncoder:
    """Scores a (query, text) pair. A candidate whose text names the notice clause
    scores high only when the query is English, which mimics a Bangla query being
    judged poorly against an English chunk."""

    def __init__(self):
        self.calls = []

    def predict(self, pairs, show_progress_bar=False):
        self.calls.extend(pairs)
        out = []
        for query, text in pairs:
            english_query = not s5._is_bangla_text(query)
            is_notice = "notice" in text
            if is_notice and english_query:
                out.append(0.9)
            elif is_notice:
                out.append(0.05)
            else:
                out.append(0.3)
        return out


class FailingCrossEncoder:
    def predict(self, pairs, show_progress_bar=False):
        raise RuntimeError("model unavailable")


class FakeTrace:
    def __init__(self):
        self.stages = {}
        self.fallbacks = []

    def record_stage(self, nb, record):
        self.stages[str(nb)] = record

    def add_fallback(self, stage, reason, used):
        self.fallbacks.append((stage, reason, used))


POOL = [
    {"chunk_id": "other1", "text": "payment of wages within seven days", "rank": 1},
    {"chunk_id": "other2", "text": "leave with wages for a worker", "rank": 2},
    {"chunk_id": "notice26", "text": "termination with notice period of 120 days", "rank": 3},
    {"chunk_id": "other3", "text": "gratuity after completed years", "rank": 4},
]


def run(mode, variants, enc=None, enabled=True):
    old = (cfg.RERANK_QUERY_MODE, cfg.RERANKER_ENABLED, cfg.FINAL_K)
    cfg.RERANK_QUERY_MODE = mode
    cfg.RERANKER_ENABLED = enabled
    cfg.FINAL_K = 2
    fake = enc or FakeCrossEncoder()
    old_loader = s5._load_reranker
    s5._load_reranker = lambda: fake
    try:
        trace = FakeTrace()
        rec = s5.rerank([dict(e) for e in POOL], ORIGINAL, trace, registry=None, variants=variants)
    finally:
        s5._load_reranker = old_loader
        cfg.RERANK_QUERY_MODE, cfg.RERANKER_ENABLED, cfg.FINAL_K = old
    return rec, trace, fake


def test_query_list_per_mode():
    variants = [EN_VARIANT, BN_VARIANT, EN_VARIANT_2, EN_VARIANT]   # one duplicate, one Bangla
    check(s5.rerank_queries(ORIGINAL, variants, mode="original") == [ORIGINAL],
          "original mode must score the original query only")
    vm = s5.rerank_queries(ORIGINAL, variants, mode="variants_max")
    check(vm == [ORIGINAL, EN_VARIANT, BN_VARIANT, EN_VARIANT_2],
          "variants_max must be original + every distinct variant, got %r" % vm)
    em = s5.rerank_queries(ORIGINAL, variants, mode="english_max")
    check(em == [ORIGINAL, EN_VARIANT, EN_VARIANT_2],
          "english_max must be original + Latin variants only, got %r" % em)
    check(s5.rerank_queries(ORIGINAL, [BN_VARIANT], mode="english_max") == [ORIGINAL],
          "english_max with no Latin variant must fall back to the original query")
    check(s5.rerank_queries(ORIGINAL, [], mode="variants_max") == [ORIGINAL],
          "no variants must leave the original query alone")
    try:
        s5.rerank_queries(ORIGINAL, [], mode="bogus")
        check(False, "an unknown mode must raise")
    except ValueError:
        pass


def test_original_mode_is_the_shipped_behaviour():
    rec, trace, enc = run("original", [EN_VARIANT])
    queries_scored = {q for q, _ in enc.calls}
    check(queries_scored == {ORIGINAL}, "original mode scored something other than the original: %s" % queries_scored)
    check(rec["rerank_query_mode"] == "original" and rec["rerank_queries"] == [ORIGINAL],
          "original mode trace does not record its query")
    check("scored_against=original" in rec["notes"], "notes do not say the query mode")
    # Under the Bangla query the notice chunk loses (0.05), so it is not in the top 2.
    check("notice26" not in [x["chunk_id"] for x in rec["final_topk"]],
          "original mode should leave the notice chunk out when the Bangla query judges it")


def test_english_max_promotes_the_gold_chunk():
    rec, trace, enc = run("english_max", [EN_VARIANT, BN_VARIANT])
    top = [x["chunk_id"] for x in rec["final_topk"]]
    check(top[0] == "notice26", "english_max should rank the notice chunk first, got %s" % top)
    scored = {q for q, _ in enc.calls}
    check(BN_VARIANT not in scored, "english_max must not score a Bangla variant")
    check(EN_VARIANT in scored and ORIGINAL in scored, "english_max must score the original and the English variant")
    check(rec["rerank_query_mode"] == "english_max", "trace did not record english_max")


def test_variants_max_keeps_the_best_score_per_candidate():
    rec, trace, enc = run("variants_max", [EN_VARIANT, BN_VARIANT])
    by_id = {x["chunk_id"]: x["rerank_score"] for x in rec["reranked_pool"]}
    check(abs(by_id["notice26"] - 0.9) < 1e-6,
          "variants_max must keep the best (English) score for the notice chunk, got %s" % by_id["notice26"])
    check(abs(by_id["other1"] - 0.3) < 1e-6, "non-notice chunk score changed unexpectedly: %s" % by_id["other1"])
    # Pairs scored = queries x candidates, nothing more or less.
    check(len(enc.calls) == 3 * len(POOL), "expected %d pairs, got %d" % (3 * len(POOL), len(enc.calls)))


def test_reranker_failure_still_falls_back_loudly():
    rec, trace, enc = run("english_max", [EN_VARIANT], enc=FailingCrossEncoder())
    check(rec["fallback_triggered"] is True, "a failing reranker must trigger the fallback")
    check(rec["rerank_queries"] == [], "a failed rerank must not claim queries were scored")
    check(any(f[0] == 5 for f in trace.fallbacks), "the fallback was not recorded in the trace")


def test_disabled_reranker_is_unchanged():
    rec, trace, enc = run("english_max", [EN_VARIANT], enabled=False)
    check(enc.calls == [], "a disabled reranker must not score anything")
    check(rec["rerank_query_mode"] is None, "disabled reranker should record no query mode")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    if FAILURES:
        print("%d check(s) failed" % len(FAILURES))
        sys.exit(1)
    print("ALL PASS")
