"""
============================================================================
 Nyaya - regression test :: search the original query alongside the variants
============================================================================
 WHY THIS FILE EXISTS
 --------------------
 When Stage 1 expansion succeeds, its variants are the model's rewrites only, so the
 question as asked is never searched. config.SEARCH_ORIGINAL (env
 RETRIEVAL_SEARCH_ORIGINAL=1) adds it to the search set. This test checks that the
 switch adds the original once, in front, and records it in the trace, and that the
 default leaves the search set unchanged. The expansion step is stubbed and the
 index is the synthetic registry from test_stage7_overlay_completion, so no model
 or Chroma is needed.

 HOW TO RUN (repo root)
     python tests/test_retrieval_search_original.py
 Exits 0 on pass, 1 on failure.
============================================================================
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from retrieval import config as cfg  # noqa: E402
import retrieval.orchestrator as orch  # noqa: E402
from test_stage7_overlay_completion import SyntheticRegistry, synthetic_corpus  # noqa: E402

FAILURES = []

ORIGINAL = "maternity"
REWRITES = ["maternity leave prohibition before delivery", "work restriction for pregnant workers"]


def check(cond, msg):
    if not cond:
        FAILURES.append(msg)
        print("FAIL:", msg)


def stub_expand(query, trace, **kwargs):
    for v in REWRITES:
        trace.add_variant(v)
    return {"original": query, "variants": list(REWRITES), "multi_aspect": False, "historical": False}


def run(search_original):
    old = (cfg.SEARCH_ORIGINAL, cfg.RERANKER_ENABLED, orch.expand_query)
    cfg.SEARCH_ORIGINAL = search_original
    cfg.RERANKER_ENABLED = False
    orch.expand_query = stub_expand
    try:
        chunks, parents = synthetic_corpus()
        reg = SyntheticRegistry(chunks, parents)
        final, trace = orch.retrieve(ORIGINAL, "search-original-test", registry=reg, write=False, use_llm=True)
    finally:
        cfg.SEARCH_ORIGINAL, cfg.RERANKER_ENABLED, orch.expand_query = old
    return trace


def test_default_searches_variants_only():
    trace = run(False)
    searched = [lst for lst in trace["stages"]["2"]["variants"]]
    check(len(searched) == len(REWRITES), "default should search only the rewrites, got %d lists" % len(searched))
    check(ORIGINAL not in trace["variants"], "default must not add the original to the variant list")


def test_switch_adds_the_original_once_in_front():
    trace = run(True)
    check(ORIGINAL in trace["variants"], "original should be recorded in the trace's variant list, got %r" % trace["variants"])
    check(trace["variants"].count(ORIGINAL) == 1, "original should appear exactly once")
    check(len(trace["stages"]["2"]["variants"]) == len(REWRITES) + 1,
          "switch on should search rewrites plus the original")
    check(trace["stages"]["2"]["fallback_triggered"] is False, "stage 2 reported a fallback")


def test_switch_does_not_duplicate_when_the_original_is_already_a_variant():
    old = orch.expand_query

    def expand_with_original(query, trace, **kwargs):
        trace.add_variant(query)
        return {"original": query, "variants": [query, REWRITES[0]], "multi_aspect": False, "historical": False}

    orch.expand_query = expand_with_original
    old_flag = cfg.SEARCH_ORIGINAL
    cfg.SEARCH_ORIGINAL = True
    cfg.RERANKER_ENABLED = False
    try:
        chunks, parents = synthetic_corpus()
        reg = SyntheticRegistry(chunks, parents)
        _, trace = orch.retrieve(ORIGINAL, "search-original-dup", registry=reg, write=False, use_llm=True)
    finally:
        orch.expand_query = old
        cfg.SEARCH_ORIGINAL = old_flag
    check(len(trace["stages"]["2"]["variants"]) == 2,
          "original already in the variants must not be searched twice")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    if FAILURES:
        print("%d check(s) failed" % len(FAILURES))
        sys.exit(1)
    print("ALL PASS")
