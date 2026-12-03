"""
Nyaya - regression tests :: two design faults found in the 2026-12-03 audit

  1. MMR (Stage 5b) only reordered the five chunks Stage 5 had already chosen, so it could never
     change what reached the final set. It now selects FINAL_K chunks from the reranked pool. The
     test below needs a diverse chunk from outside the original top five to be able to win.

  2. The expansion prompt kept Bangla questions in Bangla, so the search never bridged to the
     English Act, which the design requires. It also flagged any question about an amendment as
     historical. The prompt now asks for a formal English legal-register variant, and it limits the
     historical flag to questions about an earlier state of the law.

HOW TO RUN (repo root)
    python tests/test_retrieval_design_fixes.py
Exits 0 on pass, 1 on failure.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from retrieval import config as cfg  # noqa: E402
from retrieval import stage1_expand  # noqa: E402
from retrieval import stage5b_mmr  # noqa: E402


def check(cond, label):
    if not cond:
        raise AssertionError(label)
    print("  ok  -", label)


class FakeTrace:
    def __init__(self):
        self.stages = {}

    def record_stage(self, stage, record):
        self.stages[str(stage)] = record

    def add_fallback(self, *args):
        pass


def test_mmr_can_select_from_beyond_the_original_top_five():
    print("MMR chooses the final set from the reranked pool, so diversity can change it")
    k = int(cfg.FINAL_K)
    # Candidates 1-5 are near-duplicates (the same direction); candidate 6 is different and ranked sixth.
    same = [1.0, 0.0, 0.0, 0.0]
    pool = []
    vectors = {}
    for i in range(5):
        cid = "c%d" % (i + 1)
        pool.append({"chunk_id": cid, "rerank_score": 1.0 - 0.05 * i})
        vectors[cid] = same
    pool.append({"chunk_id": "c6", "rerank_score": 0.5})
    vectors["c6"] = [0.0, 1.0, 0.0, 0.0]
    rec = stage5b_mmr.optional_mmr(pool, vectors, {"multi_aspect": True}, FakeTrace())
    chosen = [e["chunk_id"] for e in rec["mmr_topk"]]
    check(rec["mmr_applied"] is True, "MMR runs for a multi-aspect query")
    check(len(chosen) == k, "exactly FINAL_K chunks are selected")
    check("c6" in chosen, "the diverse sixth candidate enters the set (it could never do so before)")
    check(chosen[0] == "c1", "the top-relevance chunk is still kept first")


def test_mmr_is_skipped_for_single_aspect():
    print("MMR stays off for a single-aspect query")
    rec = stage5b_mmr.optional_mmr([{"chunk_id": "a", "rerank_score": 1.0}], {"a": [1.0]},
                                   {"multi_aspect": False}, FakeTrace())
    check(rec["mmr_applied"] is False and rec["mmr_topk"] is None, "no MMR, no set changed")


def test_expansion_prompt_bridges_to_english_and_limits_historical():
    print("the expansion prompt bridges to English and limits the historical flag")
    p = stage1_expand._SYSTEM_PROMPT
    check("ENGLISH legal register" in p, "an English legal-register variant is required")
    check("BANGLA legal register" in p, "a Bangla variant is asked for when the question is Bangla")
    check("NOT historical" in p, "amendment questions are explicitly not historical")
    check("SAME language" not in p, "the old 'keep the same language' instruction is gone")


def test_fingerprint_changes_with_the_prompt():
    print("the cache fingerprint follows the prompt, so an old cache cannot be reused")
    before = stage1_expand.expansion_fingerprint()
    original = stage1_expand._SYSTEM_PROMPT
    try:
        stage1_expand._SYSTEM_PROMPT = original + " changed"
        check(stage1_expand.expansion_fingerprint() != before, "a changed prompt gives a new fingerprint")
    finally:
        stage1_expand._SYSTEM_PROMPT = original


def main():
    test_mmr_can_select_from_beyond_the_original_top_five()
    test_mmr_is_skipped_for_single_aspect()
    test_expansion_prompt_bridges_to_english_and_limits_historical()
    test_fingerprint_changes_with_the_prompt()
    print("\nALL PASS")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print("FAIL:", exc)
        sys.exit(1)
