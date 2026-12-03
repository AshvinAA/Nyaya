"""
Nyaya - regression tests :: retrieval bugs found in the 2026-12-03 audit

WHY THIS FILE EXISTS
--------------------
Each test below pins one bug that the audit found, so it cannot come back quietly:

  1. registry.chunk_document returned the FIRST CHARACTER of a chunk. Stage 4 dedup and the
     Stage 5 reranker both use that text, so the reranker scored "|" for table rows. The
     real-index test below reproduces the wage-table collapse that this caused.
  2. Stage 6 labelled over-budget parents "truncated" although nothing was cut, and it
     recorded a fallback for a condition that is not a degradation.
  3. Stage 7's trace note claimed dropped=0 as a fixed string. It is now counted.
  4. Stage 3's trace note printed a literal "%.3f".
  5. Stage 4 dropped the loser by list.index() (dict equality), not by position.
  6. The index, trace and parent-store paths depended on the working directory.

Most tests use fakes and need no models. The real-index test needs db/chroma_db (local,
gitignored) and is skipped when it is absent.

HOW TO RUN (repo root)
    python tests/test_retrieval_fixes.py
Exits 0 on pass, 1 on failure.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from ingestion import config as icfg  # noqa: E402
from retrieval import config as rcfg  # noqa: E402
from retrieval import registry  # noqa: E402
from retrieval import stage3_fuse  # noqa: E402
from retrieval import stage4_dedup  # noqa: E402
from retrieval import stage6_resolve  # noqa: E402
from retrieval import stage7_overlay  # noqa: E402


def check(cond, label):
    if not cond:
        raise AssertionError(label)
    print("  ok  -", label)


class FakeTrace:
    def __init__(self):
        self.fallbacks = []
        self.stages = {}

    def add_fallback(self, stage, reason, used):
        self.fallbacks.append((stage, reason))

    def record_stage(self, stage, record):
        self.stages[str(stage)] = record


# ---------------------------------------------------------------------------
# 1. registry.chunk_document returns the whole text
# ---------------------------------------------------------------------------

class FlatCollection:
    """Mimics chromadb get(): documents is a FLAT list, one string per id."""

    def __init__(self, text):
        self._text = text

    def get(self, ids=None, include=None):
        return {"ids": list(ids), "documents": [self._text for _ in ids]}


def test_chunk_document_returns_full_text():
    print("chunk_document returns the whole chunk, not one character")
    text = "শ্রেণিবিভাগ (গ্রেড) ও শ্রমিক পদবিন্যাস | মূল মজুরী (টাকা) | ১২,৫০০/-"
    original = registry.chroma_collection
    registry.chroma_collection = lambda: FlatCollection(text)
    try:
        got = registry.chunk_document("chk-any")
    finally:
        registry.chroma_collection = original
    check(got == text, "the full document string comes back unchanged")
    check(len(got) > 1, "not one character (the bug returned text[0])")


def test_chunk_document_missing_id_is_empty():
    print("chunk_document for an unknown id returns empty")

    class Empty:
        def get(self, ids=None, include=None):
            return {"ids": [], "documents": []}

    original = registry.chroma_collection
    registry.chroma_collection = lambda: Empty()
    try:
        check(registry.chunk_document("nope") == "", "an unknown id gives an empty string")
    finally:
        registry.chroma_collection = original


def test_real_wage_rows_are_not_collapsed():
    print("real index: wage-table rows survive Stage 4 dedup")
    db = os.path.join(ROOT, "db", "chroma_db")
    if not os.path.isdir(db):
        print("  skip - db/chroma_db not present in this checkout")
        return
    ids = ["chk6888", "chk6889", "chk6890", "chk6885", "chk6886", "chk6884", "chk6897"]
    texts = [registry.chunk_document(c) for c in ids]
    check(all(len(t) > 50 for t in texts), "every row's full text is available to dedup")
    from ingestion.deduplicator import _is_bangla, _tfidf_matrix
    check(all(_is_bangla(t) for t in texts), "the rows are routed to the Bangla scorer")
    mat, _ = _tfidf_matrix(texts)
    sub = np.asarray(mat, dtype=np.float32)
    sims = sub @ sub.T
    off = sims - np.eye(len(ids)) * 2
    check(float(off.max()) < rcfg.RETRIEVAL_NEAR_DUP_THRESHOLD,
          "no two wage-table rows reach the near-dup threshold (max %.3f)" % float(off.max()))


# ---------------------------------------------------------------------------
# 2. Stage 4 drops the loser by position
# ---------------------------------------------------------------------------

class FakeRegistry:
    def __init__(self, docs, metas):
        self.docs = docs
        self.metas = metas

    def chunk_metadata_batch(self, ids):
        return {i: self.metas[i] for i in ids}

    def chunk_metadata(self, cid):
        return self.metas[cid]

    def chunk_document(self, cid):
        return self.docs[cid]


def test_stage4_collapses_by_position():
    print("Stage 4 collapses near-duplicates and keeps the authority winner")
    bangla = "শ্রেণিবিভাগ (গ্রেড) ও শ্রমিক পদবিন্যাস | মূল মজুরী (টাকা) | বাড়ী ভাড়া ভাতা"
    docs = {"a": bangla, "b": bangla + " ", "c": "পূর্ণ ভিন্ন বাক্য এখানে আলাদা বিষয়বস্তু"}
    metas = {
        "a": {"text_layer": "consolidated_base", "source_act": "X", "authority_rank": "official_gazette"},
        "b": {"text_layer": "consolidated_base", "source_act": "X", "authority_rank": "advocacy_report"},
        "c": {"text_layer": "consolidated_base", "source_act": "X", "authority_rank": "official_gazette"},
    }
    pool = [{"chunk_id": "b", "rank": 1, "rrf_score": 0.5},
            {"chunk_id": "a", "rank": 2, "rrf_score": 0.4},
            {"chunk_id": "c", "rank": 3, "rrf_score": 0.3}]
    trace = FakeTrace()
    rec = stage4_dedup.retrieval_dedup(pool, FakeRegistry(docs, metas), trace)
    kept = [e["chunk_id"] for e in rec["deduped_pool"]]
    check("a" in kept and "b" not in kept, "the official gazette row wins over the advocacy copy")
    check("c" in kept, "a different row is kept")
    check(rec["collapsed_pairs"] and rec["collapsed_pairs"][0]["winner_id"] == "a",
          "the collapse is recorded with the right winner")


# ---------------------------------------------------------------------------
# 3. Stage 3 trace note is formatted
# ---------------------------------------------------------------------------

def test_stage3_note_formats_numbers():
    print("Stage 3 trace note")
    note = stage3_fuse._notes(2, 10, 0.1234)
    check(note == "lists=2 fused_pool=10 k=%d elapsed=0.123s" % stage3_fuse.cfg.RRF_K,
          "numbers are substituted, not printed literally")


# ---------------------------------------------------------------------------
# 4. Stage 6: over-budget is labelled honestly, nothing is cut, no fallback
# ---------------------------------------------------------------------------

class FakeParentRegistry:
    def __init__(self, sizes):
        self.sizes = sizes

    def resolve_parent(self, child):
        cid = child["chunk_id"]
        n = self.sizes[cid]
        # estimate_tokens counts words (about 1.3 tokens per word), so build n tokens of words
        return {"parent_id": "p-" + cid, "kind": "prose", "text": " ".join(["w"] * int(n / 1.3))}


def test_stage6_over_budget_is_labelled_and_not_cut():
    print("Stage 6 over-budget parents keep their full text and an accurate label")
    sizes = {"c1": 3000, "c2": 3000, "c3": 500}
    children = [{"chunk_id": c, "rank": i + 1, "rerank_score": 1.0 - 0.1 * i,
                 "parent_id": "p-" + c} for i, c in enumerate(sizes)]
    trace = FakeTrace()
    rec = stage6_resolve.resolve_parents(children, FakeParentRegistry(sizes), trace,
                                         metadata_by_id={c: {} for c in sizes})
    ids = [e["child_id"] for e in rec["resolved_context"]]
    check(ids == ["c1", "c2", "c3"], "no parent is dropped, even over the budget")
    over = [e for e in rec["resolved_context"] if e.get("over_budget")]
    check([e["child_id"] for e in over] == ["c2", "c3"],
          "every parent included in an over-budget context is flagged; c1 (within budget) is not")
    check(stage6_resolve.LABEL_OVER_BUDGET in over[0]["label"], "the label says over budget")
    check("truncated" not in over[0]["label"].lower(), "the label does not claim truncation")
    check(all(e["truncation_label"] is None for e in rec["resolved_context"]),
          "no truncation label is set, because nothing was cut")
    check(trace.fallbacks == [], "over budget is not recorded as a fallback")
    check(rec["fallback_triggered"] is False, "fallback_triggered stays False")
    check(len(rec["over_budget_events"]) == 2, "one over-budget event per flagged parent is recorded in the trace")


def test_stage6_missing_parent_is_still_a_fallback():
    print("Stage 6 missing parent is still a loud fallback")

    class NoParents:
        def resolve_parent(self, child):
            return None

    trace = FakeTrace()
    rec = stage6_resolve.resolve_parents([{"chunk_id": "z", "rank": 1, "parent_id": "p-z"}],
                                         NoParents(), trace, metadata_by_id={"z": {}})
    check(rec["fallback_triggered"] is True and trace.fallbacks, "a missing parent is recorded")
    check(rec["resolved_context"][0]["label"] == stage6_resolve.LABEL_PARENT_MISSING,
          "and the chunk is kept with the parent-missing label")


# ---------------------------------------------------------------------------
# 5. Stage 7: dropped is counted, and a pair is labelled, never dropped
# ---------------------------------------------------------------------------

def test_stage7_counts_dropped_entries():
    print("Stage 7 counts dropped entries and labels a base/overlay pair")
    base = {"child_id": "b1", "parent_id": "pb", "parent_kind": "prose", "parent_text_or_json": "Section 45 text",
            "label": "", "metadata": {"text_layer": "consolidated_base", "section_number": "45",
                                      "legal_status": "ratified"}}
    overlay = {"child_id": "o1", "parent_id": "po", "parent_kind": "prose", "parent_text_or_json": "Amended 45",
               "label": "", "metadata": {"text_layer": "amendment_overlay", "section_number": "15",
                                         "amends_section": "45", "legal_status": "ratified"}}
    trace = FakeTrace()
    rec = stage7_overlay.resolve_overlay([base, overlay], trace)
    check(rec["dropped"] == 0, "dropped is 0 and computed")
    check("dropped=0" in rec["notes"] and "entries_out=2" in rec["notes"], "the note reports the count")
    check(len(rec["dual_layer_pairs"]) == 1, "the pair is found")
    check(rec["labels_applied"]["b1"].startswith(stage7_overlay.cfg.LABEL_BASE_AMENDED)
          and rec["labels_applied"]["o1"].startswith(stage7_overlay.cfg.LABEL_OVERLAY_RATIFIED),
          "both sides carry the ratified labels")


# ---------------------------------------------------------------------------
# 6. Paths do not depend on the working directory
# ---------------------------------------------------------------------------

def test_paths_are_absolute_and_consistent():
    print("paths are anchored at the project root")
    check(os.path.isabs(icfg.OUT_DIR) and os.path.isabs(icfg.DB_DIR), "ingestion OUT_DIR and DB_DIR are absolute")
    check(os.path.isabs(rcfg.TRACE_DIR), "the trace folder is absolute")
    check(rcfg.PARENT_STORE_PATH == os.path.join(icfg.OUT_DIR, "parent_store.json"),
          "retrieval and ingestion share one parent-store path")
    check(registry._parent_store_path == rcfg.PARENT_STORE_PATH, "the registry reads that same path")


def main():
    test_chunk_document_returns_full_text()
    test_chunk_document_missing_id_is_empty()
    test_real_wage_rows_are_not_collapsed()
    test_stage4_collapses_by_position()
    test_stage3_note_formats_numbers()
    test_stage6_over_budget_is_labelled_and_not_cut()
    test_stage6_missing_parent_is_still_a_fallback()
    test_stage7_counts_dropped_entries()
    test_paths_are_absolute_and_consistent()
    print("\nALL PASS")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print("FAIL:", exc)
        sys.exit(1)
