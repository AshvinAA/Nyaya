"""
============================================================================
 Nyaya - regression test :: registry <-> Chroma contract
============================================================================
 WHY THIS FILE EXISTS
 --------------------
 The 2026-12-02 gold run stored ONE CHARACTER per chunk as the document text.
 chunk_document read a flat Chroma result as if it were nested, so Stage 4 dedup
 and Stage 5 rerank scored "|" and "ত" instead of the chunk, and collapsed distinct
 gazette table rows, dropping the 12,500 wage row. Every other retrieval test used
 a fake registry, so none of them could see it. These tests run the REAL registry
 functions against an in-memory Chroma collection, so the shape of Chroma's answers
 is checked, not assumed.

 No embedding model is loaded: the vectors are supplied explicitly and the
 collection has no embedding function.

 HOW TO RUN (repo root)
     python tests/test_registry_chroma_contract.py
 Exits 0 on pass, 1 on failure. Skips (exit 0, SKIPPED) if chromadb is missing.
============================================================================
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

FAILURES = []


def check(cond, msg):
    if not cond:
        FAILURES.append(msg)
        print("FAIL:", msg)


try:
    import chromadb
except ImportError:
    print("SKIPPED: chromadb is not installed")
    sys.exit(0)

from retrieval import registry  # noqa: E402

DIM = 3
BASE_DOC = "bangladesh_labour_act_2006_english_upto_2018"
OVERLAY_DOC = "bangladesh_labour_amendment_act_2026_bangla_gazette"


def make_collection():
    client = chromadb.EphemeralClient()
    name = "contract_%d" % id(object())
    return client.get_or_create_collection(name=name, embedding_function=None)


ROWS = [
    # id, document, metadata
    ("g4", "গ্রেড-৪: সহকারী অপারেটর | ১২,৫০০/-", {"doc": "gazette", "text_layer": "consolidated_base",
                                                    "section_number": "", "in_force": True,
                                                    "legal_status": "ratified"}),
    ("g3", "গ্রেড-৩: জুনিয়র অপারেটর | ১৩,৫০০/-", {"doc": "gazette", "text_layer": "consolidated_base",
                                                    "section_number": "", "in_force": True,
                                                    "legal_status": "ratified"}),
    ("base45", "maternity work prohibition eight weeks", {"doc": BASE_DOC, "text_layer": "consolidated_base",
                                                          "section_number": "45", "in_force": True,
                                                          "legal_status": "ratified"}),
    ("ov15", "eight weeks replaced by sixty days", {"doc": OVERLAY_DOC, "text_layer": "amendment_overlay",
                                                   "section_number": "15", "amends_section": "45",
                                                   "in_force": True, "legal_status": "ratified"}),
    ("ov_multi", "amends two sections", {"doc": OVERLAY_DOC, "text_layer": "amendment_overlay",
                                         "section_number": "3", "amends_section": "1;45",
                                         "in_force": True, "legal_status": "ratified"}),
    ("ov_old", "withdrawn amendment", {"doc": OVERLAY_DOC, "text_layer": "amendment_overlay",
                                       "section_number": "9", "amends_section": "45",
                                       "in_force": True, "legal_status": "superseded"}),
    ("ov_off", "not in force amendment", {"doc": OVERLAY_DOC, "text_layer": "amendment_overlay",
                                          "section_number": "8", "amends_section": "45",
                                          "in_force": False, "legal_status": "pending_ratification"}),
    ("ov_other", "amends section 26 only", {"doc": OVERLAY_DOC, "text_layer": "amendment_overlay",
                                            "section_number": "7", "amends_section": "26",
                                            "in_force": True, "legal_status": "ratified"}),
]


def load(col):
    ids = [r[0] for r in ROWS]
    docs = [r[1] for r in ROWS]
    metas = [r[2] for r in ROWS]
    col.add(ids=ids, documents=docs, metadatas=metas, embeddings=[[0.1, 0.2, 0.3] for _ in ROWS])


def with_collection(fn):
    col = make_collection()
    load(col)
    real = registry.chroma_collection
    registry.chroma_collection = lambda: col
    try:
        fn()
    finally:
        registry.chroma_collection = real


def test_chunk_document_returns_the_whole_text():
    def body():
        text = registry.chunk_document("g4")
        check(text == ROWS[0][1],
              "chunk_document returned %r, expected the full stored text" % text[:40])
        check(len(text) > 1, "chunk_document returned a single character (the 2026-12-02 bug)")
        check(registry.chunk_document("missing-id") == "", "missing id should give empty text")
    with_collection(body)


def test_chunk_metadata_batch_maps_each_id():
    def body():
        got = registry.chunk_metadata_batch(["base45", "nope"])
        check(got["base45"] is not None and got["base45"]["section_number"] == "45",
              "metadata batch lost the section number")
        check(got["nope"] is None, "missing id should map to None")
    with_collection(body)


def test_overlay_children_for_section_matches_multi_section_and_filters_status():
    def body():
        hits_45 = sorted(cid for cid, _ in registry.overlay_children_for_section("45"))
        check(hits_45 == ["ov15", "ov_multi"],
              "overlays amending 45 should be ov15 and ov_multi (in force, not superseded), got %s" % hits_45)
        check("ov_old" not in hits_45, "superseded overlay was returned")
        check("ov_off" not in hits_45, "not-in-force overlay was returned")
        hits_26 = [cid for cid, _ in registry.overlay_children_for_section("26")]
        check(hits_26 == ["ov_other"], "section 26 overlay wrong: %s" % hits_26)
        check(registry.overlay_children_for_section("999") == [], "unknown section should give nothing")
        check(all(m["text_layer"] == "amendment_overlay" for _, m in registry.overlay_children_for_section("45")),
              "a non-overlay chunk leaked into the overlay lookup")
        # the section "1" must match ov_multi's "1;45" but not ov15's "45"
        hits_1 = [cid for cid, _ in registry.overlay_children_for_section("1")]
        check(hits_1 == ["ov_multi"], "'1' should match only the multi-section amendment, got %s" % hits_1)
    with_collection(body)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    if FAILURES:
        print("%d check(s) failed" % len(FAILURES))
        sys.exit(1)
    print("ALL PASS")
