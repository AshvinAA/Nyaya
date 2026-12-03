"""
Nyaya - regression tests :: bugs found in the 2026-12-03 whole-repo review

WHY THIS FILE EXISTS
--------------------
Each test pins one defect that the review reproduced, so it cannot come back quietly:

  1. Stage 1 read the model's flags with bool(): the JSON string "false" became True, which
     switches on the historical filter and widens the legal filter.
  2. The default expansion model did not match the expansion cache, so the cache was ignored
     on every run that did not set RETRIEVAL_EXPAND_GEMINI_MODEL.
  3. Stage 2 ignored the registry it was given and called the module-level dense_search, and a
     variant that failed to search left no trace entry.
  4. Stage 3 recorded an empty-input fallback in its record but not in the trace.
  5. Stage 5b recorded fallback_triggered=False while logging a fallback.
  6. The index writer fell back to a MiniLM model by default. That fallback deletes the working
     1024-dim BGE-M3 collection and replaces it with 384-dim vectors.
  7. The dense result's "score" was Chroma's cosine DISTANCE, recorded as a similarity.
  8. A voice turn with an empty answer raised instead of asking the caller to repeat.
  9. The judge could be run with the generator model, so a model graded its own answers.

These tests use fakes and need no models, no network and no API quota.

HOW TO RUN (repo root)
    python tests/test_repo_review_fixes.py
Exits 0 on pass, 1 on failure.
"""

import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_DIR = os.path.join(ROOT, "eval")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from retrieval import config as cfg  # noqa: E402
from retrieval import registry  # noqa: E402
from retrieval import stage1_expand as s1  # noqa: E402
from retrieval import stage2_search  # noqa: E402
from retrieval import stage3_fuse  # noqa: E402
from retrieval import stage5b_mmr  # noqa: E402
from retrieval import trace as trace_mod  # noqa: E402


def check(cond, label):
    if not cond:
        raise AssertionError(label)
    print("  ok  -", label)


def _stages_in_fallbacks(trace_obj):
    return {f["stage"] for f in trace_obj.finalize([], {})["overall_fallbacks"]}


# ---------------------------------------------------------------------------
# 1. Stage 1 flags are strict booleans
# ---------------------------------------------------------------------------

def test_stage1_flags_are_strict():
    print("stage 1 flags")
    base = {"variants": ["a formal legal variant"]}

    env = s1._parse_envelope(json.dumps(dict(base, multi_aspect="false", historical="false")), "q", 3)
    check(env["historical"] is False and env["multi_aspect"] is False,
          'quoted "false" flags read as False (bool("false") was True)')

    env = s1._parse_envelope(json.dumps(dict(base, multi_aspect="true", historical="true")), "q", 3)
    check(env["historical"] is True and env["multi_aspect"] is True, 'quoted "true" flags read as True')

    env = s1._parse_envelope(json.dumps(dict(base, historical=True)), "q", 3)
    check(env["historical"] is True, "JSON true still reads as True")

    env = s1._parse_envelope(json.dumps(dict(base, historical="yes")), "q", 3)
    check(env["historical"] is False, "unrecognised flag text reads as False (default-strict)")

    env = s1._parse_envelope(json.dumps(base), "q", 3)
    check(env["historical"] is False and env["multi_aspect"] is False, "missing flags read as False")

    check(s1._as_flag(0) is False and s1._as_flag(1) is True, "numeric flags: 1 is True, 0 is False")


def test_cached_flags_are_strict():
    print("stage 1 cache flags")
    fd, path = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    saved = cfg.EXPAND_CACHE_PATH
    try:
        doc = {
            "fingerprint": s1.expansion_fingerprint(),
            "entries": {"q": {"variants": ["v"], "multi_aspect": "false", "historical": "false"}},
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(doc, fh)
        cfg.EXPAND_CACHE_PATH = path
        env = s1._cached_envelope("q", trace_mod.Trace("t", "q"), 3)
        check(env is not None and env["historical"] is False and env["multi_aspect"] is False,
              "a cached entry with quoted false flags reads as False")
    finally:
        cfg.EXPAND_CACHE_PATH = saved
        os.remove(path)


# ---------------------------------------------------------------------------
# 2. The shipped default model matches the expansion cache
# ---------------------------------------------------------------------------

def test_default_expansion_model_matches_cache():
    print("expansion cache")
    env = {k: v for k, v in os.environ.items()
           if k not in ("RETRIEVAL_EXPAND_GEMINI_MODEL", "RETRIEVAL_EXPAND_PROVIDER")}
    code = ("import sys; sys.path.insert(0, %r); "
            "from retrieval import stage1_expand as s1; print(s1.expansion_fingerprint())" % ROOT)
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    check(out.returncode == 0, "fingerprint can be computed in a clean process")
    fingerprint = out.stdout.strip().splitlines()[-1]
    with open(os.path.join(EVAL_DIR, "expansion_cache.json"), encoding="utf-8") as fh:
        cache = json.load(fh)
    check(fingerprint == cache["fingerprint"],
          "the shipped default model and prompt match the expansion cache (fingerprint)")


# ---------------------------------------------------------------------------
# 3. Stage 2 uses the registry it was given, and records dropped variants
# ---------------------------------------------------------------------------

class _FlakyRegistry:
    def __init__(self):
        self.calls = []

    def dense_search(self, query_text, filter_params=None, k=10, retain_vectors=False):
        self.calls.append(query_text)
        if query_text == "bad variant":
            raise RuntimeError("index unreachable")
        return [{"chunk_id": "c1", "score": 0.9, "rank": 1, "metadata": {}, "text": "t"}]


def test_stage2_uses_injected_registry_and_records_drops():
    print("stage 2 search")
    reg = _FlakyRegistry()
    t = trace_mod.Trace("s2", "s2")
    rec = stage2_search.hybrid_search(
        {"variants": ["good variant", "bad variant"], "multi_aspect": False, "historical": False},
        reg, t)
    check(reg.calls == ["good variant", "bad variant"], "Stage 2 searches through the registry it was given")
    check(len(rec["variants"]) == 1, "the failing variant is dropped and the other is kept")
    check(rec["fallback_triggered"] is True and rec["failed_variants"][0]["variant"] == "bad variant",
          "the record names the dropped variant")
    check("2" in _stages_in_fallbacks(t), "the dropped variant appears in the trace fallbacks")


# ---------------------------------------------------------------------------
# 4. Stage 3 empty input is a recorded fallback
# ---------------------------------------------------------------------------

def test_stage3_empty_input_is_recorded():
    print("stage 3 fusion")
    t = trace_mod.Trace("s3", "s3")
    rec = stage3_fuse.rrf_fuse([], t)
    check(rec["fallback_triggered"] is True, "the record says a fallback happened")
    check("3" in _stages_in_fallbacks(t), "the trace records the Stage 3 fallback too")


# ---------------------------------------------------------------------------
# 5. Stage 5b: the record and the trace agree on the fallback
# ---------------------------------------------------------------------------

def test_stage5b_missing_vectors_is_consistent():
    print("stage 5b MMR")
    t = trace_mod.Trace("m", "m")
    final_topk = [{"chunk_id": "a", "rerank_score": 0.9}, {"chunk_id": "b", "rerank_score": 0.1}]
    rec = stage5b_mmr.optional_mmr(final_topk, {"a": [1.0, 0.0]}, {"multi_aspect": True}, t)
    check(rec["mmr_applied"] is False, "MMR is skipped when vectors are missing")
    check(rec["fallback_triggered"] is True, "the record marks the skip as a fallback")
    check("5b" in _stages_in_fallbacks(t), "the trace records the Stage 5b fallback")


# ---------------------------------------------------------------------------
# 6. The index writer does not replace BGE-M3 vectors unless told to
# ---------------------------------------------------------------------------

class _NoBgeEmbedder:
    def __init__(self, name, *args, **kwargs):
        if "bge" in name.lower():
            raise OSError("simulated: BGE-M3 cannot be loaded")
        self.device = "cpu"

    def get_sentence_embedding_dimension(self):
        return 384

    def encode(self, texts, **kwargs):
        return np.ones((len(texts), 384), dtype=np.float32)


def test_index_write_keeps_bge_index_by_default():
    print("ingestion index write")
    import chromadb
    from ingestion import indexer

    children = [{"chunk_id": "new1", "text": "Notice period text", "retrievable": True, "kind": "prose",
                 "doc": "d", "section_number": "26", "section_path": "CHAPTER II · Section 26",
                 "parent_id": "p1", "est_tokens": 10, "page": 1}]
    tmp = tempfile.mkdtemp()
    saved = indexer.SentenceTransformer
    try:
        col = chromadb.PersistentClient(path=tmp).get_or_create_collection(
            name="nyaya_children", metadata={"hnsw:space": "cosine"})
        col.upsert(ids=["old1", "old2", "old3"], embeddings=[[0.03125] * 1024] * 3,
                   documents=["a", "b", "c"], metadatas=[{"doc": "x"}] * 3)

        indexer.SentenceTransformer = _NoBgeEmbedder
        raised = False
        try:
            indexer.embed_and_index(children, db_dir=tmp)
        except OSError:
            raised = True
        check(raised, "by default the write fails when BGE-M3 cannot load")

        kept = chromadb.PersistentClient(path=tmp).get_collection("nyaya_children")
        dim = len(kept.get(limit=1, include=["embeddings"])["embeddings"][0])
        check(kept.count() == 3 and dim == 1024, "the working 1024-dim index is untouched")

        manifest = indexer.embed_and_index(children, db_dir=tmp, strict_model=False)
        check(manifest["model"].endswith("all-MiniLM-L6-v2"),
              "the MiniLM fallback still runs when a caller opts in with strict_model=False")
    finally:
        indexer.SentenceTransformer = saved
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# 7. Dense score is a similarity; the raw distance is kept beside it
# ---------------------------------------------------------------------------

class _FakeCollection:
    def __init__(self):
        self.kwargs = None

    def query(self, **kwargs):
        self.kwargs = kwargs
        meta = {"doc": "d", "in_force": True, "legal_status": "ratified", "page": 3,
                "est_tokens": 9, "retrievable": True, "topic_tags": ""}
        return {"ids": [["c1", "c2"]], "distances": [[0.25, 0.4]],
                "metadatas": [[meta, {"doc": "d"}]], "documents": [["one", "two"]]}


def test_dense_score_is_similarity():
    print("dense search")
    fake = _FakeCollection()
    saved = (registry.chroma_collection, registry.bge_m3_embedding_function)
    registry.chroma_collection = lambda: fake
    registry.bge_m3_embedding_function = lambda: (lambda texts: [[0.0] * 4 for _ in texts])
    try:
        hits = registry.dense_search("q", filter_params={"in_force": True, "legal_status_not": "superseded"}, k=2)
    finally:
        registry.chroma_collection, registry.bge_m3_embedding_function = saved
    check(abs(hits[0]["score"] - 0.75) < 1e-9 and hits[0]["distance"] == 0.25,
          "score = 1 - Chroma distance, and the distance is kept")
    check(fake.kwargs["where"] == {"$and": [{"in_force": True}, {"legal_status": {"$ne": "superseded"}}]},
          "the default filter reaches Chroma as a where clause")


# ---------------------------------------------------------------------------
# 8. Voice: an empty answer asks the caller to repeat, it does not crash
# ---------------------------------------------------------------------------

def test_voice_empty_answer_is_not_fatal():
    print("voice turn")
    from voice import pipeline

    def asr(model, body, timeout):
        return {"candidates": [{"content": {"parts": [{"text": "কত বেতন"}]}}]}

    def tts(model, body, timeout):
        pcm = base64.b64encode(b"\x00\x00\x00\x00").decode("ascii")
        return {"candidates": [{"content": {"parts": [{"inlineData": {
            "data": pcm, "mimeType": "audio/L16;rate=24000"}}]}}]}

    out = pipeline.run_turn(b"RIFF0000WAVE", "audio/wav", lambda q: "   ", asr_call=asr, tts_call=tts)
    check(out["status"] == "empty_answer" and out["reply"] == pipeline.REPEAT_PROMPT_BN,
          "an empty answer is replaced by the repeat prompt")
    check(out["wav"][:4] == b"RIFF", "the repeat prompt is still spoken as WAV")


# ---------------------------------------------------------------------------
# 9. The judge refuses to be the generator
# ---------------------------------------------------------------------------

def test_judge_refuses_generator_model():
    print("judge guard")
    sys.path.insert(0, EVAL_DIR)
    import judge
    from generation.cli import GEN_MODEL

    code = None
    try:
        judge.main(["--model", GEN_MODEL])
    except SystemExit as exc:
        code = exc.code
    check(code == 2, "judge exits before any request when --model is the generator model")


def main():
    test_stage1_flags_are_strict()
    test_cached_flags_are_strict()
    test_default_expansion_model_matches_cache()
    test_stage2_uses_injected_registry_and_records_drops()
    test_stage3_empty_input_is_recorded()
    test_stage5b_missing_vectors_is_consistent()
    test_index_write_keeps_bge_index_by_default()
    test_dense_score_is_similarity()
    test_voice_empty_answer_is_not_fatal()
    test_judge_refuses_generator_model()
    print("\nALL PASS")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print("FAIL:", exc)
        sys.exit(1)
