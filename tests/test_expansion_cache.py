"""
Nyaya - regression tests :: Stage 1 expansion cache

WHY THIS FILE EXISTS
--------------------
The Kaggle retrieval run must not need a model key, so Stage 1 reads precomputed
expansions from eval/expansion_cache.json. These tests check the rules that make that
safe: a hit is used and recorded as a cache hit; a miss, a stale cache, an unreadable
cache, or a disabled cache all run the live model; a failed live expansion is never
written into the cache.

These use a fake model and a temporary cache file, so they run without the network.

HOW TO RUN (repo root)
    python tests/test_expansion_cache.py
Exits 0 on pass, 1 on failure.
"""

import json
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from retrieval import config as cfg  # noqa: E402
from retrieval import precompute_expansions as pre  # noqa: E402
from retrieval import stage1_expand as s1  # noqa: E402
from retrieval import trace as trace_mod  # noqa: E402


class Reply:
    def __init__(self, content):
        self.content = content


class FakeLLM:
    """Returns a fixed JSON envelope and counts calls."""

    def __init__(self, variants=("variant one", "variant two"), multi_aspect=False, historical=False):
        self.calls = 0
        self.payload = json.dumps({
            "original": "x",
            "variants": list(variants),
            "multi_aspect": multi_aspect,
            "historical": historical,
        })

    def invoke(self, messages):
        self.calls += 1
        return Reply(self.payload)


class BrokenLLM:
    """Raises on every call, like a 503 with no retry left."""

    def __init__(self):
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        raise RuntimeError("Gemini HTTP 503: overloaded")


class NeverLLM:
    """Fails the test if it is called: a cache hit must not reach the model."""

    def invoke(self, messages):
        raise AssertionError("the live model was called on a cache hit")


def check(cond, label):
    if not cond:
        raise AssertionError(label)
    print("  ok  -", label)


def write_cache(path, queries, model_variants=("variant one", "variant two"), fingerprint=None):
    """Build a cache with a fake model and write it, as precompute does."""
    doc, failures = pre.build_cache(queries, model=FakeLLM(variants=model_variants))
    assert not failures, failures
    if fingerprint is not None:
        doc["fingerprint"] = fingerprint
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False)
    return doc


def test_hit_uses_cache_and_records_source(tmp):
    print("cache hit")
    path = os.path.join(tmp, "cache.json")
    cfg.EXPAND_CACHE_PATH = path
    write_cache(path, [("q0001-bn", "ন্যূনতম মজুরী কত?")], model_variants=("min wage rate", "wage floor"))

    t = trace_mod.Trace(query_id="q0001-bn", original="ন্যূনতম মজুরী কত?")
    env = s1.expand_query("ন্যূনতম মজুরী কত?", t, model=NeverLLM())
    check(env["variants"] == ["min wage rate", "wage floor"], "variants come from the cache")
    check(t._fallbacks == [], "a cache hit records no fallback")
    finished = t.finalize([], {})
    check(finished["expansion_source"] == "cache", "trace says the expansion came from the cache")
    check(finished["variants"] == ["min wage rate", "wage floor"], "trace variants match the envelope")


def test_live_source_when_no_cache(tmp):
    print("live expansion (no cache)")
    cfg.EXPAND_CACHE_PATH = os.path.join(tmp, "missing.json")
    llm = FakeLLM(variants=("a", "b"))
    t = trace_mod.Trace(query_id="q", original="hello")
    s1.expand_query("hello", t, model=llm)
    check(llm.calls == 1, "a missing cache file runs the live model")
    check(t.finalize([], {})["expansion_source"] == "live", "trace says live")


def test_miss_for_unknown_query(tmp):
    print("cache miss")
    path = os.path.join(tmp, "cache.json")
    cfg.EXPAND_CACHE_PATH = path
    write_cache(path, [("q0001-bn", "one query")])
    llm = FakeLLM()
    t = trace_mod.Trace(query_id="q", original="another query")
    s1.expand_query("another query", t, model=llm)
    check(llm.calls == 1, "a query not in the cache runs the live model")


def test_stale_fingerprint_is_ignored(tmp):
    print("stale cache")
    path = os.path.join(tmp, "cache.json")
    cfg.EXPAND_CACHE_PATH = path
    write_cache(path, [("q0001-bn", "one query")], fingerprint="not-the-current-prompt")
    llm = FakeLLM()
    t = trace_mod.Trace(query_id="q", original="one query")
    s1.expand_query("one query", t, model=llm)
    check(llm.calls == 1, "a cache built under another prompt or model is ignored")
    check(t.finalize([], {})["expansion_source"] == "live", "trace says live after a stale cache")


def test_unreadable_cache_is_not_fatal(tmp):
    print("unreadable cache")
    path = os.path.join(tmp, "cache.json")
    cfg.EXPAND_CACHE_PATH = path
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("{not json")
    llm = FakeLLM()
    t = trace_mod.Trace(query_id="q", original="one query")
    s1.expand_query("one query", t, model=llm)
    check(llm.calls == 1, "a corrupt cache file runs the live model instead of crashing")


def test_disabled_cache(tmp):
    print("cache disabled")
    path = os.path.join(tmp, "cache.json")
    write_cache(path, [("q0001-bn", "one query")])
    cfg.EXPAND_CACHE_PATH = None
    llm = FakeLLM()
    t = trace_mod.Trace(query_id="q", original="one query")
    s1.expand_query("one query", t, model=llm)
    check(llm.calls == 1, "with the cache disabled the live model runs even if a file exists")


def test_use_cache_false_bypasses(tmp):
    print("use_cache=False")
    path = os.path.join(tmp, "cache.json")
    cfg.EXPAND_CACHE_PATH = path
    write_cache(path, [("q0001-bn", "one query")])
    llm = FakeLLM()
    t = trace_mod.Trace(query_id="q", original="one query")
    s1.expand_query("one query", t, model=llm, use_cache=False)
    check(llm.calls == 1, "precompute's use_cache=False always goes to the model")


def test_failed_expansion_is_not_cached(tmp):
    print("failed expansions are never cached")
    doc, failures = pre.build_cache([("q0001-bn", "one query"), ("q0002-bn", "two query")],
                                    model=BrokenLLM())
    check(doc["n_entries"] == 0 and doc["entries"] == {}, "no entry is written for a failed expansion")
    check(set(failures) == {"q0001-bn", "q0002-bn"}, "both failures are reported by query id")
    check(any("llm_unavailable" in r for r in failures["q0001-bn"]), "the failure reason is kept")


def test_fingerprint_tracks_model(tmp):
    print("fingerprint")
    before = s1.expansion_fingerprint()
    original_model = cfg.EXPAND_MODEL
    try:
        cfg.EXPAND_MODEL = "some-other-model"
        check(s1.expansion_fingerprint() != before, "a different model gives a different fingerprint")
    finally:
        cfg.EXPAND_MODEL = original_model
    check(s1.expansion_fingerprint() == before, "the fingerprint is stable for the same model and prompt")


def test_gold_queries_and_languages(tmp):
    print("gold query selection")
    gold = os.path.join(ROOT, "eval", "test_queries.json")
    both = pre.gold_queries(gold, ["bn", "en"])
    check(len(both) == 16, "8 gold queries x 2 languages = 16 expansions")
    bn_only = pre.gold_queries(gold, ["bn"])
    check(len(bn_only) == 8 and all(q.endswith("-bn") for q, _ in bn_only), "bn-only selects 8 Bangla items")


def main():
    tmp = tempfile.mkdtemp(prefix="nyaya_expcache_")
    saved = cfg.EXPAND_CACHE_PATH
    try:
        test_hit_uses_cache_and_records_source(tmp)
        test_live_source_when_no_cache(tmp)
        test_miss_for_unknown_query(tmp)
        test_stale_fingerprint_is_ignored(tmp)
        test_unreadable_cache_is_not_fatal(tmp)
        test_disabled_cache(tmp)
        test_use_cache_false_bypasses(tmp)
        test_failed_expansion_is_not_cached(tmp)
        test_fingerprint_tracks_model(tmp)
        test_gold_queries_and_languages(tmp)
        print("\nALL PASS")
    finally:
        cfg.EXPAND_CACHE_PATH = saved
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print("FAIL:", exc)
        sys.exit(1)
