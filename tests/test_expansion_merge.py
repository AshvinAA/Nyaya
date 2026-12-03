"""
Nyaya - regression tests :: expansion cache writes (merge and no-overwrite)

WHY THIS FILE EXISTS
--------------------
A precompute run that gets rate-limited produces few or no expansions. It must never
replace a good cache with an empty one, and it must keep the entries it already has
when the new run is under the same prompt and model. A real run lost five cached
expansions to exactly this mistake.

HOW TO RUN (repo root)
    python tests/test_expansion_merge.py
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

from retrieval import precompute_expansions as pre  # noqa: E402


def check(cond, label):
    if not cond:
        raise AssertionError(label)
    print("  ok  -", label)


def doc(fingerprint, entries):
    return {
        "fingerprint": fingerprint,
        "provider": "gemini",
        "model": "m",
        "n_entries": len(entries),
        "entries": entries,
    }


def entry(v):
    return {"query_id": "q", "variants": [v], "multi_aspect": False, "historical": False}


def test_empty_result_never_overwrites(tmp):
    print("empty run does not overwrite")
    path = os.path.join(tmp, "cache.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc("fp", {"keep": entry("a")}), fh)
    before = open(path, encoding="utf-8").read()
    msg = pre.save_cache(path, doc("fp", {}))
    check(open(path, encoding="utf-8").read() == before, "an empty run leaves the file byte-identical")
    check("unchanged" in msg, "the message says the cache was left unchanged")


def test_same_fingerprint_merges(tmp):
    print("same fingerprint merges")
    path = os.path.join(tmp, "cache.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc("fp", {"old": entry("a")}), fh)
    pre.save_cache(path, doc("fp", {"new": entry("b")}))
    data = json.load(open(path, encoding="utf-8"))
    check(set(data["entries"]) == {"old", "new"}, "existing and new entries are both kept")
    check(data["n_entries"] == 2, "n_entries counts the merged file")


def test_new_entry_replaces_same_key(tmp):
    print("same key is refreshed")
    path = os.path.join(tmp, "cache.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc("fp", {"k": entry("old variant")}), fh)
    pre.save_cache(path, doc("fp", {"k": entry("new variant")}))
    data = json.load(open(path, encoding="utf-8"))
    check(data["entries"]["k"]["variants"] == ["new variant"], "a re-run replaces that query's entry")


def test_different_fingerprint_replaces(tmp):
    print("different fingerprint replaces")
    path = os.path.join(tmp, "cache.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc("old-model", {"old": entry("a")}), fh)
    pre.save_cache(path, doc("new-model", {"new": entry("b")}))
    data = json.load(open(path, encoding="utf-8"))
    check(data["fingerprint"] == "new-model" and set(data["entries"]) == {"new"},
          "entries from another model are not mixed in")


def test_missing_file_is_created(tmp):
    print("no existing file")
    path = os.path.join(tmp, "sub", "cache.json")
    pre.save_cache(path, doc("fp", {"k": entry("a")}))
    check(os.path.exists(path), "the cache file is created, including its folder")


def test_corrupt_existing_file_is_replaced(tmp):
    print("corrupt existing file")
    path = os.path.join(tmp, "cache.json")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("{broken")
    pre.save_cache(path, doc("fp", {"k": entry("a")}))
    data = json.load(open(path, encoding="utf-8"))
    check(set(data["entries"]) == {"k"}, "a corrupt file is replaced by the new valid cache")


def test_pending_only_missing_queries(tmp):
    print("incremental: only queries missing from the current-fingerprint cache are pending")
    current = pre.s1.expansion_fingerprint()
    existing = doc(current, {"have this": entry("a")})
    queries = [("q1-bn", "have this"), ("q2-bn", "missing one")]
    pending = pre.pending_queries(queries, existing)
    check(pending == [("q2-bn", "missing one")], "a cached query is not recomputed (no quota spent)")
    check(pre.pending_queries(queries, None) == queries, "no cache means everything is pending")
    stale = doc("old-fingerprint", {"have this": entry("a")})
    check(pre.pending_queries(queries, stale) == queries, "a stale cache means everything is pending")


def main():
    tmp = tempfile.mkdtemp(prefix="nyaya_merge_")
    try:
        test_empty_result_never_overwrites(tmp)
        test_same_fingerprint_merges(tmp)
        test_new_entry_replaces_same_key(tmp)
        test_different_fingerprint_replaces(tmp)
        test_missing_file_is_created(tmp)
        test_corrupt_existing_file_is_replaced(tmp)
        test_pending_only_missing_queries(tmp)
        print("\nALL PASS")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print("FAIL:", exc)
        sys.exit(1)
