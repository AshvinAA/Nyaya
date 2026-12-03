"""
Precompute Stage 1 expansions for the gold set and write the expansion cache.

    python -m retrieval.precompute_expansions                 # both languages, needs GEMINI_API_KEY
    python -m retrieval.precompute_expansions --langs bn      # Bangla only
    python -m retrieval.precompute_expansions --out PATH

Why this exists: Stage 1 calls a hosted model. The Kaggle retrieval run should not need
a model key, so the expansions are computed here, once, and saved to
eval/expansion_cache.json. The retrieval run reads that file (see retrieval/config.py,
EXPAND_CACHE_PATH) and records expansion_source="cache" in every trace.

Rules:
  - Expansions are computed with the live model (use_cache=False), never copied from an
    older cache.
  - A query whose live expansion fell back (model error, no output, malformed JSON) is NOT
    cached. It is listed and the command exits 1, so the cache only holds real expansions.
  - The cache stores the expansion fingerprint (prompt + model). A later prompt or model
    change makes the cache stale, and the retrieval run then falls back to live calls
    with a warning.
"""

import argparse
import datetime
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from retrieval import config as cfg  # noqa: E402
from retrieval import stage1_expand as s1  # noqa: E402
from retrieval import trace as trace_mod  # noqa: E402

GOLD_PATH = os.path.join(ROOT, "eval", "test_queries.json")
DEFAULT_OUT = os.path.join(ROOT, "eval", "expansion_cache.json")


def gold_queries(path: str, langs: List[str]) -> List[Tuple[str, str]]:
    """(query_id-lang, query text) for each gold row and language."""
    with open(path, encoding="utf-8") as fh:
        rows = json.load(fh)
    out = []
    for row in rows:
        if "bn" in langs:
            out.append(("%s-bn" % row["query_id"], row["query_bangla"]))
        if "en" in langs:
            out.append(("%s-en" % row["query_id"], row["query_english"]))
    return out


def build_cache(
    queries: List[Tuple[str, str]],
    model: Optional[Any] = None,
) -> Tuple[Dict[str, Any], Dict[str, List[str]]]:
    """Run the live expansion for each query. Returns (cache document, failures).

    failures maps query id -> list of fallback reasons; those queries are left out of
    the cache.
    """
    entries: Dict[str, Dict[str, Any]] = {}
    failures: Dict[str, List[str]] = {}
    for qid, text in queries:
        t = trace_mod.Trace(query_id=qid, original=text)
        envelope = s1.expand_query(text, t, model=model, use_cache=False)
        reasons = [f.get("reason", "?") for f in getattr(t, "_fallbacks", [])]
        if reasons:
            failures[qid] = reasons
            continue
        entries[text] = {
            "query_id": qid,
            "variants": list(envelope["variants"]),
            "multi_aspect": bool(envelope["multi_aspect"]),
            "historical": bool(envelope["historical"]),
        }
    document = {
        "fingerprint": s1.expansion_fingerprint(),
        "provider": cfg.EXPAND_PROVIDER,
        "model": cfg.EXPAND_MODEL,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "n_entries": len(entries),
        "entries": entries,
    }
    return document, failures


def _load_existing(path: str) -> Optional[Dict[str, Any]]:
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def pending_queries(queries: List[Tuple[str, str]], existing: Optional[Dict[str, Any]]) -> List[Tuple[str, str]]:
    """Queries that still need a live expansion. A cached entry is kept only when it was made
    under the CURRENT fingerprint; anything else is recomputed. Spending quota again on an
    expansion that is already cached would waste the daily cap."""
    if not existing or existing.get("fingerprint") != s1.expansion_fingerprint():
        return list(queries)
    have = existing.get("entries") or {}
    return [(qid, text) for qid, text in queries if text not in have]


def merge_documents(existing: Optional[Dict[str, Any]], new: Dict[str, Any]) -> Dict[str, Any]:
    """Merge new expansions into an existing cache.

    Entries are merged only when both documents carry the same fingerprint (same prompt,
    provider, and model). A different fingerprint means the old entries are unusable, so
    the new document replaces the file.
    """
    if not existing or existing.get("fingerprint") != new["fingerprint"]:
        return new
    entries = dict(existing.get("entries") or {})
    entries.update(new["entries"])
    merged = dict(new)
    merged["entries"] = entries
    merged["n_entries"] = len(entries)
    return merged


def save_cache(path: str, new: Dict[str, Any]) -> str:
    """Write the cache. Never replaces a file with an empty result.

    Returns a one-line message describing what happened.
    """
    if new["n_entries"] == 0:
        return "no new expansions produced; existing cache left unchanged: %s" % path
    existing = _load_existing(path) if os.path.exists(path) else None
    document = merge_documents(existing, new)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(document, fh, ensure_ascii=False, indent=1)
    return "wrote %s (%d entries in file)" % (path, document["n_entries"])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--queries", default=GOLD_PATH, help="JSON list of gold rows")
    parser.add_argument("--langs", default="bn,en", help="comma list: bn, en (default both)")
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--recompute", action="store_true",
                        help="recompute every query, even those already cached (spends quota)")
    args = parser.parse_args(argv)

    langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    queries = gold_queries(args.queries, langs)
    existing = None if args.recompute else _load_existing(args.out)
    pending = pending_queries(queries, existing)
    kept = len(queries) - len(pending)
    if kept:
        print("%d expansion(s) already cached under the current fingerprint; computing %d" % (kept, len(pending)))
    document, failures = build_cache(pending)

    message = save_cache(args.out, document)
    print("%s (%d of %d requested expansions succeeded; %s, %s)" % (
        message, document["n_entries"], len(pending), document["provider"], document["model"]))
    for qid in sorted(failures):
        print("  NOT CACHED %s: %s" % (qid, ", ".join(failures[qid])))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
