"""
============================================================================
 Nyaya - retrieval evaluation :: metrics
============================================================================
 WHAT THIS FILE IS ABOUT
 -----------------------
 Scores the retrieval pipeline's per-query traces. Two kinds of check:

   1. FILTER-CORRECTNESS checks (no gold labels needed). These are the
      "must never happen" rules of RETRIEVAL_PIPELINE.md:
        - in default mode, no superseded or not-in-force chunk may appear in
          any Stage 2 hit list or in the final context set;
        - optionally, the metadata the trace recorded must match what the
          live index says for that chunk_id (catches a stale trace or a
          rebuilt index).
      These run NOW on existing traces, with no model loaded.

   2. GOLD checks (need eval/test_queries.json). Per query:
        - did the gold source document / gold section reach each stage
          (Stage 2 candidates, Stage 3 fused pool, Stage 5 top-k, final set)?
        - do the Stage 1 flags (multi_aspect, historical) match the gold set?
        - does a dual-layer query produce a labelled base/overlay pair?
        - does Stage 5b (MMR) run only on multi-aspect queries?

 NOT COMPUTED HERE (needs generation, which does not exist yet): number /
 entity preservation, answer faithfulness, RAGAS generation metrics.

 HOW TO RUN (repo root)
     python eval/metrics.py                      # filter checks, every trace in retrieval_traces/
     python eval/metrics.py --index              # + cross-check metadata against Chroma
     python eval/metrics.py --gold               # + gold checks for traces whose id is a gold id
 Only the --index option imports retrieval.registry (Chroma, no model load).
============================================================================
"""

import argparse
import glob
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(EVAL_DIR))  # so `retrieval` and `ingestion` import from any cwd
GOLD_PATH = os.path.join(EVAL_DIR, "test_queries.json")
TRACE_DIR = os.path.join(os.path.dirname(EVAL_DIR), "retrieval_traces")

# Metadata fields the trace records for each hit. The index cross-check compares
# these against Chroma; a mismatch means the trace and the index disagree.
CHECKED_FIELDS = ("doc", "in_force", "legal_status", "text_layer", "section_number")


# ---------------------------------------------------------------------------
# Gold set
# ---------------------------------------------------------------------------

def load_gold(path: str = GOLD_PATH) -> List[Dict[str, Any]]:
    """Load the gold queries. The *_expected flags are stored as the strings
    "True"/"False"; convert them to real booleans."""
    with open(path, encoding="utf-8") as fh:
        rows = json.load(fh)
    for row in rows:
        for key in ("multi_aspect_expected", "historical_expected", "dual_layer_expected"):
            row[key] = str(row.get(key, "")).strip().lower() == "true"
    return rows


def gold_section(row: Dict[str, Any]) -> Optional[str]:
    """The gold section number when it is a single number (e.g. "26").
    Multi-part gold entries ("108 + wage gazette table", "45 (overlay s.15); ...")
    return None and are not scored at section level."""
    value = str(row.get("gold_section_number") or "").strip()
    return value if re.fullmatch(r"\d+", value) else None


# ---------------------------------------------------------------------------
# Trace accessors
# ---------------------------------------------------------------------------

def _stage2_items(trace: Dict[str, Any]) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for variant_list in trace.get("stages", {}).get("2", {}).get("variants", []):
        items.extend(variant_list)
    return items


def _final_items(trace: Dict[str, Any]) -> List[Dict[str, Any]]:
    return list(trace.get("final_context_set", []))


def filter_mode(trace: Dict[str, Any]) -> str:
    """'default' or 'historical', as Stage 2 recorded it."""
    return trace.get("stages", {}).get("2", {}).get("filter_applied", "unknown")


def _metadata_map(trace: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """chunk_id -> metadata, taken from every item that carries metadata."""
    out: Dict[str, Dict[str, Any]] = {}
    for item in _stage2_items(trace) + _final_items(trace):
        if item.get("chunk_id") and item.get("metadata"):
            out[item["chunk_id"]] = item["metadata"]
    return out


def candidates_at(trace: Dict[str, Any], stage: str) -> List[str]:
    """Chunk ids alive at a pipeline point: '2' (all Stage 2 hits),
    '3' (fused pool), '5' (Stage 5 top-k), 'final' (final context set)."""
    stages = trace.get("stages", {})
    if stage == "2":
        return [item["chunk_id"] for item in _stage2_items(trace)]
    if stage == "3":
        return [item["chunk_id"] for item in stages.get("3", {}).get("fused_pool", [])]
    if stage == "5":
        return [item["chunk_id"] for item in stages.get("5", {}).get("final_topk", [])]
    if stage == "final":
        return [item["chunk_id"] for item in _final_items(trace)]
    raise ValueError("unknown stage %r" % stage)


# ---------------------------------------------------------------------------
# 1. Filter-correctness checks (no gold needed)
# ---------------------------------------------------------------------------

def filter_violations(trace: Dict[str, Any]) -> List[Dict[str, Any]]:
    """In default mode, every Stage 2 hit and every final item must be in force
    and not superseded. Historical mode swaps the filter on purpose, so there is
    nothing to assert and this returns []. A document the question named (Stage 2 records
    it in named_source_docs) is let in on purpose, unless it is superseded law."""
    if filter_mode(trace) != "default":
        return []
    named = set(trace.get("stages", {}).get("2", {}).get("named_source_docs") or [])
    violations = []
    for where, items in (("stage2", _stage2_items(trace)), ("final", _final_items(trace))):
        for item in items:
            meta = item.get("metadata") or {}
            hidden = meta.get("in_force") is not True and meta.get("doc") not in named
            if hidden or meta.get("legal_status") == "superseded":
                violations.append({
                    "where": where,
                    "chunk_id": item.get("chunk_id"),
                    "in_force": meta.get("in_force"),
                    "legal_status": meta.get("legal_status"),
                })
    return violations


def index_violations(trace: Dict[str, Any], live_lookup=None) -> List[Dict[str, Any]]:
    """Compare each traced chunk's metadata with the live Chroma index.
    `live_lookup` maps a list of chunk ids to {chunk_id: metadata or None};
    it defaults to retrieval.registry.chunk_metadata_batch (imported lazily)."""
    if live_lookup is None:
        from retrieval.registry import chunk_metadata_batch as live_lookup  # lazy: needs Chroma only
    traced = _metadata_map(trace)
    if not traced:
        return []
    live = live_lookup(sorted(traced))
    violations = []
    for chunk_id, meta in traced.items():
        current = live.get(chunk_id)
        if current is None:
            violations.append({"chunk_id": chunk_id, "problem": "missing_in_index"})
            continue
        for field in CHECKED_FIELDS:
            if meta.get(field) != current.get(field):
                violations.append({
                    "chunk_id": chunk_id,
                    "problem": "field_mismatch",
                    "field": field,
                    "trace": meta.get(field),
                    "index": current.get(field),
                })
    return violations


# ---------------------------------------------------------------------------
# 2. Gold checks
# ---------------------------------------------------------------------------

def gold_hit_at(trace: Dict[str, Any], row: Dict[str, Any], stage: str) -> Dict[str, Optional[bool]]:
    """Did the gold source document / section appear at this pipeline point?
    section is None when the gold entry is not a single section number."""
    meta_by_id = _metadata_map(trace)
    doc = row.get("gold_source_doc")
    section = gold_section(row)
    doc_hit = False
    section_hit = False if section is not None else None
    for chunk_id in candidates_at(trace, stage):
        meta = meta_by_id.get(chunk_id) or {}
        if meta.get("doc") != doc:
            continue
        doc_hit = True
        if section is not None and str(meta.get("section_number")) == section:
            section_hit = True
    return {"doc": doc_hit, "section": section_hit}


def flag_checks(trace: Dict[str, Any], row: Dict[str, Any]) -> Dict[str, bool]:
    flags = trace.get("flags", {})
    return {
        "multi_aspect": bool(flags.get("multi_aspect")) == row["multi_aspect_expected"],
        "historical": bool(flags.get("historical")) == row["historical_expected"],
    }


def mmr_rule_ok(trace: Dict[str, Any]) -> bool:
    """Stage 5b must run exactly when Stage 1 flagged multi_aspect."""
    mmr_applied = bool(trace.get("stages", {}).get("5b", {}).get("mmr_applied"))
    return mmr_applied == bool(trace.get("flags", {}).get("multi_aspect"))


# Base-section numbers named in gold_section_number, e.g. "45 (overlay s.15); also
# 27(4)/s.13, 19/s.11": the base section is the number before "(overlay" or before "/s.".
_GOLD_BASE_RE = re.compile(r"(\d+[A-Za-z]?)(?:\([^)]*\))?\s*(?:\(overlay|/\s*s\.)")


def gold_base_sections(row: Dict[str, Any]) -> List[str]:
    return [m.group(1).upper() for m in _GOLD_BASE_RE.finditer(str(row.get("gold_section_number") or ""))]


def dual_layer_check(trace: Dict[str, Any], row: Dict[str, Any]) -> Dict[str, Any]:
    """Expected dual-layer queries must yield a labelled base/overlay pair whose two sides
    are both in the final set, AND that pair must be the gold primary base section (the first
    base section named in gold_section_number). Any labelled pair is not enough: an earlier
    version passed q0007 on base s.1, which the gold set does not ask for."""
    pairs = trace.get("stages", {}).get("7", {}).get("dual_layer_pairs", [])
    final_ids = set(candidates_at(trace, "final"))
    labelled = all(
        p.get("base_label") and p.get("overlay_label")
        and p.get("base_chunk_id") in final_ids and p.get("overlay_chunk_id") in final_ids
        for p in pairs
    )
    gold_bases = gold_base_sections(row)
    pair_bases = [str(p.get("section_number") or "").upper() for p in pairs]
    primary = gold_bases[0] if gold_bases else None
    primary_found = (primary in pair_bases) if primary else None
    if row["dual_layer_expected"]:
        ok = bool(pairs) and labelled and (primary_found is not False)
    else:
        ok = True  # an unexpected pair is recorded, not failed
    return {
        "expected": row["dual_layer_expected"],
        "pairs": len(pairs),
        "pair_base_sections": pair_bases,
        "gold_primary_base": primary,
        "primary_pair_found": primary_found,
        "ok": ok,
    }


def fallbacks(trace: Dict[str, Any]) -> List[str]:
    return sorted({f.get("stage", "?") for f in trace.get("overall_fallbacks", [])})


def evaluate_query(trace: Dict[str, Any], row: Dict[str, Any]) -> Dict[str, Any]:
    """Every gold and filter check for one query, as one flat record."""
    flags = flag_checks(trace, row)
    return {
        "query_id": row["query_id"],
        "category": row.get("category"),
        "filter_mode": filter_mode(trace),
        "filter_violations": len(filter_violations(trace)),
        "gold_doc_hit": {s: gold_hit_at(trace, row, s)["doc"] for s in ("2", "3", "5", "final")},
        "gold_section_hit": {s: gold_hit_at(trace, row, s)["section"] for s in ("2", "3", "5", "final")},
        "flags_ok": all(flags.values()),
        "flags": flags,
        "mmr_rule_ok": mmr_rule_ok(trace),
        "dual_layer": dual_layer_check(trace, row),
        "fallbacks": fallbacks(trace),
    }


def summarize(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-query records: hit rates at each stage (section rates only
    over queries that have a section-level gold label), plus violation counts."""
    def rate(hits: List[Optional[bool]]) -> Optional[float]:
        scored = [h for h in hits if h is not None]
        return round(sum(scored) / len(scored), 3) if scored else None

    summary: Dict[str, Any] = {"n_queries": len(records)}
    for stage in ("2", "3", "5", "final"):
        summary["doc_hit_" + stage] = rate([r["gold_doc_hit"][stage] for r in records])
        summary["section_hit_" + stage] = rate([r["gold_section_hit"][stage] for r in records])
    summary["filter_violations"] = sum(r["filter_violations"] for r in records)
    summary["flag_mismatches"] = sum(1 for r in records if not r["flags_ok"])
    summary["mmr_rule_failures"] = sum(1 for r in records if not r["mmr_rule_ok"])
    summary["dual_layer_failures"] = sum(1 for r in records if not r["dual_layer"]["ok"])
    summary["queries_with_fallbacks"] = sum(1 for r in records if r["fallbacks"])
    return summary


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def _load_trace(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Score retrieval traces (filter checks, optional gold checks).")
    parser.add_argument("--traces-dir", default=TRACE_DIR)
    parser.add_argument("--index", action="store_true", help="also cross-check metadata against Chroma")
    parser.add_argument("--gold", action="store_true", help="also run gold checks on traces with a gold id")
    args = parser.parse_args(argv)

    paths = sorted(glob.glob(os.path.join(args.traces_dir, "*.json")))
    if not paths:
        print("no traces found in", args.traces_dir)
        return 1

    gold_by_id = {row["query_id"]: row for row in load_gold()} if args.gold else {}
    bad = 0
    print("%-28s %-10s %6s %10s %s" % ("trace", "mode", "hits", "violations", "index"))
    for path in paths:
        trace = _load_trace(path)
        trace_id = os.path.splitext(os.path.basename(path))[0]
        violations = filter_violations(trace)
        index_note = "-"
        if args.index:
            problems = index_violations(trace)
            index_note = "ok" if not problems else "%d problem(s)" % len(problems)
            bad += len(problems)
        bad += len(violations)
        if trace.get("error"):
            print("    RETRIEVAL FAILED", trace["error"])
            bad += 1
        n_hits = len(_stage2_items(trace))
        print("%-28s %-10s %6d %10d %s" % (trace_id, filter_mode(trace), n_hits, len(violations), index_note))
        for v in violations[:5]:
            print("    VIOLATION", v)

        # The "__qid" suffix lets ablation traces (abl_<config>__<qid>) match the gold set.
        qid = trace_id.split("__")[-1]
        if args.gold and qid in gold_by_id:
            rec = evaluate_query(trace, gold_by_id[qid])
            print("    gold: doc_hit=%s section_hit=%s flags_ok=%s mmr_rule_ok=%s dual_layer_ok=%s fallbacks=%s" % (
                rec["gold_doc_hit"], rec["gold_section_hit"], rec["flags_ok"],
                rec["mmr_rule_ok"], rec["dual_layer"]["ok"], rec["fallbacks"]))

    print("-" * 60)
    print("filter/index violations:", bad)
    return 0 if bad == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
