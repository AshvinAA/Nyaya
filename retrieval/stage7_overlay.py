"""
============================================================================
 Nyaya - Retrieval Pipeline :: Stage 7 - Overlay vs. base resolution
============================================================================
 WHAT THIS FILE IS ABOUT
 -----------------------
 Implements the ingestion doc's Stage 0 layering rule at the point where the
 context set is finalized:

   "overlay supersedes base, but both are surfaced with labels — never silently
    pick one"

 If the resolved context set (from Stage 6) includes both:
   - a base-text provision (text_layer = consolidated_base), AND
   - an overlay provision (text_layer = amendment_overlay, e.g. the 2026
     Amendment Act)
 covering the SAME topic / same section_number:

   - DO NOT discard either. The reranker may order them; this stage may NOT drop
     one.
   - Tag both explicitly for the generation prompt. The label pair follows
     the overlay's legal_status (config.overlay_label_pair):
       ratified overlay (the 2026 Amendment Act):
         - "[current text — enacted amendment]"        for the overlay
         - "[earlier text — amended by a later Act]"   for the base
       pending overlay (an unratified ordinance):
         - "[current text — ratification pending]"     for the overlay
         - "[settled law since 2018]"                  for the base
   - This lets generation produce something like:
       "under the 2026 amendment, X — this replaces the previous rule that
        said Y"
     rather than silently picking one version and stating it as uncontested fact.

   - Record the pair in the trace (dual_layer: true, with both chunk ids) so
     evaluation can measure conflict-handling DIRECTLY instead of inferring it
     from answers.

 Used by: orchestrator.py (Stage 7 of the retrieve() flow, the LAST stage before
          the final context set is handed to generation).

 Objective of this file: take the resolved context set from Stage 6, detect
 base+overlay pairs covering the same provision, label both explicitly, record
 dual_layer pairs in the trace, and NEVER drop one. The final labeled context set
 is what generation receives.
============================================================================
"""

# ---------------------------------------------------------------------------
# Stage 7 contract
# ---------------------------------------------------------------------------
# resolve_overlay(resolved_context, trace) -> final_context_set
#   resolved_context : the Stage 6 resolved context set
#                      [{child_id, parent_id, parent_kind, parent_text_or_json_ref,
#                        truncation_label|null, label}, ...]
#   trace            : the in-progress trace (records dual_layer pairs and
#                      labels_applied)
#   returns          : final_context_set = [{chunk_id, label, parent_id,
#                      parent_kind, text_or_json_preview, ...}, ...]
#                      — the FINAL labeled context set handed to generation
#
# This is the LAST retrieval stage. After this, the context set is complete,
# labeled, parent-resolved, deduplicated, reranked, and (if applicable) MMR-
# diversified — ready for the generation stage (built much later) to reason over
# and produce an answer in Bangla or English.

# ---------------------------------------------------------------------------
# Base+overlay pair detection
# ---------------------------------------------------------------------------
# For each pair of entries in the resolved context set:
#   - if one has text_layer = consolidated_base and the other has
#     text_layer = amendment_overlay, AND they cover the same provision
#     (same section_number, or same topic in the overlapping-coverage sense the
#     ingestion metadata already encodes), then:
#       -> this is a dual_layer pair
#       -> record it in the trace: dual_layer_pairs.append({
#            base_chunk_id, overlay_chunk_id, base_label, overlay_label })
#       -> label both for the generation prompt:
#            via config.overlay_label_pair(overlay legal_status)
#       -> do NOT drop either from the final context set
#
# "Cover the same provision" is detected from the metadata the ingestion already
# attached. For a base+overlay pair that means: the overlay chunk's
# amends_section names the base chunk's section_number. An amending Act
# numbers its OWN sections (the 2026 Act's s.3 amends s.1 of the 2006 Act),
# so the overlay's section_number is never compared (registry.same_provision).
# Stage 7 doesn't re-derive any of this — it reads it from the resolved
# context entries.

# ---------------------------------------------------------------------------
# Labeling (both surfaced, never silently picked)
# ---------------------------------------------------------------------------
# The labels are the human-readable statements of the Stage 0 layering rule,
# attached to each chunk for the generation prompt:
#
#   config.overlay_label_pair(overlay_legal_status) -> (base_label, overlay_label)
#     ratified -> LABEL_BASE_AMENDED  / LABEL_OVERLAY_RATIFIED
#     pending  -> LABEL_BASE_SETTLED  / LABEL_OVERLAY_PENDING
#
# These labels are what lets generation produce a correctly-caveated answer
# (overlay supersedes base where they overlap, but both are shown, and the
# overlay's legal status is explicit) rather than silently picking one version
# and stating it as uncontested fact.
#
# Do NOT drop the base when the overlay exists, and do NOT drop the overlay when
# the base exists. Both stay in the final context set, both carry their labels.

# ---------------------------------------------------------------------------
# Trace record (so evaluation can measure conflict-handling directly)
# ---------------------------------------------------------------------------
# For each dual_layer pair, the trace records:
#   dual_layer_pairs: [{base_chunk_id, overlay_chunk_id, base_label,
#                       overlay_label}, ...]
#
# This lets the eval harness measure conflict-handling correctness on the
# base-vs-overlay test items DIRECTLY (does the final context set contain both
# labeled chunks for a dual-layer query?) instead of inferring it from the
# generated answer. The eval ablation row is "labels off -> does the answer state
# pending law as settled?"

# ---------------------------------------------------------------------------
# Open design question (carried from ingestion Stage 0 / RETRIEVAL_PIPELINE.md)
# ---------------------------------------------------------------------------
# The EXACT prompt template that turns these dual-labeled chunks into a coherent,
# correctly-caveated answer belongs to the GENERATION stage, not retrieval.
#
# Retrieval's obligation is only to keep both layers present and clearly labeled.
# It does NOT need to know how generation will phrase the conflict. That question
# is carried open here so it isn't lost between "retrieval is done" and "generation
# prompt is designed."
#
# Do NOT try to resolve the conflict here (e.g. "pick the overlay and say the base
# is superseded"). That would violate the rule this stage exists to enforce.

# ---------------------------------------------------------------------------
# What this file does NOT do
# ---------------------------------------------------------------------------
#   - It does not run search, fuse, dedup, rerank, MMR, or parent resolution —
#     that's Stages 2-6 (it receives the resolved context set).
#   - It does not interpret query intent — that's Stage 1's envelope.
#   - It does NOT drop one side of a dual_layer pair — that's the rule it exists
#     to enforce. Dropping would silently resolve a legal conflict, which is the
#     failure the whole layering design prevents.
#   - It does NOT generate an answer — that's the generation stage (built much
#     later), which receives this stage's final labeled context set.
#   - It does NOT decide the generation prompt template for dual-layer chunks —
#     that's the open design question carried to the generation stage.

# ===========================================================================
# IMPLEMENTATION (below the design contract; mirrors the contract exactly)
# ===========================================================================

import logging
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from retrieval import config as cfg
from retrieval.registry import (amends_sections_of, is_amended_act_base, same_provision,
                                section_number_of, text_layer_of)

logger = logging.getLogger("retrieval.stage7")


def complete_base_pairs(
    children: List[Dict[str, Any]],
    metadata_by_id: Dict[str, Dict[str, Any]],
    query_text: str,
    registry: Any,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Pull in the base section for each overlay child that search left unpaired.

    Runs before Stage 6. For every amendment_overlay child in the top-k, each base
    section it amends (its amends_section list) that is not already present as a
    consolidated_base child gets its best-matching base child added. Stage 7 then
    pairs and labels both sides. Nothing is removed, so the layering rule holds.

    Returns (children, metadata for the added chunks, record for the trace).
    """
    record: Dict[str, Any] = {
        "enabled": cfg.PAIR_COMPLETION_ENABLED,
        "overlays_seen": 0,
        "added": [],
        "skipped": [],
    }
    if not cfg.PAIR_COMPLETION_ENABLED:
        return children, {}, record

    present = set()
    for ch in children:
        meta = metadata_by_id.get(ch.get("chunk_id"), {}) or {}
        sn = section_number_of(meta)
        if is_amended_act_base(meta) and sn:
            present.add(sn)

    wanted: List[Tuple[str, str]] = []
    for ch in children:
        cid = ch.get("chunk_id")
        meta = metadata_by_id.get(cid, {}) or {}
        if text_layer_of(meta) != "amendment_overlay":
            continue
        record["overlays_seen"] += 1
        for sec in amends_sections_of(meta):
            if not re.fullmatch(r"\d+[A-Z]?", sec):
                record["skipped"].append({"section": sec, "via": cid, "reason": "not a base section number"})
                continue
            if sec in present or any(sec == w for w, _ in wanted):
                continue
            wanted.append((sec, cid))

    added_meta: Dict[str, Dict[str, Any]] = {}
    for sec, via in wanted[: cfg.PAIR_COMPLETION_MAX]:
        hits = registry.base_children_for_section(query_text, sec, n=1)
        if not hits:
            record["skipped"].append({"section": sec, "via": via, "reason": "no base chunk for section"})
            continue
        cid, meta = hits[0]
        children.append({"chunk_id": cid, "rerank_score": 0.0, "rank": None, "completed_for": via})
        added_meta[cid] = meta
        record["added"].append({"chunk_id": cid, "section_number": sec, "completed_for": via})
    for sec, via in wanted[cfg.PAIR_COMPLETION_MAX:]:
        record["skipped"].append({"section": sec, "via": via, "reason": "over PAIR_COMPLETION_MAX"})
    return children, added_meta, record


def complete_overlay_pairs(
    children: List[Dict[str, Any]],
    metadata_by_id: Dict[str, Dict[str, Any]],
    registry: Any,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Pull in the amending overlay for each base section retrieved without one.

    Runs after complete_base_pairs, which only walks overlay -> base. Without this
    direction, a query that retrieves base s.45 but not the 2026 Act's s.15 (which
    amends it) returns the 2006 eight-week rule with no label, and Stage 7 pairs
    nothing. Every in-force overlay chunk that amends the section is added, so a
    provision split across sub-sections is labelled in full. Nothing is removed.

    Returns (children, metadata for the added chunks, record for the trace).
    """
    record: Dict[str, Any] = {
        "enabled": cfg.OVERLAY_COMPLETION_ENABLED,
        "base_sections_seen": 0,
        "added": [],
        "no_amending_overlay": [],
        "skipped": [],
    }
    if not cfg.OVERLAY_COMPLETION_ENABLED:
        return children, {}, record

    # Base sections that an overlay already present in the set amends: nothing to add.
    covered = set()
    present_ids = set()
    for ch in children:
        cid = ch.get("chunk_id")
        present_ids.add(cid)
        meta = metadata_by_id.get(cid, {}) or {}
        if text_layer_of(meta) == "amendment_overlay":
            covered.update(amends_sections_of(meta))

    wanted: List[Tuple[str, str]] = []   # (base section number, base chunk that needs it)
    seen = set()
    for ch in children:
        cid = ch.get("chunk_id")
        meta = metadata_by_id.get(cid, {}) or {}
        if not is_amended_act_base(meta):
            continue
        sn = section_number_of(meta)
        if not sn or sn in seen:
            continue
        seen.add(sn)
        record["base_sections_seen"] += 1
        if sn in covered:
            continue
        wanted.append((sn, cid))

    added_meta: Dict[str, Dict[str, Any]] = {}
    for sn, via in wanted[: cfg.OVERLAY_COMPLETION_MAX]:
        hits = registry.overlay_children_for_section(sn)
        if not hits:
            record["no_amending_overlay"].append(sn)
            continue
        for cid, meta in hits:
            if cid in present_ids:
                continue
            children.append({"chunk_id": cid, "rerank_score": 0.0, "rank": None, "completed_for": via})
            present_ids.add(cid)
            added_meta[cid] = meta
            record["added"].append({"chunk_id": cid, "amends_section": sn, "completed_for": via})
        covered.add(sn)
    for sn, via in wanted[cfg.OVERLAY_COMPLETION_MAX:]:
        record["skipped"].append({"section": sn, "via": via, "reason": "over OVERLAY_COMPLETION_MAX"})
    return children, added_meta, record


def resolve_overlay(
    resolved_context: List[Dict[str, Any]],
    trace: Any,
    base_completion: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Detect base+overlay pairs, label both, never drop one.

    Parameters
    ----------
    resolved_context : list of dict
        The Stage 6 resolved context set — entries carry at least
        {child_id, parent_id, parent_kind, parent_text_or_json, label,
        metadata}. text_layer and section_number are read from metadata the
        ingestion already attached; Stage 7 does not re-derive them.
    trace : Trace
        The in-progress trace. dual_layer pairs and labels_applied go into
        trace["stages"]["7"].

    Returns
    -------
    dict (also recorded into trace["stages"]["7"]):
        {
          "final_context_set": [ the SAME entries with labels applied,
                                 NEVER dropped, in rerank order ],
          "dual_layer_pairs": [
              { base_chunk_id, overlay_chunk_id,
                base_label, overlay_label, section_number }, ...
          ],
          "labels_applied": { chunk_id: label_str, ... },
          "fallback_triggered": bool,
          "notes": str,
        }
    """
    t0 = time.time()

    final_context_set: List[Dict[str, Any]] = []
    dual_layer_pairs: List[Dict[str, Any]] = []
    labels_applied: Dict[str, str] = {}

    # -- Pass 1: detect base+overlay pairs covering the same provision --------
    # Conservative: only metadata the ingestion already attached (text_layer,
    # section_number via registry.same_provision). No re-parsing of text.
    pairs = []   # (base_idx, overlay_idx)
    for i, entry_a in enumerate(resolved_context):
        meta_a = entry_a.get("metadata") or {}
        if not is_amended_act_base(meta_a):
            continue
        for j, entry_b in enumerate(resolved_context):
            if i == j:
                continue
            meta_b = entry_b.get("metadata") or {}
            if text_layer_of(meta_b) != "amendment_overlay":
                continue
            if same_provision(meta_a, meta_b):
                pairs.append((i, j))

    # -- Pass 2: label BOTH sides of every pair (never drop either) -----------
    labeled_ids: set = set()
    for base_idx, overlay_idx in pairs:
        base_entry = resolved_context[base_idx]
        overlay_entry = resolved_context[overlay_idx]
        base_cid = base_entry.get("child_id")
        overlay_cid = overlay_entry.get("child_id")

        # The label pair follows the overlay's legal_status: an enacted
        # amendment must never be presented as "ratification pending".
        overlay_status = (overlay_entry.get("metadata") or {}).get("legal_status")
        base_label, overlay_label = cfg.overlay_label_pair(overlay_status)

        # A chunk can sit in more than one pair; append each label only once.
        if base_label not in (base_entry.get("label") or ""):
            base_entry["label"] = (
                (base_entry.get("label") + " " if base_entry.get("label") else "")
                + base_label
            )
        if overlay_label not in (overlay_entry.get("label") or ""):
            overlay_entry["label"] = (
                (overlay_entry.get("label") + " " if overlay_entry.get("label") else "")
                + overlay_label
            )
        labeled_ids.add(base_cid)
        labeled_ids.add(overlay_cid)

        dual_layer_pairs.append(
            {
                "base_chunk_id": base_cid,
                "overlay_chunk_id": overlay_cid,
                "base_label": base_label,
                "overlay_label": overlay_label,
                "section_number": (base_entry.get("metadata") or {}).get("section_number"),
                # the overlay's own section number is NOT the provision it
                # amends - this is the field the pair was matched on
                "amends_section": (overlay_entry.get("metadata") or {}).get("amends_section"),
            }
        )
        labels_applied[base_cid] = base_entry["label"]
        labels_applied[overlay_cid] = overlay_entry["label"]

        logger.info(
            "Stage 7: dual_layer pair — base=%s [%s] overlay=%s [%s]",
            base_cid,
            base_label,
            overlay_cid,
            overlay_label,
        )

    # -- Superseded text and non-law sources say so, paired or not ------------
    # A historical query drops the applicability filter, so the 2015 text and the reports
    # can be here; without a label they read as the law in force.
    for entry in resolved_context:
        own_label = cfg.standalone_label(entry.get("metadata") or {})
        if own_label and own_label not in (entry.get("label") or ""):
            entry["label"] = own_label + (" " + entry["label"] if entry.get("label") else "")
            labels_applied[entry.get("child_id")] = entry["label"]

    # -- Pass 3: carry everything through, with whatever labels were applied --
    # The reranker's order is preserved; this stage may NOT drop or reorder —
    # it only LABELS. Entries that are not part of a dual-layer pair keep
    # whatever label they carry (empty string when none).
    for entry in resolved_context:
        cid = entry.get("child_id")
        item = {
            "chunk_id": cid,
            "label": entry.get("label") or "",
            "parent_id": entry.get("parent_id"),
            "parent_kind": entry.get("parent_kind"),
            "parent_text_or_json": entry.get("parent_text_or_json"),
            "truncation_label": entry.get("truncation_label"),
            "metadata": entry.get("metadata") or {},
            "rerank_score": entry.get("rerank_score"),
            "rank": entry.get("rank"),
        }
        # text_or_json_preview: keep only a bounded preview in the final set
        # (the trace must stay readable; the full parent content rides in
        # parent_text_or_json above for the generation stage's use).
        content = entry.get("parent_text_or_json")
        if isinstance(content, str):
            item["text_or_json_preview"] = content[:280] + (" ..." if len(content) > 280 else "")
        elif content is not None:
            item["text_or_json_preview"] = (str(content)[:280] + " ...") if len(str(content)) > 280 else str(content)
        else:
            item["text_or_json_preview"] = None
        final_context_set.append(item)

    # Trace expectation from trace.assert_trace_wellformed: every dual-layer
    # pair's base and overlay must appear in labels_applied — which pass 2
    # guarantees by construction (both sides labeled, never dropped).
    for pair in dual_layer_pairs:
        assert pair["base_chunk_id"] in labels_applied
        assert pair["overlay_chunk_id"] in labels_applied

    elapsed = time.time() - t0
    record = {
        "final_context_set": final_context_set,
        "dual_layer_pairs": dual_layer_pairs,
        "labels_applied": labels_applied,
        "fallback_triggered": False,
        "dropped": len(resolved_context) - len(final_context_set),
        "notes": _notes(len(resolved_context), len(final_context_set), dual_layer_pairs, elapsed),
        "base_completion": base_completion,
    }
    trace.record_stage(7, record)
    logger.info(
        "Stage 7: entries=%d dual_layer_pairs=%d labeled=%d elapsed=%.3fs",
        len(resolved_context),
        len(dual_layer_pairs),
        len(labels_applied),
        elapsed,
    )
    return record


def _notes(entries_in: int, entries_out: int, pairs: List[Dict[str, Any]], elapsed: float) -> str:
    """A short human-readable note about what Stage 7 did, for the trace. `dropped` is
    COUNTED, not assumed: by design it is 0 (Stage 7 never drops a side of a pair)."""
    return "entries_in=%d entries_out=%d dual_layer_pairs=%d dropped=%d elapsed=%.3fs" % (
        entries_in, entries_out, len(pairs), entries_in - entries_out, elapsed)
