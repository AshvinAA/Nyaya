"""
============================================================================
 Nyaya - regression test :: Stage 7 overlay completion (base -> overlay)
============================================================================
 WHY THIS FILE EXISTS
 --------------------
 complete_base_pairs only walks overlay -> base. A query that retrieves the 2006
 base section s.45 (maternity work prohibition, "eight weeks") without the 2026
 Amendment Act's s.15 (which changes it to "60 days") returned the superseded rule
 with no label and paired nothing. complete_overlay_pairs closes that direction.

 These tests use a fake registry, so they run without Chroma or the embedding
 models. They check: the amending overlay is added, both sides pair and are
 labelled, nothing is removed, an already-present overlay is not refetched, a
 base section with no amendment is recorded, the cap holds, the switch turns it
 off, and an end-to-end retrieve() run on a synthetic corpus surfaces the pair.

 HOW TO RUN (repo root)
     python tests/test_stage7_overlay_completion.py
 Exits 0 on pass, 1 on failure.
============================================================================
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from retrieval import config as cfg  # noqa: E402
from retrieval.stage7_overlay import complete_overlay_pairs, resolve_overlay  # noqa: E402

BASE_DOC = cfg.BASE_ACT_DOC
OVERLAY_DOC = "bangladesh_labour_amendment_act_2026_bangla_gazette"

FAILURES = []


def check(cond, msg):
    if not cond:
        FAILURES.append(msg)
        print("FAIL:", msg)


class FakeRegistry:
    """overlay_by_section: base section -> list of (chunk_id, meta) for amending overlays."""

    def __init__(self, overlay_by_section):
        self.overlay_by_section = overlay_by_section
        self.calls = []

    def overlay_children_for_section(self, section_number):
        self.calls.append(section_number)
        return list(self.overlay_by_section.get(str(section_number), []))


class FakeTrace:
    def __init__(self):
        self.stages = {}

    def record_stage(self, nb, record):
        self.stages[str(nb)] = record


def base_meta(sn):
    return {"text_layer": "consolidated_base", "section_number": sn, "doc": BASE_DOC,
            "in_force": True, "legal_status": "ratified", "parent_id": "par_base_" + sn}


def overlay_meta(amends, status="ratified"):
    return {"text_layer": "amendment_overlay", "section_number": "15", "amends_section": amends,
            "legal_status": status, "in_force": True, "doc": OVERLAY_DOC,
            "parent_id": "par_ov_" + amends.replace(";", "_")}


def run(child_ids, meta_map, registry, enabled=True, cap=None):
    old_enabled, old_cap = cfg.OVERLAY_COMPLETION_ENABLED, cfg.OVERLAY_COMPLETION_MAX
    cfg.OVERLAY_COMPLETION_ENABLED = enabled
    if cap is not None:
        cfg.OVERLAY_COMPLETION_MAX = cap
    try:
        children = [{"chunk_id": c, "rerank_score": 0.5, "rank": i + 1} for i, c in enumerate(child_ids)]
        out, added_meta, rec = complete_overlay_pairs(children, meta_map, registry)
    finally:
        cfg.OVERLAY_COMPLETION_ENABLED = old_enabled
        cfg.OVERLAY_COMPLETION_MAX = old_cap
    return out, added_meta, rec


def test_adds_amending_overlay_and_pairs_it():
    meta = {"base45": base_meta("45")}
    reg = FakeRegistry({"45": [("ov15", overlay_meta("45"))]})
    out, added, rec = run(["base45"], meta, reg)
    ids = [c["chunk_id"] for c in out]
    check(ids == ["base45", "ov15"], "overlay not appended after base: %s" % ids)
    check(reg.calls == ["45"], "registry not asked for base section 45: %s" % reg.calls)
    check("ov15" in added, "added metadata missing the overlay")
    check(rec["added"] and rec["added"][0]["chunk_id"] == "ov15", "trace record missing the addition")

    # Stage 7 must now see the pair and label both sides, dropping neither.
    meta.update(added)
    entries = [{"child_id": c["chunk_id"], "parent_id": "p", "parent_kind": "prose",
                "parent_text_or_json": "t", "label": "", "metadata": meta[c["chunk_id"]]} for c in out]
    trace = FakeTrace()
    s7 = resolve_overlay(entries, trace)
    check(len(s7["dual_layer_pairs"]) == 1, "Stage 7 did not pair base 45 with overlay 15")
    check(len(s7["final_context_set"]) == 2, "Stage 7 dropped an entry")
    check("[earlier text" in entries[0]["label"] and "[current text" in entries[1]["label"],
          "pair not labelled on both sides")


def test_already_present_overlay_is_not_refetched():
    meta = {"base45": base_meta("45"), "ov15": overlay_meta("45")}
    reg = FakeRegistry({"45": [("ov15", overlay_meta("45"))]})
    out, added, rec = run(["base45", "ov15"], meta, reg)
    check(reg.calls == [], "registry consulted although an overlay for 45 is already present")
    check([c["chunk_id"] for c in out] == ["base45", "ov15"], "present overlay duplicated or lost")
    check(added == {}, "nothing should be added when the overlay is already present")


def test_base_section_without_amendment_is_recorded_not_added():
    meta = {"base26": base_meta("26")}
    reg = FakeRegistry({})
    out, added, rec = run(["base26"], meta, reg)
    check([c["chunk_id"] for c in out] == ["base26"], "unamended base section changed the set")
    check(rec["no_amending_overlay"] == ["26"], "unamended section not recorded: %s" % rec)


def test_two_subsection_chunks_of_one_amendment_are_both_added():
    meta = {"base45": base_meta("45")}
    reg = FakeRegistry({"45": [("ov15a", overlay_meta("45")), ("ov15b", overlay_meta("45"))]})
    out, added, rec = run(["base45"], meta, reg)
    ids = [c["chunk_id"] for c in out]
    check(ids == ["base45", "ov15a", "ov15b"], "both sub-section overlays should be added: %s" % ids)


def test_multi_section_amendment_is_matched_by_one_of_its_sections():
    # The registry matches amends_section lists; here the fake returns an overlay whose
    # amends value is "307A;307B" for section 307B.
    meta = {"base307B": base_meta("307B")}
    reg = FakeRegistry({"307B": [("ov_multi", overlay_meta("307A;307B"))]})
    out, added, rec = run(["base307B"], meta, reg)
    check("ov_multi" in [c["chunk_id"] for c in out], "multi-section overlay not added")


def test_each_base_section_is_looked_up_once():
    # Two base chunks of the same section (two sub-chunks) produce one lookup.
    meta = {"b1": base_meta("45"), "b2": base_meta("45")}
    reg = FakeRegistry({"45": [("ov15", overlay_meta("45"))]})
    out, added, rec = run(["b1", "b2"], meta, reg)
    check(reg.calls == ["45"], "section looked up more than once: %s" % reg.calls)
    check(rec["base_sections_seen"] == 1, "base_sections_seen should count sections, not chunks")


def test_cap_limits_lookups_and_records_skips():
    secs = ["10", "11", "12", "13", "14", "15", "16"]
    meta = {"b" + s: base_meta(s) for s in secs}
    reg = FakeRegistry({s: [("ov" + s, overlay_meta(s))] for s in secs})
    out, added, rec = run(["b" + s for s in secs], meta, reg, cap=5)
    check(len(reg.calls) == 5, "cap of 5 not honoured: %d lookups" % len(reg.calls))
    check(any(sk["reason"] == "over OVERLAY_COMPLETION_MAX" for sk in rec["skipped"]),
          "over-cap sections not recorded as skipped")
    check(len(out) == len(secs) + 5, "expected 7 base + 5 overlays, got %d" % len(out))


def test_switch_off_changes_nothing():
    meta = {"base45": base_meta("45")}
    reg = FakeRegistry({"45": [("ov15", overlay_meta("45"))]})
    out, added, rec = run(["base45"], meta, reg, enabled=False)
    check(reg.calls == [], "registry consulted with completion switched off")
    check([c["chunk_id"] for c in out] == ["base45"], "switch off still changed the set")
    check(rec["enabled"] is False, "record does not show the switch was off")


def test_pending_overlay_keeps_its_status_label():
    meta = {"base45": base_meta("45")}
    reg = FakeRegistry({"45": [("ov15", overlay_meta("45", status="pending_ratification"))]})
    out, added, rec = run(["base45"], meta, reg)
    meta.update(added)
    entries = [{"child_id": c["chunk_id"], "parent_id": "p", "parent_kind": "prose",
                "parent_text_or_json": "t", "label": "", "metadata": meta[c["chunk_id"]]} for c in out]
    resolve_overlay(entries, FakeTrace())
    check("ratification pending" in entries[1]["label"],
          "pending overlay must carry the pending label, got: %r" % entries[1]["label"])


# ---------------------------------------------------------------------------
# End to end: retrieve() on a synthetic corpus, Stages 2-7, no models, no Chroma.
# ---------------------------------------------------------------------------

class SyntheticRegistry:
    """Serves a small corpus with the same calls the orchestrator makes. Lexical
    scoring stands in for BGE-M3; the reranker is switched off for this test."""

    def __init__(self, chunks, parents):
        self.chunks = chunks          # chunk_id -> {"text": str, "meta": dict}
        self.parents = parents        # parent_id -> record

    def _eligible(self, meta):
        return meta.get("in_force") is True and meta.get("legal_status") != "superseded"

    def dense_search(self, query_text, filter_params=None, k=10, retain_vectors=False):
        words = set(query_text.lower().split())
        scored = []
        for cid, ch in self.chunks.items():
            if not self._eligible(ch["meta"]):
                continue
            overlap = len(words & set(ch["text"].lower().split()))
            if overlap:
                scored.append((overlap, cid))
        scored.sort(key=lambda x: (-x[0], x[1]))
        out = []
        for rank, (score, cid) in enumerate(scored[:k], start=1):
            out.append({"chunk_id": cid, "score": float(score), "rank": rank,
                        "metadata": self.chunks[cid]["meta"], "text": self.chunks[cid]["text"]})
        return out

    def chunk_document(self, cid):
        return self.chunks.get(cid, {}).get("text", "")

    def chunk_metadata(self, cid):
        ch = self.chunks.get(cid)
        return ch["meta"] if ch else None

    def chunk_metadata_batch(self, ids):
        return {cid: (self.chunks[cid]["meta"] if cid in self.chunks else None) for cid in ids}

    def resolve_parent(self, child_or_pid):
        pid = child_or_pid.get("parent_id") if isinstance(child_or_pid, dict) else child_or_pid
        return self.parents.get(pid)

    def base_children_for_section(self, query_text, section_number, n=1):
        hits = [(cid, ch["meta"]) for cid, ch in self.chunks.items()
                if ch["meta"].get("doc") == BASE_DOC and ch["meta"].get("text_layer") == "consolidated_base"
                and str(ch["meta"].get("section_number")) == str(section_number)]
        return hits[:n]

    def overlay_children_for_section(self, section_number):
        out = []
        for cid, ch in self.chunks.items():
            m = ch["meta"]
            if m.get("text_layer") != "amendment_overlay":
                continue
            if str(section_number) not in [s.strip() for s in str(m.get("amends_section", "")).split(";")]:
                continue
            if not self._eligible(m):
                continue
            out.append((cid, m))
        return out


def synthetic_corpus():
    def base(cid, sn, text):
        return cid, {"text": text, "meta": {"text_layer": "consolidated_base", "section_number": sn,
                                            "doc": BASE_DOC, "in_force": True, "legal_status": "ratified",
                                            "parent_id": "par_" + cid, "section_path": "s" + sn}}

    def overlay(cid, amends, text):
        return cid, {"text": text, "meta": {"text_layer": "amendment_overlay", "section_number": "15",
                                            "amends_section": amends, "doc": OVERLAY_DOC, "in_force": True,
                                            "legal_status": "ratified", "parent_id": "par_" + cid,
                                            "section_path": "amend " + amends}}

    chunks = dict([
        base("b45", "45", "maternity work prohibition for a woman worker eight weeks before delivery"),
        base("b26", "26", "termination notice period for a permanent worker one hundred twenty days"),
        base("b22", "22", "discharge from service on incapacity no notice payable"),
        # The amendment shares no query word with the maternity question: it is only
        # reachable through its base section, which is exactly the gap being closed.
        overlay("ov15", "45", "section forty five sub-section one and two words substituted sixty days for the earlier period"),
        overlay("ov13", "27", "resignation compensation graduated seven days wages for up to three years"),
    ])
    parents = {("par_" + cid): {"parent_id": "par_" + cid, "kind": "prose",
                                "text": ch["text"]} for cid, ch in chunks.items()}
    return chunks, parents


def run_e2e(overlay_on):
    import retrieval.orchestrator as orch
    old = (cfg.OVERLAY_COMPLETION_ENABLED, cfg.RERANKER_ENABLED)
    cfg.OVERLAY_COMPLETION_ENABLED = overlay_on
    cfg.RERANKER_ENABLED = False
    try:
        chunks, parents = synthetic_corpus()
        reg = SyntheticRegistry(chunks, parents)
        return orch.retrieve("maternity", "synthetic-maternity", registry=reg, write=False, use_llm=False)
    finally:
        cfg.OVERLAY_COMPLETION_ENABLED, cfg.RERANKER_ENABLED = old


def test_e2e_overlay_surfaces_with_base_when_completion_on():
    final, trace = run_e2e(overlay_on=True)
    ids = [x["chunk_id"] for x in final]
    check("b45" in ids, "e2e: base s.45 not retrieved (test setup)")
    check("ov15" in ids, "e2e: amending overlay s.15 missing from final set with completion on: %s" % ids)
    pairs = trace["stages"]["7"]["dual_layer_pairs"]
    check(any(p["base_chunk_id"] == "b45" and p["overlay_chunk_id"] == "ov15" for p in pairs),
          "e2e: base 45 / overlay 15 not recorded as a dual-layer pair")
    check(trace["stages"]["7"].get("fallback_triggered") is False, "e2e: stage 7 reported a fallback")
    comp = trace["stages"]["7"]["base_completion"]["overlay_completion"]
    check(any(a["chunk_id"] == "ov15" for a in comp["added"]),
          "e2e: overlay completion record does not list ov15")
    check(all(st in trace["stages"] for st in ("2", "3", "4", "5", "5b", "6", "7")),
          "e2e: a stage did not record into the trace")


def test_e2e_without_completion_the_base_is_returned_alone():
    # Documents the gap this closes: with the switch off, the base rule comes back
    # with no overlay and no pair.
    final, trace = run_e2e(overlay_on=False)
    ids = [x["chunk_id"] for x in final]
    check("b45" in ids and "ov15" not in ids,
          "e2e off: expected base-only result to show the gap, got %s" % ids)
    check(trace["stages"]["7"]["dual_layer_pairs"] == [], "e2e off: unexpected pair")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    if FAILURES:
        print("%d check(s) failed" % len(FAILURES))
        sys.exit(1)
    print("ALL PASS")
