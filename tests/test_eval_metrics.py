"""
============================================================================
 Nyaya - regression tests :: eval/metrics.py
============================================================================
 The filter and gold checks are only useful if they can FAIL. These tests
 build small synthetic traces and check that a bad trace is caught and a good
 one passes. None of them loads a model or opens Chroma.

 HOW TO RUN (repo root)
     python -m unittest tests/test_eval_metrics.py -v
============================================================================
"""
import os
import sys
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "eval"))

import metrics  # noqa: E402


def hit(chunk_id, doc="doc1", section="26", in_force=True, legal_status="ratified"):
    return {
        "chunk_id": chunk_id,
        "metadata": {
            "doc": doc,
            "section_number": section,
            "in_force": in_force,
            "legal_status": legal_status,
            "text_layer": "consolidated_base",
        },
    }


def trace(stage2_hits, final_hits, fused=None, top=None, filter_applied="default",
          multi_aspect=False, historical=False, mmr_applied=False, pairs=None):
    variants = [stage2_hits]
    return {
        "query_id": "q-test",
        "flags": {"multi_aspect": multi_aspect, "historical": historical},
        "stages": {
            "2": {"filter_applied": filter_applied, "variants": variants},
            "3": {"fused_pool": [{"chunk_id": h["chunk_id"]} for h in (fused or stage2_hits)]},
            "5": {"final_topk": [{"chunk_id": h["chunk_id"]} for h in (top or final_hits)]},
            "5b": {"mmr_applied": mmr_applied},
            "7": {"dual_layer_pairs": pairs or []},
        },
        "final_context_set": final_hits,
        "overall_fallbacks": [],
    }


def gold_row(**overrides):
    row = {
        "query_id": "q0003",
        "category": "single_provision_lookup",
        "gold_source_doc": "doc1",
        "gold_section_number": "26",
        "multi_aspect_expected": False,
        "historical_expected": False,
        "dual_layer_expected": False,
    }
    row.update(overrides)
    return row


class FilterChecks(unittest.TestCase):
    def test_clean_default_trace_has_no_violations(self):
        t = trace([hit("a"), hit("b")], [hit("a")])
        self.assertEqual(metrics.filter_violations(t), [])

    def test_superseded_hit_in_stage2_is_flagged(self):
        t = trace([hit("a"), hit("old", legal_status="superseded")], [hit("a")])
        v = metrics.filter_violations(t)
        self.assertEqual([x["chunk_id"] for x in v], ["old"])
        self.assertEqual(v[0]["where"], "stage2")

    def test_not_in_force_final_item_is_flagged(self):
        t = trace([hit("a")], [hit("a", in_force=False)])
        v = metrics.filter_violations(t)
        self.assertTrue(any(x["where"] == "final" for x in v))

    def test_historical_mode_swaps_filter_so_nothing_is_asserted(self):
        t = trace([hit("old", legal_status="superseded")], [hit("old", legal_status="superseded")],
                  filter_applied="historical", historical=True)
        self.assertEqual(metrics.filter_violations(t), [])


class IndexChecks(unittest.TestCase):
    def test_matching_index_has_no_problems(self):
        t = trace([hit("a")], [hit("a")])
        live = lambda ids: {cid: dict(hit(cid)["metadata"]) for cid in ids}
        self.assertEqual(metrics.index_violations(t, live_lookup=live), [])

    def test_field_mismatch_is_reported(self):
        t = trace([hit("a")], [hit("a")])
        def live(ids):
            meta = dict(hit("a")["metadata"])
            meta["legal_status"] = "superseded"   # the index changed under the trace
            return {"a": meta}
        problems = metrics.index_violations(t, live_lookup=live)
        self.assertEqual(problems[0]["problem"], "field_mismatch")
        self.assertEqual(problems[0]["field"], "legal_status")

    def test_missing_chunk_is_reported(self):
        t = trace([hit("a")], [hit("a")])
        problems = metrics.index_violations(t, live_lookup=lambda ids: {"a": None})
        self.assertEqual(problems[0]["problem"], "missing_in_index")


class GoldChecks(unittest.TestCase):
    def test_section_and_doc_found_at_final(self):
        t = trace([hit("a", section="26")], [hit("a", section="26")])
        hits = metrics.gold_hit_at(t, gold_row(), "final")
        self.assertEqual(hits, {"doc": True, "section": True})

    def test_section_missing_from_fused_pool_is_reported_per_stage(self):
        # Stage 2 found the section, but Stage 3 dropped it: the stage-level
        # breakdown must show that, so an ablation can say which stage lost it.
        stage2 = [hit("a", section="26"), hit("b", section="99")]
        t = trace(stage2, [hit("b", section="99")], fused=[hit("b", section="99")])
        self.assertTrue(metrics.gold_hit_at(t, gold_row(), "2")["section"])
        self.assertFalse(metrics.gold_hit_at(t, gold_row(), "3")["section"])

    def test_multi_part_gold_section_is_not_scored_at_section_level(self):
        row = gold_row(gold_section_number="108 + wage gazette table")
        self.assertIsNone(metrics.gold_section(row))
        t = trace([hit("a")], [hit("a")])
        self.assertIsNone(metrics.gold_hit_at(t, row, "final")["section"])

    def test_flag_mismatch_is_detected(self):
        t = trace([hit("a")], [hit("a")], multi_aspect=True)
        self.assertFalse(metrics.flag_checks(t, gold_row())["multi_aspect"])

    def test_mmr_must_run_exactly_when_multi_aspect(self):
        bad = trace([hit("a")], [hit("a")], multi_aspect=True, mmr_applied=False)
        good = trace([hit("a")], [hit("a")], multi_aspect=True, mmr_applied=True)
        self.assertFalse(metrics.mmr_rule_ok(bad))
        self.assertTrue(metrics.mmr_rule_ok(good))

    def test_expected_dual_layer_without_pair_fails(self):
        t = trace([hit("a")], [hit("a")])
        row = gold_row(dual_layer_expected=True)
        self.assertFalse(metrics.dual_layer_check(t, row)["ok"])

    def test_dual_layer_pair_with_both_sides_in_final_passes(self):
        pair = {"base_chunk_id": "a", "overlay_chunk_id": "b",
                "base_label": "[earlier text]", "overlay_label": "[current text]"}
        t = trace([hit("a"), hit("b")], [hit("a"), hit("b")], pairs=[pair])
        self.assertTrue(metrics.dual_layer_check(t, gold_row(dual_layer_expected=True))["ok"])

    def test_pair_with_side_missing_from_final_fails(self):
        pair = {"base_chunk_id": "a", "overlay_chunk_id": "b",
                "base_label": "[earlier text]", "overlay_label": "[current text]"}
        t = trace([hit("a"), hit("b")], [hit("a")], pairs=[pair])
        self.assertFalse(metrics.dual_layer_check(t, gold_row(dual_layer_expected=True))["ok"])


class GoldFile(unittest.TestCase):
    def test_gold_booleans_are_converted(self):
        rows = {r["query_id"]: r for r in metrics.load_gold()}
        self.assertTrue(rows["q0004"]["multi_aspect_expected"])
        self.assertFalse(rows["q0001"]["multi_aspect_expected"])
        self.assertTrue(rows["q0006"]["historical_expected"])
        self.assertTrue(rows["q0007"]["dual_layer_expected"])

    def test_all_eight_gold_queries_load(self):
        self.assertEqual(len(metrics.load_gold()), 8)


class Summary(unittest.TestCase):
    def test_rates_ignore_queries_without_a_section_label(self):
        recs = [
            {"gold_doc_hit": {"2": True, "3": True, "5": True, "final": True},
             "gold_section_hit": {"2": True, "3": True, "5": True, "final": True},
             "filter_violations": 0, "flags_ok": True, "mmr_rule_ok": True,
             "dual_layer": {"ok": True}, "fallbacks": []},
            {"gold_doc_hit": {"2": True, "3": False, "5": False, "final": False},
             "gold_section_hit": {"2": None, "3": None, "5": None, "final": None},
             "filter_violations": 2, "flags_ok": False, "mmr_rule_ok": True,
             "dual_layer": {"ok": True}, "fallbacks": ["1"]},
        ]
        s = metrics.summarize(recs)
        self.assertEqual(s["doc_hit_final"], 0.5)
        self.assertEqual(s["section_hit_final"], 1.0)   # only the first query is section-scored
        self.assertEqual(s["filter_violations"], 2)
        self.assertEqual(s["flag_mismatches"], 1)
        self.assertEqual(s["queries_with_fallbacks"], 1)


if __name__ == "__main__":
    unittest.main()
