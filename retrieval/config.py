"""
============================================================================
 Nyaya - Retrieval Pipeline :: shared configuration
============================================================================
 Every tunable knob of the retrieval pipeline lives in THIS one file.

 The pipeline has one source of truth for each number so that:
   - an experiment that changes a threshold knows it changed it everywhere
   - the eval harness can sweep these constants
   - no stage module hardcodes a value another module already defines

 Values mirror RETRIEVAL_PIPELINE.md, the agreed architecture document.

 Note: the demo index is dense-only Chroma today. The config below is written
 for the general dense+sparse design from the start — dense-only just means
 Stage 2 produces one list per variant instead of two, and Stage 3 fuses fewer
 lists. Nothing downstream cares.

 Objective of this file: hold every retrieval constant so the eval harness's
 ablation config can turn stages off / reduce them by flipping these knobs
 rather than rewriting stage logic.

 Verified against the real index in this checkout:
   - collection: nyaya_children (db/chroma_db), 6,980 child chunks (Kaggle build, 2026-12-02), cosine space.
   - metadata fields are flat scalars in Chroma; we reuse ingestion's
     FILTERABLE_FIELDS for the where-filter document.
============================================================================
"""

# ---------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------
# RETRIEVAL_DIR = os.path.dirname(__file__)   # this package's own dir

# Where per-query JSON traces are written (one file per query).
# Already in .gitignore as retrieval_traces/.
import os
import re

from ingestion import config as _icfg  # the one source of truth for the ingestion output folder

# Where per-query JSON traces are written (one file per query). Anchored at the project root:
# a relative path wrote traces wherever the process happened to run.
TRACE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "retrieval_traces")

# ---------------------------------------------------------------------------
# Runtime / model selection (tunable — not a given)
# ---------------------------------------------------------------------------
# Stage 1 expansion model: the demo LLM stand-in is ollama/llama3.2 (already
# in requirements.txt, already pulled). It is weak at Bangla; Bangla->formal-
# legal-English register shifting is the riskiest LLM-dependent step. Model
# choice is a tunable, decided by measurement against the register-gap queries
# in the test set, not by preference. The production LLM (Groq Llama 3.3 70B /
# Gemini Flash per the plans) is NOT integrated yet — no code exists that
# talks to either, so this stays as the dev stand-in until evaluated.
# Stage 1 provider. "gemini" = hosted Google Gemini API (free key from Google AI
# Studio, read from GEMINI_API_KEY; works on Kaggle and the laptop, no Ollama
# needed). "ollama" = local Ollama server (EXPAND_OLLAMA_MODEL). Override with
# RETRIEVAL_EXPAND_PROVIDER=ollama|gemini.
EXPAND_PROVIDER = os.environ.get("RETRIEVAL_EXPAND_PROVIDER", "gemini").strip().lower()

# Gemini model id. This default must match the model the expansion cache was built with
# (eval/expansion_cache.json, and the Kaggle notebook): the cache fingerprint includes the
# model, so a mismatch makes the cache stale and every run goes live. gemini-3.5-flash-lite is
# that model. gemini-3.6-flash was checked 2026-11-26 and is on the free tier, which ran out of
# daily quota on 2026-12-02. Free-tier availability changes, so override with
# RETRIEVAL_EXPAND_GEMINI_MODEL if needed (and rebuild the cache under the new model).
EXPAND_GEMINI_MODEL = os.environ.get("RETRIEVAL_EXPAND_GEMINI_MODEL", "gemini-3.5-flash-lite")
EXPAND_GEMINI_TIMEOUT_S = 120

# Local Ollama stand-in (used only when EXPAND_PROVIDER == "ollama").
EXPAND_OLLAMA_MODEL = "llama3.2"
# Bangla->formal-legal-English rewrite is the riskiest LLM-dependent step.
# Whichever provider is used, its quality on the Bangla gold queries is a measured
# eval item, not an assumption.
EXPAND_MODEL = EXPAND_GEMINI_MODEL if EXPAND_PROVIDER == "gemini" else EXPAND_OLLAMA_MODEL

# Stage 1 expansion cache (written by retrieval/precompute_expansions.py). A run with this
# file present uses the cached envelopes and needs no API key; a cache built under a
# different prompt or model is ignored. RETRIEVAL_EXPAND_CACHE="" disables the cache.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPAND_CACHE_PATH = os.environ.get(
    "RETRIEVAL_EXPAND_CACHE", os.path.join(_REPO_ROOT, "eval", "expansion_cache.json")
) or None

# Stage 5 reranker: BGE-Reranker-v2-M3 (cross-encoder), loaded through
# sentence-transformers from the HuggingFace hub (see requirements.txt).
# The reranker scores (original_query, candidate_text) pairs directly; it is
# the pipeline's CPU bottleneck on CPU, which is why the fused pool is capped
# at ~30 before it (Stage 4 / config.FUSED_POOL_CAP).
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"

# Master knob for Stage 5: when False, the reranker is skipped entirely and
# the RRF order (Stage 3/4 order) stands as the final top-k — the eval
# ablation row "reranker off -> RRF order straight to final-k". The model is
# a ~2.3 GB HuggingFace hub download, so on machines without the disk/network
# budget for it this knob keeps the pipeline runnable (the fallback is recorded
# loudly in the trace either way).
# Env override for ablation runs without editing the file:
#   RETRIEVAL_RERANKER_ENABLED=0   (or false / no)
import os as _os
RERANKER_ENABLED = _os.environ.get("RETRIEVAL_RERANKER_ENABLED", "1").strip().lower() not in ("0", "false", "no", "off")

# Which query text the reranker scores each candidate against. The Bangla question is
# judged against English chunks, so the English variants from Stage 1 may judge better.
# Measured, not assumed: the 2026-12-04 gold run had the reranker drop the s.26 notice
# clause and the historical document, and the ablation (eval/ablation_config.py) compares:
#   original      score against the original query only (the shipped default)
#   variants_max  per candidate, the max over the original and every Stage 1 variant
#   english_max   per candidate, the max over the Latin-script variants (original if none)
RERANK_QUERY_MODE = _os.environ.get("RETRIEVAL_RERANK_QUERY", "original").strip().lower()
if RERANK_QUERY_MODE not in ("original", "variants_max", "english_max"):
    raise ValueError("RETRIEVAL_RERANK_QUERY must be original, variants_max or english_max, got %r"
                     % RERANK_QUERY_MODE)

# Stage 6 / Stage 4 near-dup scorer: can reuse the cached MiniLM from
# ingestion Stage 6 (already in requirements.txt) for the small fused pool,
# OR embed the pool with BGE-M3. Do NOT use the cross-encoder here — that's
# Stage 5's job and it's the most expensive call.

# ---------------------------------------------------------------------------
# Stage 1 — Multi-query expansion
# ---------------------------------------------------------------------------
MAX_VARIANTS = 3          # LLM rewrites into 2-3 formal-register variants
                         # (the envelope's variants list is capped here)

# Fallback when expansion fails (LLM unavailable / malformed JSON):
# run with the original query as the sole variant, all flags false.
# The filter stays default-STRICT — never widen legality filters on a
# degraded run. Logged in the trace, never silent.

# Reserved field in the envelope for future ASR transcript-cleanup signals.
# Deliberately absent now (RETRIEVAL_PIPELINE.md Flagged follow-ups).
# ENVELOPE_ASR_FIELD = "asr"   # do not build against this yet

# ---------------------------------------------------------------------------
# Stage 2 — Hybrid search, metadata pre-filtering
# ---------------------------------------------------------------------------
# Per-list depth: how many candidates each variant x mode returns before
# fusion. Starting point from the doc.
SEARCH_PER_LIST_K = 10

# Default filter (applicability control): the index already contains only
# chunks that passed the ingestion gate (retrievable=true, no front matter,
# no demoted duplicates). This filter is the ENTIRE applicability control:
#   in_force = true  AND  legal_status != superseded
# An amendment overlay survives by design whatever its legal_status
# (ratified, like the 2026 Amendment Act, or pending_ratification, like the
# 2025 Ordinance it replaced): it is in_force=true, so it competes normally
# and Stage 7 labels it.
DEFAULT_FILTER = {
    "in_force": True,
    "legal_status_not": "superseded",
}

# Historical relaxation: when Stage 1 flagged historical, SWAP the filter
# entirely (drop in_force / legal_status constraints), not loosen at the edges.
# Partial relaxation ("allow superseded but still require in_force") is
# incoherent — a superseded provision is by definition not in force.
HISTORICAL_FILTER = {
    # no in_force / legal_status constraints; Stage 7 labeling takes over
    # the job of saying which text governed when.
}

# Sources that are not law, and that the default filter therefore hides. A question that
# NAMES one of them ("what wage does the CPD report say?") is asking for that document, so
# its chunks are let in beside the law in force, for that query only. The match is on the
# question as asked, never on an LLM rewrite, and Stage 7 labels the text as not law.
NAMED_SOURCES = {
    "revision_of_the_minimum_wage_of_rmg_workers_in_2023":
        r"\bCPD\b|centre for policy dialogue|সিপিডি|সি\.\s?পি\.\s?ডি",
    "report_of_the_committee_on_freedom_of_association":
        r"\bILO\b|committee on freedom of association|আইএলও",
    "legal_500_bangladesh": r"\blegal\s*500\b",
}


def named_source_docs(query):
    """Documents the question asks for by name (see NAMED_SOURCES)."""
    return [doc for doc, pattern in NAMED_SOURCES.items() if re.search(pattern, query or "", re.I)]


# Dense-only until the sparse upgrade lands. When sparse exists (BGE-M3 lexical
# weights in Qdrant named vectors), Stage 2 produces a second list per variant
# and Stage 3 fuses across both — no downstream change.
SPARSE_AVAILABLE = False   # TODO: flip when Qdrant sparse index exists

# ---------------------------------------------------------------------------
# Stage 3 — RRF fusion
# ---------------------------------------------------------------------------
RRF_K = 60                # standard constant: score = sum(1 / (k + rank))
FUSED_POOL_CAP = 30       # cap the fused pool before Stage 4 (enough to
                          # survive dedup + reranking with a real final-k,
                          # small enough to keep the cross-encoder cheap)

# ---------------------------------------------------------------------------
# Stage 4 — Retrieval-time dedup
# ---------------------------------------------------------------------------
# Retrieval-time near-dup threshold — SEPARATE from ingestion's 0.92.
# The population is different (fused-pool candidates, not the whole corpus),
# and the purpose is different (per-query slot conservation, not corpus cleanup).
# This is a tunable to be set and swept against the test set's duplicate-rate
# metric; start conservative.
RETRIEVAL_NEAR_DUP_THRESHOLD = 0.92   # TODO: tune against test set

# Reuse ingestion's authority ranking (official_gazette > ... > advocacy).
# Imported from ingestion.doc_metadata or ingestion.deduplicator — do NOT
# re-declare it here. The ranking is the same; the application is per-query.

# Hard guard (inherited from ingestion): never collapse a pair across a
# different text_layer or source_act. A base provision and its amendment overlay
# are near-identical by construction, and Stage 7 exists to surface both with
# labels. If this stage collapsed them, it would destroy the overlay rule.

# ---------------------------------------------------------------------------
# Stage 5 — Reranking
# ---------------------------------------------------------------------------
FINAL_K = int(_os.environ.get("RETRIEVAL_FINAL_K", "5"))   # final top-k handed to generation
                          # (after rerank, and after MMR if applied). Env override for the
                          # ablation: the 2026-12-04 run showed the wage row at RRF rank 11.
if FINAL_K < 1:
    raise ValueError("RETRIEVAL_FINAL_K must be at least 1, got %d" % FINAL_K)

# Search the original query as well as the Stage 1 variants. With expansion on, the variants
# are the model's rewrites only, so the question as asked is never searched. The design says
# variants "widen the net", which reads as adding to the original, not replacing it.
SEARCH_ORIGINAL = _os.environ.get("RETRIEVAL_SEARCH_ORIGINAL", "0").strip().lower() in ("1", "true", "yes", "on")

# Reranker scores against the ORIGINAL query (not the expanded variants).
# The variants exist to widen the net; the reranker judges relevance to what
# the user actually asked.

# Fallback: if the reranker cannot be loaded, the RRF order stands and
# reranker="fallback_rrf" goes in the trace. Retrieval never hard-fails
# because an optional re-scorer is down.

# ---------------------------------------------------------------------------
# Stage 5b — Optional MMR (conditional, not default)
# ---------------------------------------------------------------------------
MMR_LAMBDA = 0.6          # diversity vs relevance tradeoff
                          # (against BGE-M3 dense vectors already computed
                          # in Stage 2 — do not recompute)

# MMR runs ONLY if Stage 1 flagged the query multi_aspect. On a single-aspect
# legal question, MMR can reduce precision by demoting the most relevant chunk
# for diversity that wasn't needed. This conditional trigger is itself an eval
# item: measure (a) how often the flag fires and whether correctly, and
# (b) the precision cost MMR would have imposed on single-aspect queries had
# it run — that delta is the ablation row that justifies keeping it off by
# default.

# ---------------------------------------------------------------------------
# Stage 6 — Parent/table resolution
# ---------------------------------------------------------------------------
# Token budgeting: assemble parents ordered by rerank score, include WHOLE
# parents until the budget is reached, mark any overflow parent as truncated
# IN ITS LABEL so generation knows the text is partial — never silently cut.
# The exact budget is a tunable the eval harness sweeps (against the target
# LLM's context window). Start with a reasonable value; the doc leaves the
# exact number open as a flagged follow-up.
PARENT_TOKEN_BUDGET = 4000   # TODO: tune against target LLM context window

# Parent store location: parent_store.json written by ingestion Stage 4,
# keyed by the same IDs the child index points at. Path is relative to the
# project root (the orchestrator is run from the project root, like
# ingestion/run_pipeline.py).
PARENT_STORE_PATH = os.path.join(_icfg.OUT_DIR, "parent_store.json")   # the same folder ingestion writes

# Table parent = full structured table_json (the LLM reasons over clean
# row/column data, never the flattened summary that got embedded).

# ---------------------------------------------------------------------------
# Stage 7 — Overlay vs. base resolution
# ---------------------------------------------------------------------------
# Explicit label strings attached to chunks for the generation prompt.
# The label pair follows the OVERLAY's legal_status — never assume "pending".
#   ratified overlay (the 2026 Amendment Act): the amendment is settled law and
#     the base chunk is the text it changed.
#   pending overlay (an unratified ordinance): the overlay is operative but not
#     settled, and the base is the last settled text.
LABEL_OVERLAY_RATIFIED = "[current text — enacted amendment]"
LABEL_BASE_AMENDED = "[earlier text — amended by a later Act]"
LABEL_OVERLAY_PENDING = "[current text — ratification pending]"
LABEL_BASE_SETTLED = "[settled law since 2018]"
LABEL_OVERLAY_OTHER = "[amendment text — status unverified]"
LABEL_BASE_OTHER = "[base text — an amendment covers this provision]"

# Text that no pair explains, but that must never read as current law.
LABEL_SUPERSEDED = "[superseded — earlier text of the Act, no longer in force]"
LABEL_NOT_LAW = {   # by source_type
    "policy_advocacy": "[not law — policy research report; its proposals are not the legal wage]",
    "secondary_legal_guide": "[not law — secondary legal guide]",
    "international_oversight": "[not law — international oversight report]",
}


def standalone_label(metadata):
    """The label a passage carries because of what it IS, paired or not ("" for law in force)."""
    if metadata.get("text_layer") == "historical_base" or metadata.get("legal_status") == "superseded":
        return LABEL_SUPERSEDED
    return LABEL_NOT_LAW.get(metadata.get("source_type"), "")


# Stage 7 pair completion. When an overlay chunk (an amending Act) reaches the
# final set but the base section it amends did not, pull that base section in
# so the pair can be labelled. Both sides must be shown, so this only adds.
BASE_ACT_DOC = "bangladesh_labour_act_2006_english_upto_2018"   # the Act overlays amend
BASE_ACT_NAME = "Bangladesh Labour Act, 2006"
PAIR_COMPLETION_ENABLED = _os.environ.get("RETRIEVAL_PAIR_COMPLETION", "1").strip().lower() not in ("0", "false", "no", "off")
PAIR_COMPLETION_MAX = 3          # cap on extra base sections added per query

# Overlay completion, the other direction. When a base section is retrieved and the
# amendment that changes it is not, the amendment is pulled in so the pair is labelled.
# Without this, a query that hits base s.45 alone would state the 8-week rule as current
# law. Same rule as above: it only adds, never removes.
OVERLAY_COMPLETION_ENABLED = _os.environ.get("RETRIEVAL_OVERLAY_COMPLETION", "1").strip().lower() not in ("0", "false", "no", "off")
OVERLAY_COMPLETION_MAX = 5       # cap on base sections checked for an amending overlay per query


def overlay_label_pair(overlay_legal_status):
    """Return (base_label, overlay_label) for a dual-layer pair, chosen from
    the overlay chunk's legal_status."""
    if overlay_legal_status == "ratified":
        return LABEL_BASE_AMENDED, LABEL_OVERLAY_RATIFIED
    if overlay_legal_status == "pending_ratification":
        return LABEL_BASE_SETTLED, LABEL_OVERLAY_PENDING
    return LABEL_BASE_OTHER, LABEL_OVERLAY_OTHER

# When both a consolidated_base provision and an amendment_overlay provision
# cover the same topic:
#   - do NOT discard either (the reranker may order them; this stage may not
#     drop one)
#   - tag both explicitly for the generation prompt with the labels above
#   - record the pair as dual_layer=true in the trace (both chunk ids)
#   - let evaluation measure conflict-handling directly

# Open design question (carried from RETRIEVAL_PIPELINE.md / ingestion Stage 0):
# the exact prompt template that turns these dual-labeled chunks into a coherent,
# correctly-caveated answer belongs to the GENERATION stage, not retrieval.
# Retrieval's obligation is only to keep both layers present and clearly labeled.
# Flag here so it isn't lost between "retrieval done" and "generation prompt
# designed."

# ---------------------------------------------------------------------------
# Trace
# ---------------------------------------------------------------------------
# Every query writes one JSON trace to TRACE_DIR. The trace schema is defined
# in trace.py — this file should not redefine it. This section is just a
# reminder of what the trace must carry (mirrors RETRIEVAL_PIPELINE.md):
#
#   query_id, original, variants, flags (multi_aspect / historical),
#   per-stage ranked lists (chunk_id, score, rank),
#   fusion scores, dedup decisions (collapsed pairs + why),
#   rerank scores, mmr applied?, final context set (ids + labels + parent ids),
#   dual_layer pairs, timings per stage, fallbacks triggered
#
# This is not optional instrumentation: it is the substrate the eval harness
# consumes (RAGAS context metrics from the final context set; stage-level
# ablations from the per-stage lists) and the only way to debug a wrong answer
# down to the stage that caused it.

# Dependencies are listed in requirements.txt. The BGE reranker is a HuggingFace hub model
# loaded through sentence-transformers (no separate pip package). A Qdrant client is needed
# only when the sparse upgrade lands (SPARSE_AVAILABLE).
