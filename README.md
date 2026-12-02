# Nyaya

**A voice-first RAG system for Bangladesh's Readymade Garment (RMG) workers — and a technical demonstration of a properly-engineered, rigorously-evaluated retrieval-augmented generation pipeline.**

---

## The Problem

RMG factory jobs in Bangladesh are legally free to apply for, but middlemen (*dalals*) routinely extort workers at the factory gate — demanding bribes of several thousand taka just to get an application in front of HR, or lying about starting wages to pocket the difference.

This preys specifically on workers who can't verify the truth for themselves: no smartphone, no internet access, no way to check what the law actually says or what a factory is actually hiring for. Existing job platforms assume exactly the digital literacy and access that the most vulnerable rural migrant workers don't have.

## The Solution

A worker calls a toll-free number from any basic phone and speaks in natural, colloquial Bangla. The system:

1. **Understands intent** — distinguishing a legal question (*"is this fee legal?"*) from a job search (*"who's hiring lockstitch operators in Gazipur?"*), or both at once.
2. **Answers legal questions with grounded, citable accuracy** — retrieving the actual relevant clause from Bangladesh's Labour Act, Labour Rules, and wage gazettes, rather than generating a plausible-sounding but unverified answer.
3. **Connects workers directly to verified, compliant factories** — bypassing the gatekeeper entirely by pushing the worker's information straight to a named factory HR contact once an interview is confirmed, removing the gate-fee leverage point altogether.

The core mechanism is **removing information asymmetry**: a dalal's power comes entirely from being the only accessible source of information a worker has. Nyaya makes the legal wage, the real hiring process, and a legitimate point of contact something any worker can access directly, for free, from anywhere.

## What This Project Is Right Now

This is explicitly scoped as a **demo and proof-of-pipeline**, not a production deployment. The goal is to prove two things simultaneously:

- **The impact claim** — that an AI pipeline like this can meaningfully attack a real, large-scale socioeconomic problem in Bangladesh: not by replacing enforcement or policy, but by giving workers direct, verifiable access to information and a legitimate hiring channel that currently exists only through corrupt intermediaries.
- **The technical claim** — that this is a properly engineered, rigorously evaluated RAG system, not a thin wrapper around an LLM call. Every architectural decision exists because the corpus demanded it: legally consequential numeric tables, law that is actively amended and contested, and a real register gap between written legal English/Bangla and spoken colloquial Bangla.

The two claims reinforce each other rather than compete — the corpus is genuinely messy and high-stakes in exactly the ways that justify the pipeline's engineering, not as a checklist of impressive-sounding techniques.

⚠️ **Ingestion is built and has run on the full corpus. Retrieval is built but has not been evaluated. Generation and evaluation do not exist yet.** See [Current implementation status](#current-implementation-status) for the honest breakdown — it is the most accurate section of this README.

## Architecture

The corpus is real primary sources in `docs/`: the Bangladesh Labour Act 2006 (English, up to the 2018 amendments), the same Act's English text as of September 2015 (historical), the Bangladesh Labour (Amendment) Act 2026 (Bangla gazette), the Labour Rules 2015 (unofficial English translation), the December 2023 garments minimum-wage gazette (Bangla), two further gazette files (2021 and 2025), the Legal 500 Bangladesh employment guide, the ILO Committee on Freedom of Association report, and the CPD 2023 RMG wage-revision report. The EPZ Labour Act 2019 and a 2024 increment notice appear in the metadata registry, but there is no file for them in `docs/`.

> **Corpus correction (2026-11-12).** Earlier versions of this README described a "2015 wage gazette" and a "2025 amendment ordinance" in the corpus; neither was there (three files had been misidentified). The 2025 Ordinance has been replaced by the 2026 Amendment Act, which is now the `amendment_overlay` with `legal_status: ratified`. Mentions of the "2025 Ordinance" and `pending_ratification` below describe the original design and should be read as "the amendment overlay". The 2026 Act and the 2023 wage gazette have no usable text layer, so they are indexed from hand transcriptions in `docs/transcriptions/`. Those were transcribed on 2026-11-18, and every page was re-checked against its image on 2026-11-29. A human proofread is still pending.

The full pipeline is designed across two architecture documents, and each stage is implemented only where this repo says so:

| | Document | Status |
|---|---|---|
| Ingestion (Stages 0–7) | [INGESTION_PIPELINE.md](INGESTION_PIPELINE.md) | **Stages 1–7 implemented end to end** |
| Retrieval (Stages 1–7 + orchestrator) | [RETRIEVAL_PIPELINE.md](RETRIEVAL_PIPELINE.md) | **Implemented in `retrieval/`; not yet evaluated** |
| Generation (grounded answer + deterministic checks) | [`generation/`](generation/) | **Implemented and unit-tested with a fake model; not yet run on the gold set** |
| Evaluation (RAGAS + LangSmith + ablation table) | (spec lives inside the two docs above) | **Gold set (8 queries), filter/gold checks, grounding checks and ablation runner written; first retrieval-only run recorded (Stage 1 skipped); no expansion or generation numbers yet** |

### Ingestion — what actually runs today

One module per stage, driven by [`ingestion/run_pipeline.py`](ingestion/run_pipeline.py):

- **Stage 1 — content-type routing.** Every PDF page is classified (prose / table / mixed / empty / *visual_routing_required*) **before any chunking happens**. Bangla-gazette pages whose text extraction collapses into garbage (transliterated junk, repeated glyph spam, legacy Bijoy-font mojibake) are caught by statistical heuristics and flagged for manual handling instead of being silently ingested. Gazette mastheads are extracted as `kind=front_matter` blocks with `retrievable: false` — document identity feeds document-level metadata and is never an answer candidate.
- **Stage 2a — hierarchical prose chunking.** Walks the legal document's own structure (Chapter → Section → Sub-section → Clause → proviso), never cutting across a clause boundary. Documents without legal numbering fall back to sentence grouping with a token cap and overlap. Bare headings below a minimum token count (12) merge *forward* into the next node, never standing alone as useless candidates.
- **Stage 2b — structured table extraction.** Tables become structured JSON (col/row labels, coerced numeric cells, caption capture) — never flattened prose. Each table gets a rule-based natural-language summary: **the summary is what gets embedded, the JSON is what the LLM would reason over**. Unreadable grids retry once with text-strategy settings, then quarantine to the manual-review queue — never the index.
- **Stage 3 — structural validation gate.** Section-number continuity, hierarchy integrity (no parentless leaves, no double parents), header/footer pollution, empty-header and flattened-cell table checks, non-empty node IDs. A silently mis-parsed chunk is treated as more dangerous than an obviously crude one, so a document that fails the gate is **blocked from the index**, loudly, not quietly ingested wrong.
- **Stage 4 — parent-child indexing.** Small, precise children are embedded and searched; their full parent sections (all of Section 23, including the misconduct exceptions that qualify the compensation right in 23(3)) are what the LLM actually reasons over. Oversized leaves become their own parent with split-sibling children; everything is keyed by shared IDs in `parent_store.json`.
- **Stage 5 — metadata tagging.** Every chunk carries `source_act`, `source_type`, `text_layer`, `legal_status`, `in_force`, `authority_rank`, `translation_status`, `section_path`, `topic_tags`, `effective_date` — the fields semantic similarity alone can't express. This is the machinery that can always tell the actual wage gazette from CPD's *proposed* wages, and ratified law from the pending-ratification 2025 Ordinance (`in_force: true` + `legal_status: pending_ratification` — two separate facts, never collapsed).
- **Stage 6 — deduplication.** Exact-hash dedup + near-dup via embedding similarity (threshold 0.92, small cached MiniLM scorer), resolved by authority ranking: `official gazette > official translation > reputable secondary > advocacy`. Losers are demoted/cross-referenced (`retrievable: false`, `superseded_by`), never deleted. The pass **refuses to merge anything across a different `text_layer` or `source_act`** — dedup removes noise, version filtering is a separate concern, and the base-text vs. 2025-overlay distinction survives by construction.
- **Stage 7 — embedding & index write.** Every child is embedded with **context injection**: the hierarchical path prefix becomes part of the embedding vector, never part of the generation text — the LLM never sees the prefix as if it were law. Model: **BGE-M3** (dense, 1024-dim). Rebuilt from scratch on every run, never incrementally stale.

The metadata registry in `ingestion/doc_metadata.py` is the code-side implementation of Stage 0's *layering rule*: the 2025 Ordinance enters as a `text_layer: amendment_overlay` chunk set, tagged `legal_status: pending_ratification` — designed so retrieval surfaces overlay and base **together with explicit labels**, never silently picks one. A physical consolidated base text has not been built yet (see status below).

📄 Full architecture decisions and rationale: [INGESTION_PIPELINE.md](INGESTION_PIPELINE.md) · implementation details: [`ingestion/README.md`](ingestion/README.md)

### Retrieval — implemented, not yet evaluated

[RETRIEVAL_PIPELINE.md](RETRIEVAL_PIPELINE.md) specifies the full retrieval architecture: multi-query expansion (colloquial-Bangla → formal-legal-English register bridging) → hybrid dense+sparse search with `in_force`/`legal_status` metadata pre-filtering → reciprocal rank fusion → retrieval-time dedup (distinct from the ingestion-time dedup, with the same hard cross-layer guard) → BGE-Reranker-v2-M3 reranking against the *original* query → conditional MMR for genuinely multi-aspect queries → parent/table resolution → overlay-vs-base dual-labeling, never silent conflict resolution. Every query produces a per-stage JSON trace as the evaluation substrate, and every stage has a defined, loudly-logged fallback ("convenience features may degrade; legal-applicability filters may not").

**The code is in [`retrieval/`](retrieval/), one module per stage.** [`retrieval/orchestrator.py`](retrieval/orchestrator.py) wires them into `retrieve(query) -> (context_set, trace)`, and [`retrieval/cli.py`](retrieval/cli.py) runs one query and writes its trace to `retrieval_traces/`. Where it differs from the document: Stage 1 calls the hosted Gemini API by default (Ollama `llama3.2` is the fallback), and Stage 5 runs the BGE reranker. The index is still dense-only Chroma. The sparse half of the hybrid design (BGE-M3's learned lexical weights in Qdrant named vectors — *not* BM25) is not built; the retrieval design swaps it in without changing downstream code. Nothing has been scored against the gold set yet.

### Cross-lingual design (planned)

The legal corpus is ingested in English (official translations where they exist). The live path will be Bangla input → multi-query expansion against the English corpus → English retrieval → the LLM reasons over English context and generates directly in Bangla — no English-then-translate hop — guarded by a number/entity-preservation check, since wage figures surviving a cross-lingual generation step is the single data point that matters most.

## Current implementation status

The honest audit, verified against the code and the artifacts of a real run in `ingestion_output/`:

**✅ Working end to end — ingestion Stages 1–7.** The `ingestion/` package (14 modules, one per stage) runs the full corpus through routing, dual-path chunking, the validation gate, parent-child indexing, metadata tagging, authority-resolved dedup, and BGE-M3 embedding into Chroma. The Kaggle build's `index_manifest.json` shows **7,813 children in → 6,980 indexed** (833 excluded), 1024-dim BGE-M3 on CUDA, Chroma collection `nyaya_children`, flat filterable metadata. `dedup_report.json` attributes all 833 exclusions to exact-hash duplicates (0 near-duplicates at threshold 0.92). `validation_report.json` covers 10 documents, none blocked by the gate. These output folders are gitignored, so they exist only on the machine that holds the downloaded build.

**⚠️ Partially implemented:**
- **Stage 0 (corpus consolidation)** exists only as the code-side metadata registry (`text_layer`, `legal_status`, `in_force` per document), not as a physically consolidated base text. The Act with ratified amendments is represented by the English Act PDF as the base document; a true hand-consolidated merged text is not yet built.
- The **dense-only demo index** (Chroma) is short of the plan's dense+sparse hybrid target (BGE-M3 sparse in Qdrant named vectors) — acknowledged in both the ingestion and retrieval docs, deliberately structured so the upgrade changes only ingestion Stage 7.

**🧪 Implemented but not yet evaluated:**
- **Retrieval** (`retrieval/`): multi-query expansion (Gemini, Ollama fallback), dense search with metadata filters, RRF fusion, retrieval-time dedup, BGE reranking, conditional MMR, parent resolution, overlay/base pair labelling (with base-section completion, added 2026-11-28), and a JSON trace per query. Its only traces so far are four `--no-llm` smoke-test runs from the Kaggle build (2026-11-27), made before the pair-completion change. The regression scripts in `tests/` cover glyph handling, Bangla dedup and pair completion. They pass, but none of them runs retrieval end to end.
- **Voice (Bangla ASR/TTS)** — explicitly deferred until the text pipeline is solid and evaluated. Not a stretch goal; a deliberate scope line.

**❌ Not started:**
- **Generation-side evaluation (RAGAS / LangSmith)** — not integrated. The deterministic grounding checks exist (`generation/checks.py`: citations, figure and section grounding, abstention, gold checks); the conflict-handling and advocacy-vs-primary-law metrics and judge-model validation for Bangla output do not. The retrieval side has a harness: `eval/metrics.py` (filter-correctness and gold checks on traces, 18 unit tests in `tests/test_eval_metrics.py`) and `eval/run_ablation.py` (four configs). It has produced no numbers yet, because each run needs about 5 GB of free RAM.
- Factory/vacancy matching (PostgreSQL structured data) and LangGraph orchestration.

**The implemented scope is: PDFs in → validated, structure-preserving, deduplicated, metadata-tagged child chunks + parent store + vector index out (ingestion); a query in → labelled, parent-resolved context set + JSON trace out (retrieval); and that context set → a grounded, citation-checked answer out (generation, `generation/`). First gold run (retrieval only, Stage 1 skipped, 2026-12-02; see [`eval_runs/gold_run_2026-12-02_no-llm.md`](eval_runs/gold_run_2026-12-02_no-llm.md)): the index rebuilds on Kaggle and every gold trace passes the filter and index checks, but the 12,500 minimum-wage figure is not in the retrieved context for the wage queries, and the 2026-amendment query does not pair the gold section (s.45). Stage 1 expansion and generation are not yet measured: the Gemini free-tier daily quota for this key was exhausted on 2026-12-02.** Everything described in the problem and solution sections above is the target this pipeline is being built toward, in that order.

## Tech stack

As actually used in code (`requirements.txt`), with planned-but-not-yet-integrated pieces marked:

**Implemented today:** Python 3 + LangChain community connectors · `pdfplumber` (extraction, table detection) · `sentence-transformers` (BGE-M3 for Stage 7 embeddings; MiniLM as the dedup scorer and the loud fallback embedder) · `langchain-chroma`/`chromadb` (dense-only vector store, collection `nyaya_children`) · `langchain-text-splitters` (token-cap fallback) · `langchain-huggingface` · `python-dotenv` · Gemini API for Stage 1 expansion (stdlib `urllib`, so no extra package; `gemini-3.6-flash` by default) · BGE-Reranker-v2-M3 for Stage 5 via `sentence-transformers` · optional local Ollama client with `langchain-ollama` (fallback chat model: **`llama3.2` — the current dev stand-in, deliberately weak at Bangla; already flagged in the retrieval docs as the riskiest LLM-dependent step**).

**Designed, not yet integrated:** Qdrant (sparse named vectors for the dense+sparse hybrid) · a generation LLM (Groq Llama 3.3 70B per the plans; nothing calls it yet) · LangGraph (orchestration) · PostgreSQL (factory/vacancy structured data) · Groq Whisper (ASR) + TTS · RAGAS + LangSmith (evaluation).

## Setup / how to run

Ingestion and retrieval run from the command line. Evaluation and generation do not exist yet.

```bash
# 1. Create and use a Python venv
python -m venv venv
source venv/Scripts/activate          # Git Bash / Windows: venv/Scripts/python

# 2. Install pinned dependencies
venv/Scripts/python -m pip install -r requirements.txt

# 3. Stage 1 query expansion (retrieval only). Default: put GEMINI_API_KEY in .env.
#    Fallback: set RETRIEVAL_EXPAND_PROVIDER=ollama, then run `ollama pull llama3.2`

# 4. Run the ingestion pipeline end to end, from the project root
venv/Scripts/python ingestion/run_pipeline.py            # demo: 30 pages/doc
venv/Scripts/python ingestion/run_pipeline.py --full     # whole corpus
venv/Scripts/python ingestion/run_pipeline.py --stages 123   # skip parents/dedup/embed
venv/Scripts/python ingestion/run_pipeline.py --no-embed # chunks only, no vector DB
venv/Scripts/python ingestion/run_pipeline.py --strict   # Stage 3: review items block docs
```

```bash
# 5. Retrieval: one query end to end; trace written to retrieval_traces/<query_id>.json
venv/Scripts/python -m retrieval.cli "<query>" --query-id q0001
venv/Scripts/python -m retrieval.cli "<query>" --no-llm   # skip Stage 1 expansion
```

**Memory caveat.** Stage 2 loads BGE-M3 (fp32, ~2.3 GB) to embed the query, and Stage 5 loads the BGE reranker (~2.3 GB); both stay loaded in one process. On the 8 GB laptop, with the browser and editor open, the process crashed with a segfault while loading BGE-M3 on 2026-11-29 (about 1.1 GB free). Run retrieval where about 5 GB is free, or on Kaggle. `RETRIEVAL_RERANKER_ENABLED=0` skips only the reranker.

Outputs land in `ingestion_output/` (per-stage JSON reports: routing, prose chunks, extracted tables, quarantine flags, doc metadata, validation, parent store, dedup audit, index manifest) and the Chroma index under `db/chroma_db/`. Retrieval traces go to `retrieval_traces/`. None of these folders is tracked by git; they came from the Kaggle build's downloaded zip (2026-11-27).

 The single-file predecessor (`legacy/ingestion_stage1_2.py`) is kept for reference only — superseded by the `ingestion/` package.

## Roadmap

Grounded in the actual gaps found in the audit, in dependency order:

1. **Finish the test query set.** The 8 queries now cover the eight categories in the plans (table/numeric, register-gap, single-provision, multi-aspect and its single-aspect control, historical, dual-layer/overlay, advocacy-vs-primary-law). A human proofread is still pending.
2. **Run the 8 gold queries through retrieval** — done for Stages 2–7 with Stage 1 skipped (2026-12-02, Kaggle). Still to do: the same run with Stage 1 expansion on (needs `eval/expansion_cache.json` built with a Gemini model, see `retrieval/precompute_expansions.py`). Read each trace down to the stage that decides the result.
3. **Add the evaluation harness** (RAGAS core metrics + the custom metrics RAGAS can't cover + LangSmith trace inspection), with the config-object ablation mechanism — measure every stage, not assume it; validate the RAGAS judge itself on Bangla output before trusting any Bangla ablation row.
4. **Stand up the sparse half of hybrid search** (BGE-M3 lexical weights in Qdrant named vectors) when dense-only recall on the test set falls short — retrieval code is designed to absorb it with no downstream change.
5. **Generation stage** — built in `generation/` (prompt, grounding checks, CLI). The dual-layer prompt wording (`SYSTEM_PROMPT` rule 4) still needs gold-set results before it can be judged.
6. **Hand-consolidate the base text** (Act + ratified amendments) so Stage 0 stops living only in the metadata registry.
7. **Only then: voice.** Bangla ASR/TTS layered on top of a pipeline that is already independently validated on text — the plan's deliberate deferral, not an oversight.
8. Factory/vacancy structured matching (PostgreSQL) and the direct-to-HR application path — the part of the concept that removes the dalal's leverage entirely.

## Scope note

**This is a demo and proof-of-pipeline, not production software and not legal advice.** Ingestion is real and working; retrieval is built but unevaluated; evaluation, generation, and voice are pending. The amendment overlay's legal status is recorded explicitly in the ingestion metadata (`legal_status`), so any future generation can say which text is operative and whether it is settled law. Workers facing live disputes should be routed to human/NGO support.
