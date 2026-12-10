# Nyaya

**A voice-first retrieval-augmented generation system that gives Bangladesh's garment workers direct access to their legal rights and a legitimate hiring route.**

[![Status](https://img.shields.io/badge/status-demo%20%2F%20proof--of--pipeline-orange)](#current-status)
[![Ingestion](https://img.shields.io/badge/ingestion-working-brightgreen)](#ingestion)
[![Retrieval](https://img.shields.io/badge/retrieval-built%2C%20not%20yet%20evaluated-yellow)](#retrieval)
[![Python](https://img.shields.io/badge/python-3-blue)](#setup)
[![License](https://img.shields.io/badge/license-TBD-lightgrey)](#license)

> Nyaya (*ন্যায়*) means "justice" in Bangla.

---

## Contents

- [The problem](#the-problem)
- [How it works](#how-it-works)
- [Architecture](#architecture)
- [Current status](#current-status)
- [Tech stack](#tech-stack)
- [Setup](#setup)
- [Roadmap](#roadmap)
- [Scope and disclaimer](#scope-and-disclaimer)

---

## The problem

Readymade garment (RMG) jobs in Bangladesh are legally free to apply for. In practice, middlemen (*dalals*) routinely extort workers at the factory gate: they demand several thousand taka just to get an application in front of HR, or they misstate starting wages and keep the difference.

The people most exposed are those who cannot check the facts for themselves. They may have no smartphone, no internet, and no way to read the law or see what a factory is actually hiring for. Existing job platforms assume the digital access these rural migrant workers often lack.

## How it works

A worker calls a toll-free number from any basic phone and speaks natural, colloquial Bangla. Nyaya:

1. **Understands intent.** It separates a legal question (*"is this fee legal?"*) from a job search (*"who's hiring lockstitch operators in Gazipur?"*), or handles both.
2. **Answers legal questions with citable accuracy.** It retrieves the actual clause from the Labour Act, the Labour Rules, and wage gazettes, rather than generating a plausible but unverified answer.
3. **Connects workers to verified factories directly.** Once an interview is confirmed, the worker's details go straight to a named HR contact, which removes the gate-fee leverage point.

The core idea is **removing information asymmetry**. A dalal's power comes from being the only accessible source of information. Nyaya makes the legal wage, the real hiring process, and a legitimate point of contact available to any worker, free, from anywhere.

### Two goals, one design

- **Impact.** Give workers verifiable access to information and a legitimate hiring channel that currently exists only through intermediaries. Nyaya does not replace enforcement or policy.
- **Engineering.** Build a rigorously evaluated RAG pipeline, not a thin wrapper around an LLM call. Each decision follows from the corpus: legally consequential numeric tables, law that is amended and contested, and a real gap between formal legal English/Bangla and spoken colloquial Bangla.

---

## Architecture

```
 Bangla query
     │
     ▼
 ┌──────────────────────┐   ┌──────────────────────────────┐
 │ 1. Query expansion   │──▶│ 2. Hybrid search             │  Colloquial Bangla → legal English
 │    (LLM, multi-query)│   │    dense, with in_force /    │
 └──────────────────────┘   │    legal_status pre-filters  │
                            └──────────────┬───────────────┘
                                           ▼
 ┌──────────────────────┐   ┌──────────────────────────────┐
 │ 4. Dedup + rerank    │◀──│ 3. Reciprocal rank fusion    │
 │    (BGE reranker,    │   └──────────────────────────────┘
 │    original query)   │
 └──────────┬───────────┘
            ▼
 ┌──────────────────────┐   ┌──────────────────────────────┐
 │ 5. Conditional MMR   │──▶│ 6. Parent resolution         │  Full section, not just the snippet
 │    (multi-aspect)    │   │    + overlay/base labelling  │
 └──────────────────────┘   └──────────────┬───────────────┘
                                           ▼
                        Context set + JSON trace  ──▶  Grounded answer (generation/)
```

The corpus lives in [`docs/`](docs/): the Bangladesh Labour Act 2006 (English, with 2018 amendments), the Act as of September 2015 (historical), the Labour (Amendment) Act 2026 (Bangla gazette), the Labour Rules 2015 (unofficial English translation), the December 2023 garments minimum-wage gazette (Bangla), two further gazettes (2021 and 2025), a Legal 500 employment guide, an ILO Committee on Freedom of Association report, and the CPD 2023 RMG wage-revision report.

> **Corpus correction (2026-11-12).** Earlier versions of this README described a "2015 wage gazette" and a "2025 amendment ordinance". Neither was in the corpus. The 2025 Ordinance has been replaced by the 2026 Amendment Act, now the `amendment_overlay` with `legal_status: ratified`. The 2026 Act and the 2023 wage gazette have no usable text layer, so they are indexed from hand transcriptions in [`docs/transcriptions/`](docs/transcriptions/). They were transcribed on 2026-11-18 and every page was re-checked against its image on 2026-11-29. **A human proofread is still pending.**

### Ingestion

Driven by [`ingestion/run_pipeline.py`](ingestion/run_pipeline.py), one module per stage:

| Stage | What it does |
|---|---|
| **1. Content-type routing** | Classifies every PDF page (prose / table / mixed / empty / visual-routing-required) before chunking. Garbled Bangla-gazette text (transliteration junk, glyph spam, legacy Bijoy mojibake) is flagged for manual handling, not silently ingested. Mastheads become `retrievable: false` front matter. |
| **2a. Hierarchical prose chunking** | Follows the document's own structure (Chapter → Section → Clause → proviso) and never cuts across a clause. Unnumbered documents fall back to token-capped sentence groups. Headings under 12 tokens merge forward. |
| **2b. Table extraction** | Tables become structured JSON with coerced numeric cells and captions. Each gets a rule-based summary, and **the summary is embedded while the JSON is what the LLM reasons over**. Unreadable grids are quarantined. |
| **3. Validation gate** | Checks section continuity, hierarchy integrity, header/footer pollution, table structure, and node IDs. A document that fails is **blocked from the index**, loudly. |
| **4. Parent-child indexing** | Small children are searched. Their full parent sections are returned to the LLM, including exceptions that qualify a right elsewhere in the same section. |
| **5. Metadata tagging** | Each chunk carries `source_act`, `legal_status`, `in_force`, `authority_rank`, `section_path`, `effective_date` and more. `in_force` and `legal_status` are kept as separate facts. For example, a ratified-but-pending Ordinance is `in_force: true` and `legal_status: pending_ratification`. |
| **6. Deduplication** | Exact-hash plus near-duplicate (cosine ≥ 0.92) removal. Conflicts resolve by authority: `official gazette > official translation > reputable secondary > advocacy`. Losers are demoted, never deleted, and nothing merges across different `text_layer` or `source_act` values. |
| **7. Embedding & index** | Embeds children with **context injection**: the hierarchy path shapes the vector but never appears in the generated text. Model: **BGE-M3** (dense, 1024-dim) into Chroma. The index is rebuilt from scratch on each run. |

The metadata registry in [`ingestion/doc_metadata.py`](ingestion/doc_metadata.py) implements the layering rule: amendments enter as an overlay alongside the base text and are surfaced with explicit labels, never silently chosen.

📄 Design rationale: [INGESTION_PIPELINE.md](INGESTION_PIPELINE.md) · Implementation: [`ingestion/README.md`](ingestion/README.md)

### Retrieval

Specified in [RETRIEVAL_PIPELINE.md](RETRIEVAL_PIPELINE.md) and implemented in [`retrieval/`](retrieval/). Every query produces a per-stage JSON trace, and every stage has a defined, loudly logged fallback. The principle: *convenience features may degrade; legal-applicability filters may not.*

[`retrieval/orchestrator.py`](retrieval/orchestrator.py) exposes `retrieve(query) -> (context_set, trace)`. [`retrieval/cli.py`](retrieval/cli.py) runs one query and writes its trace to `retrieval_traces/`.

Where the implementation differs from the design document:
- Stage 1 expansion calls the hosted Gemini API by default. A local Ollama (`llama3.2`) is the alternative provider (`RETRIEVAL_EXPAND_PROVIDER=ollama`); it is not an automatic fallback. If expansion fails, the original query is searched alone.
- The index is dense-only Chroma. The planned sparse half (BGE-M3 lexical weights in Qdrant) is not built. The downstream code is designed to take it without change.

### Cross-lingual design (planned)

The legal corpus is ingested in English, using official translations where they exist. A Bangla query is expanded against the English corpus, retrieved in English, and the LLM answers **directly in Bangla** with no English-then-translate hop. A number/entity-preservation check guards the output, because wage figures surviving generation matter most.

---

## Current status

Verified against the code and the artifacts of a real run.

| Component | Status | Notes |
|---|---|---|
| **Ingestion (Stages 1–7)** | ✅ **Working end to end** | 7,813 children in → 6,980 indexed (833 excluded as exact duplicates). 1024-dim BGE-M3 on CUDA. 10 documents, none blocked by the gate. Output folders are gitignored. |
| **Stage 0: corpus consolidation** | ⚠️ Partial | Exists as a metadata registry only. A hand-consolidated base text (Act + ratified amendments) is not built. |
| **Retrieval** | 🧪 Built, not evaluated | Expansion, dense search with filters, RRF, dedup, reranking, conditional MMR, parent resolution, overlay/base labelling, and JSON traces. Regression tests in `tests/` pass, but none runs retrieval end to end. |
| **Generation** | 🧪 Built, not run on gold set | Grounded prompt and deterministic checks in [`generation/`](generation/): citations, figure and section grounding, abstention. Tested with a fake model. |
| **Evaluation** | 🧪 Harness written, few numbers | Gold set (8 queries), `eval/metrics.py` (18 unit tests), and an ablation runner (11 configs in `eval/ablation_config.py`). |
| **Voice (Bangla ASR/TTS)** | ⏸ Deferred | A deliberate scope line, not a stretch goal. |
| **RAGAS / LangSmith** | ❌ Not started | Bangla judge validation is also outstanding. |
| **Factory matching (PostgreSQL), LangGraph** | ❌ Not started | |

### First gold run

Retrieval only, Stage 1 skipped, 2026-12-02 ([full report](eval_runs/gold_run_2026-12-02_no-llm.md)):

- The index rebuilds on Kaggle, and every gold trace passes the filter and index checks.
- **Failure:** the 12,500 minimum-wage figure is absent from the retrieved context for the wage queries.
- **Failure:** the 2026-amendment query does not pair the gold section (s.45).
- Stage 1 expansion and generation are **not yet measured**. The Gemini free-tier daily quota for this key ran out on 2026-12-02.

---

## Tech stack

**In use:** Python 3 · LangChain community connectors · `pdfplumber` (extraction, tables) · `sentence-transformers` (BGE-M3 embeddings, BGE reranker, MiniLM dedup scorer) · `chromadb` / `langchain-chroma` (vector store) · `langchain-text-splitters` · `python-dotenv` · Gemini API for expansion (stdlib `urllib`) · optional Ollama via `langchain-ollama`

**Planned:** Qdrant (sparse named vectors) · Groq Llama 3.3 70B (generation) · LangGraph (orchestration) · PostgreSQL (factory data) · Groq Whisper (ASR) and TTS · RAGAS + LangSmith (evaluation)

---

## Setup

Ingestion and retrieval run from the command line. Evaluation and generation are not yet runnable as a product.

```bash
# 1. Create a virtual environment and install pinned dependencies
python -m venv venv
venv/Scripts/python -m pip install -r requirements.txt

# 2. Add your key to a .env file in the project root
#    GEMINI_API_KEY=...
#    Or use the local fallback: RETRIEVAL_EXPAND_PROVIDER=ollama and `ollama pull llama3.2`

# 3. Build the index from the project root
venv/Scripts/python ingestion/run_pipeline.py                 # demo: 30 pages per document
venv/Scripts/python ingestion/run_pipeline.py --full          # whole corpus
venv/Scripts/python ingestion/run_pipeline.py --no-embed      # chunks only, no vector DB (parent store -> parent_store.unindexed.json)
venv/Scripts/python ingestion/run_pipeline.py --strict        # review items block documents

# 4. Ask one question; the trace is written to retrieval_traces/<query_id>.json
venv/Scripts/python -m retrieval.cli "<query>" --query-id q0001
venv/Scripts/python -m retrieval.cli "<query>" --no-llm       # skip Stage 1 expansion
```

> **Memory.** Stage 2 loads BGE-M3 (fp32, ~2.3 GB) and Stage 5 loads the BGE reranker (~2.3 GB), both in one process. On an 8 GB laptop this crashed with a segfault on 2026-11-29. Run retrieval where about 5 GB is free, or on Kaggle. `RETRIEVAL_RERANKER_ENABLED=0` disables only the reranker.

Outputs: per-stage reports in `ingestion_output/`, the Chroma index in `db/chroma_db/`, and traces in `retrieval_traces/`. None of these is tracked by git. The single-file predecessor in `legacy/` is kept for reference only.

---

## Roadmap

Ordered by dependency, from the audit:

1. **Finish the test query set.** The 8 gold queries cover the planned categories. A human proofread is pending.
2. **Run the gold queries with Stage 1 expansion on.** This needs `eval/expansion_cache.json`, built with `retrieval/precompute_expansions.py`.
3. **Build the evaluation harness.** RAGAS core metrics, custom metrics for conflicts and advocacy-vs-primary-law, LangSmith tracing, and config-level ablations. Validate the judge on Bangla output before trusting any Bangla row.
4. **Add the sparse half of hybrid search** (BGE-M3 lexical weights in Qdrant) if dense recall falls short.
5. **Tune generation** against gold-set results, including the dual-layer prompt rule.
6. **Hand-consolidate the base text** (Act + ratified amendments).
7. **Then voice.** Bangla ASR/TTS on top of a pipeline that is already validated on text.
8. **Factory matching and direct HR application.** This removes the dalal's leverage entirely.

---

## Scope and disclaimer

**This is a demo and proof-of-pipeline, not production software and not legal advice.** Ingestion works. Retrieval is built but unevaluated. Evaluation, generation, and voice are pending. The amendment's legal status is recorded in metadata (`legal_status`) so any answer can say which text is operative. Workers facing live disputes should be referred to human or NGO support.

## License

To be decided.
