"""
============================================================================
 Nyaya - retrieval evaluation :: ablation configs
============================================================================
 Each entry switches one thing off (or changes one thing) relative to the
 full pipeline, so run_ablation.py can measure what that stage contributes.

 Only switches that exist today are listed. The eval README also asks for
 "MMR forced on/off" and "Stage 6 bare children to LLM"; those need code
 switches in retrieval/ that do not exist yet, so they are not listed here.

 Each config's "env" is applied in its own child process, because
 retrieval/config.py reads its environment variables at import time.
============================================================================
"""

# Every environment variable any config may set. The worker clears all of them
# first, so a value exported in the parent shell cannot leak into the baseline.
KNOBS = ("RETRIEVAL_RERANKER_ENABLED", "RETRIEVAL_PAIR_COMPLETION",
         "RETRIEVAL_OVERLAY_COMPLETION", "RETRIEVAL_RERANK_QUERY",
         "RETRIEVAL_SEARCH_ORIGINAL", "RETRIEVAL_FINAL_K")

CONFIGS = {
    "baseline": {
        "env": {},
        "use_llm": True,
        "what": "full pipeline, as shipped",
    },
    "no_expansion": {
        "env": {},
        "use_llm": False,
        "what": "Stage 1 off: the original query is the only variant (no LLM call)",
    },
    "no_reranker": {
        "env": {"RETRIEVAL_RERANKER_ENABLED": "0"},
        "use_llm": True,
        "what": "Stage 5 off: RRF order goes straight to the final k",
    },
    "no_pair_completion": {
        "env": {"RETRIEVAL_PAIR_COMPLETION": "0"},
        "use_llm": True,
        "what": "Stage 7 overlay-to-base completion off",
    },
    "no_overlay_completion": {
        "env": {"RETRIEVAL_OVERLAY_COMPLETION": "0"},
        "use_llm": True,
        "what": "Stage 7 base-to-overlay completion off (a base section keeps no amending overlay)",
    },
    "rerank_variants_max": {
        "env": {"RETRIEVAL_RERANK_QUERY": "variants_max"},
        "use_llm": True,
        "what": "Stage 5 scores each candidate against the original query and every Stage 1 variant, keeping the max",
    },
    "rerank_english_max": {
        "env": {"RETRIEVAL_RERANK_QUERY": "english_max"},
        "use_llm": True,
        "what": "Stage 5 scores against the original query and the Latin-script Stage 1 variants, keeping the max",
    },
    "search_original": {
        "env": {"RETRIEVAL_SEARCH_ORIGINAL": "1"},
        "use_llm": True,
        "what": "Stage 2 searches the original query as well as the Stage 1 variants",
    },
    "final_k_10": {
        "env": {"RETRIEVAL_FINAL_K": "10"},
        "use_llm": True,
        "what": "final top-k of 10 instead of 5",
    },
    "search_original_no_reranker": {
        "env": {"RETRIEVAL_SEARCH_ORIGINAL": "1", "RETRIEVAL_RERANKER_ENABLED": "0"},
        "use_llm": True,
        "what": "search the original too, and no reranker (RRF order to final k)",
    },
    "final_k_10_no_reranker": {
        "env": {"RETRIEVAL_FINAL_K": "10", "RETRIEVAL_RERANKER_ENABLED": "0"},
        "use_llm": True,
        "what": "final top-k of 10 and no reranker (RRF order)",
    },
}
