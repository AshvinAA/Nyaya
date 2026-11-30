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
KNOBS = ("RETRIEVAL_RERANKER_ENABLED", "RETRIEVAL_PAIR_COMPLETION")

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
        "what": "Stage 7 base-section completion off",
    },
}
