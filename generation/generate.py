"""
Generation step: context set in, checked answer out.

generate(query, context_set, llm) makes one chat call. It does not talk to the
retrieval pipeline and does not touch the network itself. The chat client is
passed in, so tests use a fake and the CLI passes the hosted Gemini client.

Result (always returned, never raised for a bad model reply):
  status        "ok" | "malformed_output" | "no_passages" | "retrieval_failed"
  query         the question as asked
  answer        the answer text, or None when the reply was malformed
  abstain       the model's own abstention flag, or None
  passages      alias -> chunk_id, label, section numbers, source (no full text)
  checks        output of checks.run_checks(), or None
  model         model name when the client reports one
  raw_reply     the reply text exactly as received, for inspection
"""

from typing import Any, Dict, List, Optional

from generation import checks as checks_mod
from generation import prompt as prompt_mod


def _public_passage(p: Dict[str, Any]) -> Dict[str, Any]:
    """The passage record minus the full text: that stays in the prompt, not the trace."""
    return {
        "alias": p["alias"],
        "chunk_id": p["chunk_id"],
        "label": p["label"],
        "section_numbers": p["section_numbers"],
        "source_act": p["source_act"],
        "legal_status": p["legal_status"],
        "in_force": p["in_force"],
        "text_chars": len(p["text"]),
    }


def retrieval_failed(query: str, error: str, model: Any = None) -> Dict[str, Any]:
    """The result when retrieval crashed. Not an abstention: nothing was searched, so
    "the law does not address this" would be a false statement about the law."""
    return {
        "status": "retrieval_failed",
        "query": query,
        "answer": None,
        "abstain": None,
        "error": error,
        "passages": {},
        "checks": None,
        "model": model,
        "raw_reply": None,
    }


def generate(
    query: str,
    context_set: List[Dict[str, Any]],
    llm: Any,
) -> Dict[str, Any]:
    passages = prompt_mod.build_passages(context_set)
    model_name = getattr(llm, "model", None)

    if not passages:
        # Nothing retrieved: the honest answer is to say so, without calling the model.
        return {
            "status": "no_passages",
            "query": query,
            "answer": None,
            "abstain": True,
            "passages": {},
            "checks": None,
            "model": model_name,
            "raw_reply": None,
        }

    messages = [
        {"role": "system", "content": prompt_mod.SYSTEM_PROMPT},
        {"role": "user", "content": prompt_mod.user_prompt(query, passages)},
    ]
    reply = llm.invoke(messages)
    raw = getattr(reply, "content", reply)

    try:
        parsed = checks_mod.parse_reply(raw)
    except ValueError as exc:
        return {
            "status": "malformed_output",
            "query": query,
            "answer": None,
            "abstain": None,
            "error": str(exc),
            "passages": {p["alias"]: _public_passage(p) for p in passages},
            "checks": None,
            "model": model_name,
            "raw_reply": raw,
        }

    checks = checks_mod.run_checks(parsed["answer"], passages, parsed["abstain"])
    # The citation check above works on aliases. Translate the cited aliases to
    # chunk ids so the trace can be joined to the retrieval trace and the gold set.
    checks["cited_chunk_ids"] = [
        next((p["chunk_id"] for p in passages if p["alias"] == a), None)
        for a in checks["cited_aliases"]
    ]
    return {
        "status": "ok",
        "query": query,
        "answer": parsed["answer"],
        "abstain": parsed["abstain"],
        "passages": {p["alias"]: _public_passage(p) for p in passages},
        "checks": checks,
        "model": model_name,
        "raw_reply": raw,
    }
