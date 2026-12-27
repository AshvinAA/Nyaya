"""
============================================================================
 Nyaya - Retrieval Pipeline :: Stage 1 - Multi-query expansion
============================================================================
 WHAT THIS FILE IS ABOUT
 -----------------------
 The pipeline's single query-understanding point. The LLM rewrites the input
 query into 2-3 paraphrased variants, shifting toward the corpus's formal
 legal register — bridging the gap between how a worker phrases a question
 colloquially and how the Labour Act itself is worded.

 ONE stage, ONE structured output. Everything downstream needs from query
 understanding comes out of one JSON envelope:

   {
     "original":      "<the query as received>",
     "variants":      ["<formal-register paraphrase 1>", "...2", "...3"],
     "multi_aspect":  true | false,   # enables Stage 5b (MMR)
     "historical":    true | false    # relaxes Stage 2's filter
   }

   - multi_aspect: set when generating variants surfaces that the question has
     genuinely distinct aspects (e.g. "is this fee legal AND what's the real
     wage"). This flag conditionally enables Stage 5b — MMR must NOT run by
     default on single-aspect queries, where it hurts precision.
   - historical: set when the question is explicitly about law over time
     ("what did the law say before 2018?", "what changed in the 2026
     amendment?"). Stage 2 consumes it; nothing else in the pipeline guesses
     at history.
   - A reserved `asr` field will eventually carry transcript-cleanup signals —
     DELIBERATELY ABSENT NOW (RETRIEVAL_PIPELINE.md Flagged follow-ups).

 Model choice is a tunable (config.EXPAND_MODEL), not a given. The demo LLM is
 ollama/llama3.2 — weak at Bangla, and Bangla->formal-legal-English register
 shifting is the riskiest LLM-dependent step in this pipeline. Rewrite quality
 on the Bangla test set is a MEASURED eval item, not an assumption.

 The fallback path (defined, loud): if expansion fails (LLM unavailable or
 malformed JSON), run with the original query as the sole variant; all flags
 false. The filter stays default-STRICT — never widen legality filters on a
 degraded run. Logged in the trace, never silent.

 Deferred for later: once real ASR is in the loop, this stage may also need to
 absorb transcript-cleanup duties (garbled numbers, dialect normalization)
 before expansion. Not needed now — typed/clean text input only.

 Used by: orchestrator.py (Stage 1 of the retrieve() flow).

 Objective of this file: take a query string and return the Stage 1 envelope
 (variants + flags), with the fallback, with trace entries for the variants,
 flags, and any fallback triggered. This is the only place query intent is
 interpreted — Stages 2-7 consume the envelope, never re-guess.
============================================================================
"""

import hashlib
import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from retrieval import config as cfg

logger = logging.getLogger("retrieval.stage1")

_GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
_GEMINI_ATTEMPTS = 6            # tries for a transient 503, a short 429, or a network error
_GEMINI_MAX_WAIT_S = 60         # longest single wait between tries
_GEMINI_DAILY_QUOTA_S = 120     # a 429 that asks us to wait longer is a quota, not a rate limit


class GeminiQuotaExhausted(RuntimeError):
    """A 429 that will not clear in minutes (the free-tier daily cap). Retrying cannot
    help, so it is raised at once, with the reset delay in the message."""


def _gemini_error_info(raw: str) -> Dict[str, Any]:
    """Retry delay (seconds) and quota ids from a Gemini error body, when present."""
    info: Dict[str, Any] = {"retry_s": None, "quota": ""}
    try:
        err = json.loads(raw).get("error", {})
    except (ValueError, AttributeError):
        return info
    for detail in err.get("details", []) or []:
        kind = str(detail.get("@type", ""))
        if kind.endswith("RetryInfo"):
            try:
                info["retry_s"] = float(str(detail.get("retryDelay", "")).rstrip("s"))
            except ValueError:
                pass
        if kind.endswith("QuotaFailure"):
            for violation in detail.get("violations", []) or []:
                info["quota"] += " %s %s" % (violation.get("quotaId", ""), violation.get("quotaMetric", ""))
    return info


class _Reply:
    """Minimal stand-in for a LangChain chat response: only .content is used."""

    def __init__(self, content: str) -> None:
        self.content = content


def gemini_generate(model: str, body: Dict[str, Any], timeout_s: int = 60) -> Dict[str, Any]:
    """POST one generateContent request and return the parsed JSON payload.

    The one place where every Gemini call (expansion, generation, judge, voice) gets its retry
    policy: a daily-quota 429 fails at once (GeminiQuotaExhausted), a short 429 waits the
    server's RetryInfo delay, a 503 backs off, and network errors and timeouts are retried.
    The key is read from GEMINI_API_KEY (environment, then .env) and is never logged.
    """
    key = _gemini_api_key()
    req = urllib.request.Request(
        _GEMINI_ENDPOINT.format(model=model),
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
        method="POST",
    )
    payload = None
    for attempt in range(_GEMINI_ATTEMPTS):
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            info = _gemini_error_info(raw)
            retry_s = info["retry_s"]
            # A daily-quota 429 cannot clear within this run: fail now, say when it resets.
            if exc.code == 429 and ("PerDay" in info["quota"] or (retry_s or 0) > _GEMINI_DAILY_QUOTA_S):
                raise GeminiQuotaExhausted(
                    "Gemini daily quota exhausted for %s; it resets in about %d s"
                    % (model, int(retry_s or 0))
                ) from exc
            # A short 429, or a 503 "high demand", is transient: wait and retry.
            if exc.code in (429, 503) and attempt + 1 < _GEMINI_ATTEMPTS:
                time.sleep(min(retry_s or 5 * 2 ** attempt, _GEMINI_MAX_WAIT_S))
                continue
            raise RuntimeError("Gemini HTTP %d: %s" % (exc.code, raw[:300])) from exc
        except (urllib.error.URLError, OSError) as exc:  # network failure or timeout
            if attempt + 1 < _GEMINI_ATTEMPTS:
                time.sleep(min(5 * 2 ** attempt, _GEMINI_MAX_WAIT_S))
                continue
            raise RuntimeError("Gemini network error: %s" % exc) from exc
    return payload


class GeminiChat:
    """Hosted Gemini chat model with the same .invoke(messages) shape as ChatOllama.

    Uses the REST API via the standard library (no extra dependency). The key is read from
    GEMINI_API_KEY (a .env file is loaded if python-dotenv is present). Any failure is raised;
    expand_query() catches it and records a Stage 1 fallback, so retrieval degrades loudly.
    """

    def __init__(self, model: str, timeout_s: int = 60) -> None:
        self.model = model
        self.timeout_s = timeout_s

    def invoke(self, messages: List[Dict[str, str]]) -> _Reply:
        system_parts = [m["content"] for m in messages if m.get("role") == "system"]
        contents = [
            {"role": "user", "parts": [{"text": m["content"]}]}
            for m in messages
            if m.get("role") == "user"
        ]
        body: Dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": 0.1,
                # Ask for JSON directly; _parse_envelope still tolerates fences.
                "responseMimeType": "application/json",
            },
        }
        if system_parts:
            body["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        payload = gemini_generate(self.model, body, self.timeout_s)
        try:
            parts = payload["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts)
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("Gemini returned no text: %s" % str(payload)[:300]) from exc
        return _Reply(text)


def _gemini_api_key() -> str:
    """Return GEMINI_API_KEY, loading .env first if python-dotenv is installed."""
    if not os.environ.get("GEMINI_API_KEY"):
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set (env var or .env file)")
    return key

# How many variants the LLM is asked to produce (capped at config.MAX_VARIANTS).
_N_VARIANTS = 3

# The system prompt that asks the model to shift toward the corpus's formal
# legal register. This is where the register-bridging instruction lives.
# Revised 2026-12-03. The first version kept Bangla questions in Bangla, so every variant was
# searched against the Bangla gazettes and never against the English Act, which the design
# requires the expansion to bridge to. It also flagged any question about an amendment as
# historical. Both are fixed here. The fingerprint changes with this text, so the expansion
# cache is rebuilt (retrieval/precompute_expansions.py).
_SYSTEM_PROMPT = (
    "You are helping build a legal search query for Bangladesh's labour law. The corpus has two kinds of "
    "text: the Labour Act 2006 and the Labour Rules 2015, in ENGLISH; and wage gazettes and the 2026 "
    "amendment, in BANGLA.\n\n"
    "A worker asks a question in colloquial Bangla (or English). Produce 2-3 search variants that a retriever "
    "can match against that text. The job is to bridge how the worker speaks and how the law is written:\n"
    "- Give at least one variant in formal ENGLISH legal register, using the words the Act uses. For example: "
    "'recruitment fee' or 'placement charge' rather than 'dalal wants money'; 'notice of termination' or "
    "'discharge' rather than 'they threw me out'; 'overtime' rather than 'extra hours'; 'minimum wage' rather "
    "than 'pay'.\n"
    "- If the question is in Bangla, also give at least one variant in formal BANGLA legal register, the wording "
    "a wage gazette would use (for example 'নিম্নতম মজুরী' for minimum wage).\n\n"
    "Rules:\n"
    "- Return a JSON object with keys: original, variants (list of 2-3 strings), multi_aspect (true/false), "
    "historical (true/false).\n"
    "- Do NOT answer the question. Only produce the variants.\n"
    "- multi_aspect is true only when the question asks for two or more genuinely different things (for example "
    "a wage question AND an overtime question).\n"
    "- historical is true ONLY when the question asks what the law said at an EARLIER time, or before a named "
    "year or date. A question about the latest amendment, or about what changed, is NOT historical.\n"
    "- Keep each variant to one or two sentences.\n"
    "- Preserve any numbers, dates, section numbers and named entities exactly.\n"
    "- If you cannot produce meaningful variants, return the original as the sole variant and set both flags "
    "to false."
)


def expand_query(
    original: str,
    trace: Any,
    model: Any = None,
    n_variants: int = _N_VARIANTS,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """Run Stage 1 multi-query expansion and return the envelope.

    Parameters
    ----------
    original : str
        The query as received (Bangla or English text).
    trace : Trace (retrieval.trace.Trace)
        The in-progress trace. This function records the variants, flags, model,
        and any fallback into it via trace.add_variant() / trace.set_flags() /
        trace.add_fallback().
    model : langchain ChatOllama, optional
        The LLM to use for expansion. If None, a ChatOllama is created from
        config.EXPAND_MODEL (the dev stand-in, ollama/llama3.2). The model is a
        tunable — swap it without touching this function's logic.
    n_variants : int
        How many variants to ask the LLM for (default 3, capped at
        config.MAX_VARIANTS).

    Returns
    -------
    dict with keys:
        "original"     : the query as received (passed through)
        "variants"     : list of variant strings (2-3, or 1 if fallback)
        "multi_aspect" : bool  (flag; False in fallback)
        "historical"   : bool  (flag; False in fallback)
    """
    capped = min(n_variants, cfg.MAX_VARIANTS)
    if use_cache:
        cached = _cached_envelope(original, trace, capped)
        if cached is not None:
            return cached
    model = model or _default_model()

    # Ask the model for the structured envelope.
    user_message = _user_prompt(original, capped)
    try:
        response = model.invoke([_system_to_msg(), _human_to_msg(user_message)])
    except Exception as exc:
        _fallback(original, trace, "llm_unavailable", str(exc))
        return _fallback_envelope(original)

    text = _first_content_text(response)
    if text is None:
        _fallback(original, trace, "no_model_output", "LLM returned no content")
        return _fallback_envelope(original)

    envelope = _parse_envelope(text, original, capped)
    if envelope is None:
        _fallback(original, trace, "malformed_json", "could not parse model JSON")
        return _fallback_envelope(original)

    envelope["variants"] = _drop_invented_sections(envelope["variants"], original)
    # Record the successful expansion into the trace.
    for variant in envelope["variants"]:
        trace.add_variant(variant)
    trace.set_flags(envelope["multi_aspect"], envelope["historical"])
    logger.info(
        "Stage 1 expansion OK: %d variants, multi_aspect=%s, historical=%s",
        len(envelope["variants"]),
        envelope["multi_aspect"],
        envelope["historical"],
    )
    return envelope


# ------------------------------------------------------------------
# Small helpers — model creation, prompting, parsing, fallback
# ------------------------------------------------------------------

_SECTION_MENTION_RE = re.compile(
    r"\s*\b(?:(?:under|of|in|per)\s+)?(?:sections?|rules?)\s+(\d{1,3}[A-Za-z]?)\b(?:\s*\(\w+\))*"
    r"|\s*(?:ধারা|বিধি)\s*[-–]?\s*([০-৯0-9]{1,3})(?![০-৯0-9])", re.IGNORECASE)
_BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def _drop_invented_sections(variants: List[str], original: str) -> List[str]:
    """Remove section and rule numbers the question did not contain.

    The model sometimes answers instead of rewriting: a question about notice came back
    with "under section 57", which is not the notice section, and the search then went
    looking for s.57. Only the reference is cut; the rest of the variant is kept.
    """
    asked = set(re.findall(r"\d+", original.translate(_BN_DIGITS)))

    def cut(match: "re.Match") -> str:
        number = (match.group(1) or match.group(2)).translate(_BN_DIGITS)
        return match.group(0) if re.match(r"\d+", number).group(0) in asked else ""

    cleaned = [re.sub(r"\s+", " ", _SECTION_MENTION_RE.sub(cut, v)).strip() for v in variants]
    return [c if len(c.split()) >= 2 else v for c, v in zip(cleaned, variants)]


def expansion_fingerprint(n_variants: int = _N_VARIANTS) -> str:
    """Hash of everything that decides an expansion's content: provider, model, the
    system prompt, and the user-message template. A cache built under a different
    fingerprint is ignored, so a prompt or model change cannot serve stale expansions."""
    capped = min(n_variants, cfg.MAX_VARIANTS)
    material = "\n".join([
        str(cfg.EXPAND_PROVIDER), str(cfg.EXPAND_MODEL), _SYSTEM_PROMPT,
        _user_prompt("{QUERY}", capped),
    ])
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _cached_envelope(original: str, trace: Any, capped: int) -> Optional[Dict[str, Any]]:
    """Return the cached envelope for `original`, or None to run the live model.

    A cache hit is recorded in the trace as expansion_source=cache, with no fallback.
    A missing, unreadable, or stale cache is never fatal: it logs a warning and the live
    model runs as normal. A query that is not in the cache also runs live.
    """
    path = cfg.EXPAND_CACHE_PATH
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError) as exc:
        logger.warning("Expansion cache unreadable (%s); running the live model", exc)
        return None
    if not isinstance(data, dict) or data.get("fingerprint") != expansion_fingerprint(capped):
        logger.warning("Expansion cache is stale (prompt or model changed); running the live model")
        return None
    entry = (data.get("entries") or {}).get(original)
    if not isinstance(entry, dict):
        return None
    variants = _drop_invented_sections(
        [str(v) for v in (entry.get("variants") or [])][:capped], original)
    if not variants:
        return None
    envelope = {
        "original": original,
        "variants": variants,
        "multi_aspect": _as_flag(entry.get("multi_aspect", False)),
        "historical": _as_flag(entry.get("historical", False)),
    }
    for variant in variants:
        trace.add_variant(variant)
    trace.set_flags(envelope["multi_aspect"], envelope["historical"])
    trace.set_expansion_source("cache")
    logger.info("Stage 1 expansion from cache: %d variants", len(variants))
    return envelope


def _default_model() -> Any:
    """Create the default expansion LLM from config.EXPAND_PROVIDER.

    "gemini" (default): hosted Gemini via GeminiChat; needs GEMINI_API_KEY.
    "ollama": local Ollama server via LangChain (imported lazily, so the Gemini
    path does not need langchain installed).

    Bangla->formal-legal-English register shifting is the riskiest LLM-dependent
    step in the pipeline — its rewrite quality on the Bangla test set is a measured
    eval item, not an assumption.
    """
    if cfg.EXPAND_PROVIDER == "gemini":
        return GeminiChat(cfg.EXPAND_GEMINI_MODEL, timeout_s=cfg.EXPAND_GEMINI_TIMEOUT_S)
    if cfg.EXPAND_PROVIDER == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=cfg.EXPAND_OLLAMA_MODEL, temperature=0.1)
    raise ValueError("unknown EXPAND_PROVIDER %r (use 'gemini' or 'ollama')" % cfg.EXPAND_PROVIDER)


def _system_to_msg() -> Dict[str, str]:
    """System message carrying the register-bridging instructions."""
    return {"role": "system", "content": _SYSTEM_PROMPT}


def _human_to_msg(content: str) -> Dict[str, str]:
    """User message carrying the query + the number of variants to produce."""
    return {"role": "user", "content": content}


def _user_prompt(original: str, n: int) -> str:
    """The user-side prompt asking for n formal-register variants."""
    lang = "Bangla" if _looks_bangla(original) else "English"
    return (
        f"The worker asked this question in {lang}:\n\n"
        f"'{original}'\n\n"
        f"Rewrite it into {n} formal legal-register paraphrases as JSON. "
        f"See the system instructions for the exact JSON shape and the rules."
    )


def _looks_bangla(text: str) -> bool:
    """Rough Bangla-detection: presence of any Bengali block character."""
    for ch in text:
        if "\u0980" <= ch <= "\u09FF":
            return True
    return False


def _first_content_text(response: Any) -> Optional[str]:
    """Pull the first piece of text content out of a LangChain chat response."""
    if response is None:
        return None
    content = getattr(response, "content", None)
    if content is not None:
        return str(content)
    # Some response objects carry message.content instead.
    msg = getattr(response, "message", None)
    if msg is not None:
        c = getattr(msg, "content", None)
        if c is not None:
            return str(c)
    return None


def _parse_envelope(
    text: str, original: str, capped: int
) -> Optional[Dict[str, Any]]:
    """Parse the model's JSON response into the envelope shape.

    Returns the envelope dict, or None if the JSON is missing / malformed /
    does not match the expected shape. The expected shape is:
        { "original": ..., "variants": [...], "multi_aspect": bool,
          "historical": bool }
    We tolerate a few common failures gracefully (missing keys filled with
    defaults, variants capped to `capped`, non-list variants coerced).
    """
    # Hosted models often wrap JSON in a ```json fence; strip it before parsing.
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip())
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        # The model sometimes echoes the query with a stray backslash-u that is not a valid JSON
        # escape (seen on 2026-12-03 in the Bangla "original" field). That makes the whole reply
        # unparseable even though the variants and flags are fine. Escape the stray backslash and
        # parse once more. Only "original" is echoed; it is not used, and the variants and flags
        # are checked below as before.
        repaired = re.sub(r"\\u(?![0-9a-fA-F]{4})", r"\\\\u", cleaned)
        try:
            payload = json.loads(repaired)
        except json.JSONDecodeError:
            return None
    if not isinstance(payload, dict):
        return None

    variants = payload.get("variants", [])
    if not isinstance(variants, list):
        variants = [str(variants)] if variants else []
    # Keep the first `capped` variants, each as a plain string.
    clean_variants: List[str] = []
    for v in variants[:capped]:
        if v is None:
            continue
        clean_variants.append(str(v).strip())
    if not clean_variants:
        # Model returned a JSON object but no usable variants — treat as
        # fallback (original as sole variant).
        return None

    return {
        "original": original,
        "variants": clean_variants,
        "multi_aspect": _as_flag(payload.get("multi_aspect", False)),
        "historical": _as_flag(payload.get("historical", False)),
    }


def _as_flag(value: Any) -> bool:
    """Read a Stage 1 flag from the model's JSON as a strict boolean.

    bool("false") is True in Python, so a model that quoted its flags would switch
    historical on and widen the legal filter. Only JSON true/false, the strings
    "true"/"false" and the numbers 1/0 are read. Anything else is False, the
    default-strict value.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() == "true"
    if isinstance(value, (int, float)):
        return value == 1
    return False


def _fallback(original: str, trace: Any, reason: str, detail: str) -> None:
    """Record a Stage 1 fallback into the trace (loud, never silent).

    The fallback envelope is NOT returned here — the caller returns it. This
    function only records the event so the trace + eval know expansion degraded.
    """
    trace.add_fallback(1, reason, "original query as sole variant")
    # The original is what Stage 2 will search, so the trace's variant list says so (the
    # use_llm=False path does the same). It was left empty on a fallback before.
    trace.add_variant(original)
    # A fallback must not be labelled as a live expansion in the trace.
    trace.set_expansion_source("fallback")
    logger.warning("Stage 1 expansion fallback: %s — %s", reason, detail)


def _fallback_envelope(original: str) -> Dict[str, Any]:
    """The fallback envelope: original as the sole variant, both flags false.

    The filter stays default-STRICT on a degraded run — we never widen the
    legality filters (in_force / legal_status) just because expansion failed.
    Convenience features (rewriting) may degrade; correctness filters may not.
    """
    return {
        "original": original,
        "variants": [original],
        "multi_aspect": False,
        "historical": False,
    }
