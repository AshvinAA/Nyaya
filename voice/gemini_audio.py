"""
============================================================================
 Nyaya - voice I/O through Gemini (speech to text and text to speech)
============================================================================
 Two calls, both through retrieval.stage1_expand.gemini_generate, so they share the same
 retry policy and quota handling as every other Gemini call:

   transcribe(audio_bytes, mime_type)  ->  Bangla text      (audio input, generateContent)
   synthesize(text)                    ->  PCM bytes + rate  (AUDIO response modality)
   pcm_to_wav(pcm, rate)               ->  WAV file bytes

 Why Gemini and not Groq Whisper (the plan): the only key available for this project is the
 Gemini key. The provider is a config choice (VOICE_ASR_MODEL, VOICE_TTS_MODEL, VOICE_NAME), so
 switching later does not change the pipeline.

 Not verified yet: Bangla TTS quality, the PCM format (24 kHz, 16-bit, mono is assumed, and the
 rate is read from the mime type when the API states it), and ASR accuracy on phone-quality
 audio. Each must be checked with real recordings before a worker hears any of it.
============================================================================
"""

import base64
import io
import os
import re
import wave
from typing import Any, Dict, Tuple

ASR_MODEL = os.environ.get("VOICE_ASR_MODEL", "gemini-3.1-flash-lite")
TTS_MODEL = os.environ.get("VOICE_TTS_MODEL", "gemini-3.1-flash-tts-preview")
TTS_VOICE = os.environ.get("VOICE_NAME", "Kore")
DEFAULT_RATE = 24000   # assumed for Gemini TTS output; overridden by the mime type when given


def _first_text(payload: Dict[str, Any]) -> str:
    try:
        candidate = payload["candidates"][0]
        # An empty reply (silence, as the prompt asks) comes back with no "parts" at all and
        # a normal STOP. Any other finish reason (SAFETY, MAX_TOKENS, ...) is a failure.
        if candidate.get("finishReason") == "STOP" and not (candidate.get("content") or {}).get("parts"):
            return ""
        parts = candidate["content"]["parts"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("Gemini returned no content: %s" % str(payload)[:200]) from exc
    return "".join(p.get("text", "") for p in parts)


def _clean_transcript(text: str) -> str:
    """Strip the quotes and labels a model sometimes adds around a transcript."""
    text = text.strip()
    text = re.sub(r"^(transcript|transcription|ট্রান্সক্রিপ্ট)\s*[:：]\s*", "", text, flags=re.IGNORECASE)
    if len(text) >= 2 and text[0] in "\"'“‘" and text[-1] in "\"'”’":
        text = text[1:-1].strip()
    return text


def transcribe(audio: bytes, mime_type: str, model: str = None, call=None) -> str:
    """Bangla speech to text. Returns "" when nothing intelligible was said (the caller decides what to do)."""
    from retrieval.stage1_expand import gemini_generate

    call = call or gemini_generate
    if not audio:
        raise ValueError("no audio to transcribe")
    if mime_type not in ("audio/wav", "audio/mp3", "audio/aiff", "audio/aac", "audio/ogg", "audio/flac"):
        raise ValueError("unsupported audio type for Gemini: %s" % mime_type)
    body = {
        "contents": [{"role": "user", "parts": [
            {"text": "Transcribe this speech exactly as it was spoken. The speaker is most likely using "
                     "Bangla. Reply with the transcript only, in Bangla script, with no commentary. If there "
                     "is no intelligible speech, reply with an empty string."},
            {"inlineData": {"mimeType": mime_type, "data": base64.b64encode(audio).decode("ascii")}},
        ]}],
        "generationConfig": {"temperature": 0.0},
    }
    payload = call(model or ASR_MODEL, body, 120)
    return _clean_transcript(_first_text(payload))


def _rate_from_mime(mime: str) -> int:
    m = re.search(r"rate=(\d+)", mime or "")
    return int(m.group(1)) if m else DEFAULT_RATE


def synthesize(text: str, model: str = None, voice: str = None, call=None) -> Tuple[bytes, int]:
    """Text to speech. Returns (raw PCM bytes, sample rate)."""
    from retrieval.stage1_expand import gemini_generate

    call = call or gemini_generate
    if not text or not text.strip():
        raise ValueError("nothing to say")
    body = {
        "contents": [{"role": "user", "parts": [{"text": text}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice or TTS_VOICE}}},
        },
    }
    payload = call(model or TTS_MODEL, body, 120)
    try:
        inline = payload["candidates"][0]["content"]["parts"][0]["inlineData"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("Gemini TTS returned no audio: %s" % str(payload)[:200]) from exc
    pcm = base64.b64decode(inline["data"])
    return pcm, _rate_from_mime(inline.get("mimeType", ""))


def pcm_to_wav(pcm: bytes, rate: int = DEFAULT_RATE) -> bytes:
    """Wrap 16-bit mono PCM in a WAV container (standard library only)."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm)
    return buf.getvalue()
