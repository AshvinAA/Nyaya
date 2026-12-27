"""
One spoken turn: a worker's recording in, a spoken reply out.

  1. transcribe the recording (Bangla),
  2. if there is no intelligible speech, reply with a request to repeat (no legal answer is
     given for words that were not heard),
  3. otherwise call answer_fn(transcript): the retrieval and generation pipeline, which must run
     where the embedding models fit (Kaggle, or a machine with about 5 GB free),
  4. speak the reply and return it as WAV.
"""

import re
from typing import Any, Callable, Dict, Optional

from voice import gemini_audio

# Spoken when nothing intelligible was heard. Bangla wording needs a native-speaker check before use.
REPEAT_PROMPT_BN = "দুঃখিত, আমি ভালোভাবে শুনতে পাইনি। অনুগ্রহ করে আবার বলুন।"


def spoken_text(reply: str) -> str:
    """The reply as it should be heard: without the [P1] passage citations, which only mean
    something next to the passage list. The written reply keeps them."""
    text = re.sub(r"\s*(?:\[P\d+\]\s*)+", " ", reply)
    return re.sub(r"\s+([।.,;:!?])", r"\1", text).strip()


def run_turn(
    audio: bytes,
    mime_type: str,
    answer_fn: Callable[[str], str],
    asr_call: Optional[Callable] = None,
    tts_call: Optional[Callable] = None,
) -> Dict[str, Any]:
    transcript = gemini_audio.transcribe(audio, mime_type, call=asr_call)
    if not transcript:
        reply, status = REPEAT_PROMPT_BN, "no_speech"
    else:
        answer = answer_fn(transcript)
        # An empty answer cannot be spoken (synthesize refuses empty text), so ask again
        # instead of failing the call. Status says why, for the log.
        if answer and spoken_text(answer):
            reply, status = answer, "answered"
        else:
            reply, status = REPEAT_PROMPT_BN, "empty_answer"
    pcm, rate = gemini_audio.synthesize(spoken_text(reply), call=tts_call)
    return {
        "status": status,
        "transcript": transcript,
        "reply": reply,
        "wav": gemini_audio.pcm_to_wav(pcm, rate),
        "rate": rate,
    }
