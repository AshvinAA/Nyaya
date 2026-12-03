"""
Nyaya - regression tests :: voice layer (offline)

WHY THIS FILE EXISTS
--------------------
Voice is the layer a worker hears. These tests pin what can be checked without a live call:
  - the transcription request carries the audio with the right mime type;
  - transcript wrappers (quotes, "Transcript:" labels) are stripped, but speech is not changed;
  - the speech request asks for AUDIO output with the chosen voice, and the PCM is decoded
    with the sample rate the API states;
  - the WAV written is valid (mono, 16-bit, the right rate);
  - when nothing intelligible is heard, NO answer is generated and the worker is asked to repeat.

Gemini is faked; nothing is sent.

HOW TO RUN (repo root)
    python tests/test_voice.py
Exits 0 on pass, 1 on failure.
"""

import base64
import io
import json
import os
import sys
import wave

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from voice import gemini_audio, pipeline  # noqa: E402


def check(cond, label):
    if not cond:
        raise AssertionError(label)
    print("  ok  -", label)


def text_payload(text):
    return {"candidates": [{"content": {"parts": [{"text": text}]}}]}


class Recorder:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def __call__(self, model, body, timeout=None):
        self.calls.append((model, body))
        return self.payload


def test_transcribe_sends_audio_and_cleans_reply():
    print("transcription sends the audio and strips wrappers")
    rec = Recorder(text_payload('Transcript: "আমার বেতন কত?"'))
    out = gemini_audio.transcribe(b"RIFFfake", "audio/wav", call=rec)
    check(out == "আমার বেতন কত?", "the transcript is returned without quotes or label")
    model, body = rec.calls[0]
    inline = body["contents"][0]["parts"][1]["inlineData"]
    check(inline["mimeType"] == "audio/wav" and base64.b64decode(inline["data"]) == b"RIFFfake",
          "the audio is sent base64-encoded with its mime type")
    check(model == gemini_audio.ASR_MODEL, "the ASR model is the configured one")


def test_transcribe_empty_speech_is_empty_not_an_answer():
    print("no intelligible speech gives an empty transcript")
    out = gemini_audio.transcribe(b"x", "audio/wav", call=Recorder(text_payload("  ")))
    check(out == "", "a blank reply is an empty transcript")


def test_transcribe_rejects_bad_input():
    print("bad input is refused before any call")
    rec = Recorder(text_payload("x"))
    for args, why in [((b"", "audio/wav"), "empty audio"), ((b"x", "video/mp4"), "unsupported type")]:
        try:
            gemini_audio.transcribe(args[0], args[1], call=rec)
            raise AssertionError(why + " was accepted")
        except ValueError:
            check(True, why + " is refused")
    check(rec.calls == [], "no request is made for refused input")


def test_synthesize_requests_audio_and_decodes_rate():
    print("speech is requested as AUDIO and decoded with the stated rate")
    pcm = (b"\x01\x00" * 480)
    payload = {"candidates": [{"content": {"parts": [{"inlineData": {
        "mimeType": "audio/L16;codec=pcm;rate=16000", "data": base64.b64encode(pcm).decode()}}]}}]}
    rec = Recorder(payload)
    got, rate = gemini_audio.synthesize("নমস্কার", call=rec)
    check(got == pcm and rate == 16000, "PCM bytes and the stated 16 kHz rate are returned")
    _, body = rec.calls[0]
    check(body["generationConfig"]["responseModalities"] == ["AUDIO"], "the reply modality is AUDIO")
    voice = body["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"]
    check(voice == gemini_audio.TTS_VOICE, "the configured voice is used")


def test_synthesize_default_rate_when_not_stated():
    print("speech with no stated rate uses the documented default")
    payload = {"candidates": [{"content": {"parts": [{"inlineData": {
        "mimeType": "audio/L16", "data": base64.b64encode(b"\x00\x00").decode()}}]}}]}
    _, rate = gemini_audio.synthesize("x", call=Recorder(payload))
    check(rate == gemini_audio.DEFAULT_RATE, "the default rate is used")


def test_wav_is_valid_mono_16bit():
    print("the WAV is mono, 16-bit, at the given rate")
    pcm = b"\x01\x00" * 100
    data = gemini_audio.pcm_to_wav(pcm, 24000)
    with wave.open(io.BytesIO(data), "rb") as w:
        check(w.getnchannels() == 1 and w.getsampwidth() == 2 and w.getframerate() == 24000,
              "mono, 2 bytes per sample, 24 kHz")
        check(w.readframes(w.getnframes()) == pcm, "the samples are unchanged")


def test_turn_answers_a_heard_question():
    print("a heard question is answered, then spoken")
    asked = []

    def answer(transcript):
        asked.append(transcript)
        return "সর্বনিম্ন মজুরী ১২,৫০০ টাকা [P1]।"

    pcm = b"\x00\x00" * 50
    tts_payload = {"candidates": [{"content": {"parts": [{"inlineData": {
        "mimeType": "audio/L16;codec=pcm;rate=24000", "data": base64.b64encode(pcm).decode()}}]}}]}
    out = pipeline.run_turn(b"RIFFx", "audio/wav", answer,
                            asr_call=Recorder(text_payload("ন্যূনতম মজুরী কত?")),
                            tts_call=Recorder(tts_payload))
    check(asked == ["ন্যূনতম মজুরী কত?"], "the transcript is what the answer step receives")
    check(out["status"] == "answered" and out["wav"][:4] == b"RIFF", "the status is answered and a WAV is returned")


def test_turn_asks_to_repeat_when_nothing_was_heard():
    print("nothing heard: no answer is generated, the worker is asked to repeat")
    asked = []
    tts_payload = {"candidates": [{"content": {"parts": [{"inlineData": {
        "mimeType": "audio/L16;codec=pcm;rate=24000", "data": base64.b64encode(b"\x00\x00").decode()}}]}}]}
    spoken = Recorder(tts_payload)
    out = pipeline.run_turn(b"RIFFx", "audio/wav", lambda t: asked.append(t) or "x",
                            asr_call=Recorder(text_payload("")), tts_call=spoken)
    check(asked == [], "the answer step is never called for silence or noise")
    check(out["status"] == "no_speech" and out["reply"] == pipeline.REPEAT_PROMPT_BN,
          "the reply is the repeat request")
    spoken_text = spoken.calls[0][1]["contents"][0]["parts"][0]["text"]
    check(spoken_text == pipeline.REPEAT_PROMPT_BN, "the repeat request is exactly what gets spoken")


def main():
    test_transcribe_sends_audio_and_cleans_reply()
    test_transcribe_empty_speech_is_empty_not_an_answer()
    test_transcribe_rejects_bad_input()
    test_synthesize_requests_audio_and_decodes_rate()
    test_synthesize_default_rate_when_not_stated()
    test_wav_is_valid_mono_16bit()
    test_turn_answers_a_heard_question()
    test_turn_asks_to_repeat_when_nothing_was_heard()
    print("\nALL PASS")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print("FAIL:", exc)
        sys.exit(1)
