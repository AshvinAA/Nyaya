"""
Nyaya - voice layer (speech in, spoken answer out). See voice/gemini_audio.py for the provider notes.

  gemini_audio.py  transcribe / synthesize / pcm_to_wav (Gemini)
  pipeline.py      one spoken turn: transcribe, answer, speak
  cli.py           transcribe a recording, or speak a text file

Telephony (a toll-free number, call handling) is not built: no provider is chosen yet.
"""
