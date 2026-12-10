"""
Speech helpers from the command line.

    python -m voice.cli transcribe recording.wav            # prints the Bangla transcript
    python -m voice.cli speak answer.txt reply.wav          # speaks a text file to WAV

The full turn (transcribe, answer, speak) is voice.pipeline.run_turn. Its answer_fn needs the
retrieval models, so run the answer step where they fit, then speak the result here.
Needs GEMINI_API_KEY (environment or .env).
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

_MIME = {".wav": "audio/wav", ".mp3": "audio/mp3", ".flac": "audio/flac", ".ogg": "audio/ogg",
         ".aac": "audio/aac", ".aiff": "audio/aiff"}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("transcribe")
    t.add_argument("audio")
    s = sub.add_parser("speak")
    s.add_argument("text_file")
    s.add_argument("wav_out")
    args = parser.parse_args(argv)

    # transcribe prints Bangla; piped or redirected stdout on Windows is cp1252 otherwise.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(ROOT, ".env"))
    except ImportError:
        pass
    from voice import gemini_audio

    if args.cmd == "transcribe":
        ext = os.path.splitext(args.audio)[1].lower()
        if ext not in _MIME:
            print("unsupported audio extension %r (use %s)" % (ext, ", ".join(sorted(_MIME))))
            return 2
        with open(args.audio, "rb") as fh:
            text = gemini_audio.transcribe(fh.read(), _MIME[ext])
        print(text if text else "(no intelligible speech)")
        return 0
    with open(args.text_file, encoding="utf-8") as fh:
        pcm, rate = gemini_audio.synthesize(fh.read())
    with open(args.wav_out, "wb") as fh:
        fh.write(gemini_audio.pcm_to_wav(pcm, rate))
    print("wrote %s (%d Hz, %d bytes of audio)" % (args.wav_out, rate, len(pcm)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
