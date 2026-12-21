"""Turn existing recordings into training clips, with automatic transcripts."""
from pathlib import Path

from . import audio
from .paths import ROOT, UserError


def import_files(voice, files, language="en"):
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise UserError("Importing needs one more package. Run install.py again with --with-import")
    missing = [f for f in files if not Path(f).is_file()]
    if missing:
        raise UserError("File not found: " + ", ".join(missing))
    voice.confirm_consent()

    whisper = WhisperModel("small", device="cpu", compute_type="int8",
                           download_root=str(ROOT / "models" / "whisper"))
    added = 0
    for f in files:
        clips = audio.split_on_silence(audio.load_any(f))
        print(f"{f}: {len(clips)} clips")
        for clip in clips:
            issues = audio.problems(clip)
            # Clips are cut tight around speech, so the silence-based noise check does not apply.
            if any("noise" not in i for i in issues):
                continue
            tmp = voice.dir / "import.tmp.wav"
            audio.write_wav(tmp, clip)
            try:
                segments, _ = whisper.transcribe(str(tmp), language=language)
                text = " ".join(s.text.strip() for s in segments).strip()
            finally:
                tmp.unlink()
            if text:
                voice.add(clip, text)
                added += 1
                print(f"  {text}")
    print(f"\nAdded {added} clips. Now check the words in {voice.metadata}")
    print("and correct any mistakes: training learns from exactly what is written there.")
