"""Guided recording: read each sentence aloud into the microphone."""
import numpy as np

from . import audio
from .paths import PROMPTS


def load_prompts(path=PROMPTS):
    lines = path.read_text(encoding="utf-8").splitlines()
    return [s.strip() for s in lines if s.strip() and not s.startswith("#")]


def capture():
    import sounddevice as sd

    blocks = []
    with sd.InputStream(samplerate=audio.RATE, channels=1, dtype="float32",
                        callback=lambda data, *_: blocks.append(data[:, 0].copy())):
        input("  Recording... press Enter when you have finished. ")
    return np.concatenate(blocks) if blocks else np.zeros(0, np.float32)


def record(voice):
    voice.confirm_consent()
    done = {e["text"] for e in voice.entries()}
    prompts = load_prompts()
    print("\nUse a quiet room and your natural voice. Pause for a moment before and after each sentence.")
    print("You can stop at any time and continue later; finished sentences are kept.\n")
    for number, text in enumerate(prompts, 1):
        if text in done:
            continue
        while True:
            print(f"[{number}/{len(prompts)}]  {text}")
            choice = input("  Enter = start, s = skip, q = quit: ").strip().lower()
            if choice == "q":
                return
            if choice == "s":
                break
            samples = capture()
            issues = audio.problems(samples)
            if issues:
                print("  Please try again: " + "; ".join(issues) + "\n")
                continue
            if input("  Enter = keep, r = redo: ").strip().lower() != "r":
                voice.add(samples, text)
                print("  Saved.\n")
                break
    print("That was the last sentence.")
