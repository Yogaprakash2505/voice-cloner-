"""Small audio helpers. Audio is a mono float32 numpy array between -1 and 1."""
import subprocess
import wave
from pathlib import Path

import numpy as np

from .paths import UserError

RATE = 44100
FRAME = int(RATE * 0.02)


def write_wav(path, samples, rate=RATE):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(data.tobytes())


def read_wav(path):
    """Read a 16-bit mono WAV written by this tool."""
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2 or w.getnchannels() != 1:
            raise UserError(f"{path} is not a 16-bit mono WAV. Add it with 'import' instead.")
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
        return data.astype(np.float32) / 32768, w.getframerate()


def load_any(path):
    """Decode any audio or video file (m4a, mp3, mp4, wav...) to mono samples at RATE."""
    import imageio_ffmpeg

    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-nostdin", "-i", str(path),
           "-vn", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"]
    done = subprocess.run(cmd, capture_output=True)
    if done.returncode or not done.stdout:
        detail = done.stderr.decode(errors="replace").strip()
        raise UserError(f"Could not read audio from {path}. {detail}")
    return np.frombuffer(done.stdout, dtype=np.float32).copy()


def frame_db(samples):
    n = len(samples) // FRAME
    if n == 0:
        return np.array([-120.0])
    rms = np.sqrt(np.mean(samples[: n * FRAME].reshape(n, FRAME) ** 2, axis=1))
    return 20 * np.log10(np.maximum(rms, 1e-6))


def speech_mask(samples):
    """True for each 20 ms frame that is within 35 dB of the loud parts."""
    db = frame_db(samples)
    return db > max(np.percentile(db, 95) - 35, -55)


def trim(samples, pad=0.15):
    voiced = np.flatnonzero(speech_mask(samples))
    if len(voiced) == 0:
        return samples[:0]
    pad = int(pad * RATE)
    return samples[max(0, voiced[0] * FRAME - pad): (voiced[-1] + 1) * FRAME + pad]


def normalise(samples, peak=0.8):
    top = float(np.max(np.abs(samples))) if len(samples) else 0
    return samples * (peak / top) if top > 0 else samples


def problems(samples):
    """Plain-language reasons why a raw recording is unsuitable."""
    found = []
    speech = trim(samples, pad=0)
    seconds = len(speech) / RATE
    if seconds < 1:
        return ["almost no speech was heard; check that the right microphone is selected"]
    if seconds > 30:
        found.append("longer than 30 seconds")
    if np.mean(np.abs(samples) > 0.99) > 0.0005:
        found.append("too loud and distorted; move back from the microphone")
    db = frame_db(samples)
    loud = np.percentile(db, 95)
    if loud < -40:
        found.append("too quiet; move closer to the microphone")
    if loud - np.percentile(db, 5) < 20:
        found.append("too much background noise, or no pause before and after speaking")
    return found


def split_on_silence(samples, min_s=3.0, max_s=15.0, gap_s=0.35):
    """Cut a long recording at pauses into clips of roughly min_s to max_s seconds."""
    mask = speech_mask(samples)
    gap = max(1, int(gap_s * RATE / FRAME))
    phrases, start, quiet = [], None, 0
    for i, voiced in enumerate(mask):
        if voiced:
            if start is None:
                start = i
            quiet = 0
        elif start is not None:
            quiet += 1
            if quiet >= gap:
                phrases.append((start, i - quiet + 1))
                start, quiet = None, 0
    if start is not None:
        phrases.append((start, len(mask) - quiet))

    per_s = RATE / FRAME
    clips = []
    for a, b in phrases:
        if clips and (b - clips[-1][0]) / per_s <= max_s:
            clips[-1][1] = b
        else:
            clips.append([a, b])
    pad = int(0.15 * RATE)
    return [samples[max(0, a * FRAME - pad): b * FRAME + pad]
            for a, b in clips if min_s <= (b - a) / per_s <= max_s]
