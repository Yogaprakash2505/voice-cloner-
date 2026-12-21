"""A voice: a folder of clips plus the exact words spoken in each one."""
import json
import os
import re
from pathlib import Path

from . import audio
from .paths import VOICES, UserError

MIN_TRAIN_CLIPS = 20


class Voice:
    def __init__(self, name, root=VOICES):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", name):
            raise UserError("Voice names may only use letters, numbers, '-' and '_'.")
        self.name = name
        self.dir = Path(root) / name
        self.metadata = self.dir / "metadata.jsonl"
        self.lora = self.dir / "lora"

    def entries(self):
        if not self.metadata.exists():
            return []
        rows = []
        lines = self.metadata.read_text(encoding="utf-8-sig").splitlines()
        for n, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                rows.append({"audio": row["audio"], "text": row["text"].strip()})
            except (ValueError, KeyError, TypeError, AttributeError):
                raise UserError(f"Line {n} of {self.metadata} is damaged. Fix or delete that line.")
        return rows

    def add(self, samples, text):
        clips = self.dir / "clips"
        clips.mkdir(parents=True, exist_ok=True)
        used = [int(p.stem) for p in clips.glob("*.wav") if p.stem.isdigit()]
        name = f"{max(used, default=0) + 1:04d}.wav"
        audio.write_wav(clips / name, audio.normalise(audio.trim(samples)))
        row = {"audio": f"clips/{name}", "text": text.strip()}
        with self.metadata.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return clips / name

    def remove(self, text):
        """Forget the clip for this sentence, if there is one, so it can be recorded again."""
        rows = self.entries()
        old = [r for r in rows if r["text"] == text]
        if not old:
            return
        tmp = self.metadata.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows if r not in old),
                       encoding="utf-8")
        os.replace(tmp, self.metadata)
        for r in old:
            (self.dir / r["audio"]).unlink(missing_ok=True)

    def usable(self):
        """Entries whose clip exists, with absolute path and duration in seconds."""
        out = []
        for row in self.entries():
            path = (self.dir / row["audio"]).resolve()
            if not path.exists() or not row["text"]:
                continue
            samples, rate = audio.read_wav(path)
            out.append({"audio": str(path), "text": row["text"], "duration": len(samples) / rate})
        return out

    def reference(self):
        """The clip used as the voice example: the one closest to 10 seconds."""
        rows = self.usable()
        if not rows:
            raise UserError(f"No recordings for '{self.name}' yet. Use 'record' or 'import' first.")
        return min(rows, key=lambda r: abs(r["duration"] - 10))

    def checkpoint(self, step=None):
        """Folder of trained weights, or None if this voice is not trained."""
        folder = self.lora / ("latest" if step is None else f"step_{step:07d}")
        if (folder / "lora_weights.safetensors").exists():
            return folder
        if step is not None:
            have = sorted(int(p.name[5:]) for p in self.lora.glob("step_*"))
            raise UserError(f"No checkpoint for step {step}. Available: {have or 'none'}")
        return None

    def confirm_consent(self, ask=None):
        ask = ask or input
        marker = self.dir / "consent.txt"
        if marker.exists():
            return
        print("Only clone your own voice, or the voice of someone who has clearly agreed to it.")
        if ask("Is this your voice, or do you have the speaker's permission? (yes/no) ").strip().lower() != "yes":
            raise UserError("Stopped: permission is needed before a voice can be added.")
        self.dir.mkdir(parents=True, exist_ok=True)
        marker.write_text("Speaker permission confirmed by the user.\n", encoding="utf-8")

    def write_manifest(self):
        rows = [r for r in self.usable() if 1 <= r["duration"] <= 30]
        if len(rows) < MIN_TRAIN_CLIPS:
            raise UserError(f"Training needs at least {MIN_TRAIN_CLIPS} usable clips; "
                            f"'{self.name}' has {len(rows)}. Record some more.")
        path = self.dir / "train.jsonl"
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        os.replace(tmp, path)
        return path, rows
