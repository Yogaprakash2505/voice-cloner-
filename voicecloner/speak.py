"""Turn text into speech with a cloned or trained voice."""
import json
import sys

import numpy as np

from . import audio
from .paths import MODEL, VENDOR, UserError, require_install
from .text import split_text


def load_model(checkpoint=None):
    require_install()
    sys.path.insert(0, str(VENDOR / "src"))
    from voxcpm import VoxCPM
    from voxcpm.model.voxcpm import LoRAConfig

    extra = {}
    if checkpoint:
        # VoxCPM 2.0.3 does not read the saved rank/alpha itself, so pass them explicitly.
        saved = json.loads((checkpoint / "lora_config.json").read_text(encoding="utf-8"))
        extra = {"lora_config": LoRAConfig(**saved["lora_config"]), "lora_weights_path": str(checkpoint)}
    # optimize=False: torch.compile needs a C++ compiler on Windows.
    return VoxCPM.from_pretrained(str(MODEL), load_denoiser=False, optimize=False, **extra)


def speak(voice, text, out, checkpoint=None, seed=None, quality=10, guidance=2.0, pause=0.3, model=None,
          progress=None):
    pieces = split_text(text)
    if not pieces:
        raise UserError("There is no text to speak.")
    ref = voice.reference()
    model = model or load_model(checkpoint)
    if seed is not None:
        import torch
        torch.manual_seed(seed)
    rate = model.tts_model.sample_rate
    parts = []
    for n, piece in enumerate(pieces, 1):
        print(f"[{n}/{len(pieces)}] {piece[:70]}", flush=True)
        if progress:
            progress(n, len(pieces))
        wav = model.generate(text=piece, prompt_wav_path=ref["audio"], prompt_text=ref["text"],
                             inference_timesteps=quality, cfg_value=guidance)
        if parts:
            parts.append(np.zeros(int(pause * rate), np.float32))
        parts.append(np.asarray(wav, np.float32).flatten())
    speech = np.concatenate(parts)
    audio.write_wav(out, audio.normalise(speech, 0.9), rate)
    return len(speech) / rate
