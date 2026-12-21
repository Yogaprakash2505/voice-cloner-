"""LoRA training: teach the base model one specific voice."""
import contextlib
import json
import os
import subprocess
import sys
import time

from .paths import MODEL, TRAIN_SCRIPT, UserError, require_install

ACCUM = 4  # clips per training step, processed one at a time to save GPU memory


@contextlib.contextmanager
def keep_awake():
    """Stop Windows from going to sleep because nobody is using the keyboard."""
    if sys.platform != "win32":
        yield
        return
    import ctypes
    continuous, system_required = 0x80000000, 0x00000001
    set_state = ctypes.windll.kernel32.SetThreadExecutionState
    set_state(ctypes.c_uint(continuous | system_required))
    try:
        yield
    finally:
        set_state(ctypes.c_uint(continuous))


def default_steps(clips):
    """About 10 passes over the recordings, within sensible limits."""
    return max(100, min(1000, round(clips * 10 / ACCUM)))


def build_config(voice, manifest, steps):
    return {
        "pretrained_path": str(MODEL),
        "train_manifest": str(manifest),
        "sample_rate": 44100,
        "batch_size": 1,
        "grad_accum_steps": ACCUM,
        "num_workers": 0,
        "num_iters": steps,
        "max_steps": steps,
        "warmup_steps": max(1, steps // 10),
        "log_interval": 10,
        "save_interval": max(1, steps // 3),
        "learning_rate": 0.0001,
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "save_path": str(voice.lora),
        "tensorboard": str(voice.lora / "logs"),
        "lambdas": {"loss/diff": 1.0, "loss/stop": 1.0},
        "lora": {"enable_lm": True, "enable_dit": True, "enable_proj": False,
                 "r": 32, "alpha": 32, "dropout": 0.0},
    }


def train(voice, steps=None, fresh=False):
    require_install()
    manifest, rows = voice.write_manifest()
    import torch
    if not torch.cuda.is_available():
        raise UserError("Training needs an NVIDIA GPU. You can still use 'say' without training.")

    if fresh and voice.lora.exists():
        backup = voice.dir / time.strftime("lora-old-%Y%m%d-%H%M%S")
        voice.lora.rename(backup)
        print(f"Previous training kept in {backup}")
    steps = steps or default_steps(len(rows))
    state = voice.lora / "latest" / "training_state.json"
    if state.exists():
        done = json.loads(state.read_text(encoding="utf-8"))["step"]
        if done >= steps:
            raise UserError(f"Already trained for {done} steps. Use --steps with a higher number "
                            "to continue, or --fresh to start again.")
        print(f"Continuing from step {done}.")

    # JSON is valid YAML, which is what the training script reads.
    config = voice.dir / "train_config.yaml"
    config.write_text(json.dumps(build_config(voice, manifest, steps), indent=2), encoding="utf-8")
    minutes = sum(r["duration"] for r in rows) / 60
    print(f"Training '{voice.name}' on {len(rows)} clips ({minutes:.1f} minutes) for {steps} steps.")
    with keep_awake():
        done = subprocess.run([sys.executable, str(TRAIN_SCRIPT), "--config_path", str(config)],
                              env={**os.environ, "PYTHONUTF8": "1"})
    if done.returncode or not voice.checkpoint():
        raise UserError("Training stopped with an error (see above). If it says 'out of memory', "
                        "close other programs that use the GPU and run the same command to continue.")
