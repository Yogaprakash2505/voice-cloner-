import argparse
import shutil
import sys
import time
from pathlib import Path

from .dataset import MIN_TRAIN_CLIPS, Voice
from .paths import MODEL, OUTPUT, ROOT, TRAIN_SCRIPT, UserError


def doctor():
    import torch
    gpu = torch.cuda.is_available()
    print("Voice model:   ", "ready" if (MODEL / "config.json").exists() else "MISSING - run install.py")
    print("Training code: ", "ready" if TRAIN_SCRIPT.exists() else "MISSING - run install.py")
    if gpu:
        p = torch.cuda.get_device_properties(0)
        torch.ones(8, device="cuda").sum().item()  # fails if this PyTorch build lacks the GPU
        print(f"GPU:            {p.name}, {p.total_memory / 1e9:.1f} GB")
    else:
        print("GPU:            none - speech will be slow and training is not available")
    print(f"Free disk:      {shutil.disk_usage(ROOT).free / 1e9:.1f} GB")


def status(voice):
    rows = voice.usable()
    print(f"{voice.name}: {len(rows)} clips, {sum(r['duration'] for r in rows) / 60:.1f} minutes")
    if voice.checkpoint():
        print("Trained: yes")
    elif len(rows) >= MIN_TRAIN_CLIPS:
        print("Trained: no (enough clips to train)")
    else:
        print(f"Trained: no ({MIN_TRAIN_CLIPS - len(rows)} more clips needed to train)")


def parser():
    ap = argparse.ArgumentParser(prog="voice", description="Clone and train your own voice.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="check that this computer is ready")
    ui = sub.add_parser("ui", help="open the local web page")
    ui.add_argument("--port", type=int, default=8765)
    ui.add_argument("--no-browser", action="store_true")
    for name, text in [("record", "record sentences with your microphone"),
                       ("import", "add existing recordings"),
                       ("status", "show what has been recorded and trained"),
                       ("train", "train the model on your recordings"),
                       ("say", "turn text into speech")]:
        p = sub.add_parser(name, help=text)
        p.add_argument("voice", help="a name for the voice, e.g. my-voice")
        if name == "import":
            p.add_argument("files", nargs="+")
            p.add_argument("--language", default="en")
        elif name == "train":
            p.add_argument("--steps", type=int)
            p.add_argument("--fresh", action="store_true", help="start again instead of continuing")
        elif name == "say":
            src = p.add_mutually_exclusive_group(required=True)
            src.add_argument("--text")
            src.add_argument("--file", type=Path, help="a .txt script")
            p.add_argument("--out", type=Path)
            p.add_argument("--untrained", action="store_true", help="ignore training, for comparison")
            p.add_argument("--checkpoint", type=int, metavar="STEP", help="use an earlier training step")
            p.add_argument("--seed", type=int, help="repeat the same result")
            p.add_argument("--quality", type=int, default=10, help="more is slower (default 10)")
            p.add_argument("--guidance", type=float, default=2.0)
    return ap


def main(argv=None):
    args = parser().parse_args(argv)
    if args.cmd == "doctor":
        return doctor()
    if args.cmd == "ui":
        from .server import serve
        return serve(args.port, not args.no_browser)
    voice = Voice(args.voice)
    if args.cmd == "record":
        from .record import record
        record(voice)
        status(voice)
    elif args.cmd == "import":
        from .importer import import_files
        import_files(voice, args.files, args.language)
        status(voice)
    elif args.cmd == "status":
        status(voice)
    elif args.cmd == "train":
        if args.steps is not None and args.steps < 1:
            raise UserError("--steps must be at least 1.")
        from .train import train
        train(voice, args.steps, args.fresh)
        print(f"\nDone. '{voice.name}' is trained and 'say' will now use it.")
    else:
        from .speak import speak
        if args.file and not args.file.is_file():
            raise UserError(f"File not found: {args.file}")
        text = args.text if args.text is not None else args.file.read_text(encoding="utf-8-sig")
        checkpoint = None if args.untrained else voice.checkpoint(args.checkpoint)
        out = args.out or OUTPUT / f"{voice.name}-{time.strftime('%Y%m%d-%H%M%S')}.wav"
        print(f"Using the {'trained' if checkpoint else 'instantly cloned'} voice.")
        seconds = speak(voice, text, out, checkpoint, args.seed, args.quality, args.guidance)
        print(f"Saved {seconds:.1f} seconds of speech to {out}")


if __name__ == "__main__":
    try:
        main()
    except UserError as e:
        sys.exit(f"Error: {e}")
    except (KeyboardInterrupt, EOFError):
        sys.exit("\nStopped.")
