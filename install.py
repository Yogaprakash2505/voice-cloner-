"""One-time setup: private Python environment, VoxCPM code and base voice model."""
import argparse
import io
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VOXCPM_TAG = "2.0.3"
MODEL_ID = "openbmb/VoxCPM1.5"
NEED_GB = 12
MAX_PATH = 120  # Windows cannot load PyTorch's libraries from paths over 260 characters


def run(*cmd):
    print("\n>", " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def fetch_voxcpm(target):
    """Download VoxCPM's source as a zip: git itself fails when the folder path is very long."""
    url = f"https://github.com/OpenBMB/VoxCPM/archive/refs/tags/{VOXCPM_TAG}.zip"
    print("\n> download", url, flush=True)
    with urllib.request.urlopen(url, timeout=60) as r:
        archive = zipfile.ZipFile(io.BytesIO(r.read()))
    # The training script goes last because its presence marks the download as complete.
    for item in sorted(archive.infolist(), key=lambda i: "/scripts/" in i.filename):
        parts = item.filename.split("/")[1:]  # drop the "VoxCPM-x.y.z" folder
        wanted = parts[0] == "src" or parts in (["LICENSE"], ["scripts", "train_voxcpm_finetune.py"])
        if item.is_dir() or not wanted or ".." in parts:
            continue
        path = target.joinpath(*parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(archive.read(item))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cpu", action="store_true", help="install without GPU support (slow; no training)")
    ap.add_argument("--with-import", action="store_true",
                    help="also install speech recognition for the 'import' command")
    args = ap.parse_args()

    if not (3, 10) <= sys.version_info[:2] <= (3, 12):
        sys.exit("Please run this with Python 3.10, 3.11 or 3.12. On Windows: py -3.12 install.py")

    if sys.platform == "win32" and len(str(ROOT)) > MAX_PATH:
        sys.exit(f"This folder's path is too long for Windows to load PyTorch from:\n{ROOT}\n"
                 "Move the project somewhere shorter, such as C:\\voice-cloner, and run install.py again.")

    py = ROOT / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    model_dir = ROOT / "models" / "VoxCPM1.5"
    free = shutil.disk_usage(ROOT).free / 1e9
    if not py.exists() and free < NEED_GB:
        sys.exit(f"Only {free:.1f} GB free. Please free up space: setup needs about {NEED_GB} GB.")

    if not py.exists():
        run(sys.executable, "-m", "venv", ROOT / ".venv")
    pip = [py, "-m", "pip", "install", "--no-cache-dir"]

    gpu = not args.cpu and shutil.which("nvidia-smi") is not None
    if not gpu:
        print("No NVIDIA GPU selected: speech will be slow and training is not available.")
    # 2.8 is deliberate: its CUDA 12.8 build supports RTX 50 cards, and torchaudio 2.9+
    # can only load audio through extra FFmpeg libraries that are awkward on Windows.
    if sys.platform == "darwin":
        run(*pip, "torch==2.8.0", "torchaudio==2.8.0")
    else:
        index = "https://download.pytorch.org/whl/" + ("cu128" if gpu else "cpu")
        run(*pip, "torch==2.8.0", "torchaudio==2.8.0", "--index-url", index)
    run(*pip, "-r", ROOT / "requirements.txt")
    if args.with_import:
        run(*pip, "-r", ROOT / "requirements-import.txt")

    vendor = ROOT / "vendor" / "VoxCPM"
    if not (vendor / "scripts" / "train_voxcpm_finetune.py").exists():
        fetch_voxcpm(vendor)

    run(py, "-c",
        "import sys; from huggingface_hub import snapshot_download as d; d(sys.argv[1], local_dir=sys.argv[2])",
        MODEL_ID, model_dir)
    print("\nSetup finished. Next: record your voice (see README.md, step 2).")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as e:
        sys.exit(f"\nSetup stopped because a step failed (exit code {e.returncode}). "
                 "Fix the error above and run install.py again; finished steps are reused.")
