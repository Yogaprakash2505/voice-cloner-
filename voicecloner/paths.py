from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VOICES = ROOT / "voices"
OUTPUT = ROOT / "output"
MODEL = ROOT / "models" / "VoxCPM1.5"
VENDOR = ROOT / "vendor" / "VoxCPM"
TRAIN_SCRIPT = VENDOR / "scripts" / "train_voxcpm_finetune.py"
PROMPTS = ROOT / "prompts" / "english.txt"


class UserError(Exception):
    """A problem the user can fix; shown without a traceback."""


def require_install():
    if not (MODEL / "config.json").exists() or not TRAIN_SCRIPT.exists():
        raise UserError("Setup is not finished. Run install.py first (see README.md, step 1).")
