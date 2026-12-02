"""Small shared toolkit for the Seeing Speech projects (data loading, U-Net, training, plots)."""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
SMOKE = bool(os.environ.get("RTMRI_SMOKE"))  # set by `run_all.py --smoke`: tiny runs that never touch real outputs


def out_dir(project_dir, name):
    """results/, checkpoints/, figures/ (or results_smoke/ ... during a smoke test)."""
    return Path(project_dir) / (f"{name}_smoke" if SMOKE else name)
