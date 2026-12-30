"""Training a player for the Jokerless challenge. See docs/TRAINING.md.

ROOT is the working folder that holds the tables and the data. A long job can run from a copy of this package, so that the code may be edited
meanwhile; BALATRO_ROOT then points back here."""

import os
from pathlib import Path

ROOT = Path(os.environ.get("BALATRO_ROOT") or Path(__file__).resolve().parents[1])
DATA = ROOT / "data" / "training"
# PyTorch starts a dozen compiler processes and keeps its cache in /tmp by default, which can use up the memory of a small machine
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / "data" / "torch-cache"))
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")  # less wasted graphics memory
