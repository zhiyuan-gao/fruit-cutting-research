"""Compatibility imports for the standalone peeling analysis scripts."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from peeling_env.fruit import (  # noqa: E402, F401
    NAMES,
    PATCHES,
    ROOT,
    local_points,
    recorded_cases,
    sample_dir,
    stroke_depth,
    tissue_colors,
    tissue_profile,
)
