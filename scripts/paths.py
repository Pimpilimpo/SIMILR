#!/usr/bin/env python3
"""Central path configuration for the xyz data preprocessing scripts.

All paths used by the xyz data scripts are derived from a small set of roots so
that nothing is hardcoded. Every value can be overridden with an environment
variable, which makes the scripts portable across machines.

Roots
-----
REPO_ROOT
    The ``sphericalvoronoi`` repository folder (parent of ``scripts/``).
    Derived automatically from this file's location.

DATA_ROOT
    Base folder for all input/output data (xyz scenes, generated datasets,
    Marigold staging output). Defaults to ``<REPO_ROOT>/data`` but is normally
    set via the ``SIMILR_DATA_ROOT`` environment variable, e.g.::

        export SIMILR_DATA_ROOT=/path/to/data/root

XYZ_DATA_ROOT
    Base folder for the xyz (BOP) data. Defaults to ``<DATA_ROOT>/xyzibd`` but
    can be set independently via ``SIMILR_XYZ_DATA_ROOT`` (the xyz and Dup data
    do not need to live under the same root).

DUP_DATA_ROOT
    Base folder for the Dup data. Defaults to ``<DATA_ROOT>/Dup`` but can be
    set independently via ``SIMILR_DUP_DATA_ROOT``.

MARIGOLD_DIR
    Folder containing the Marigold-V2 repository (with ``scripts/infer.py``).
    Defaults to ``<REPO_ROOT>/marigold-v2``. Override with ``MARIGOLD_DIR``.

MARIGOLD_PYTHON
    Python interpreter of the dedicated Marigold-V2 conda environment.
    Defaults to ``<CONDA_BASE>/envs/marigold-v2/bin/python``. Override with
    ``MARIGOLD_PYTHON``.

INFER_OUT_ROOT
    Where Marigold stages its predictions (keyed by dataset name).
    Defaults to ``<DATA_ROOT>/output/marigold_v2``. Override with
    ``MARIGOLD_OUT_ROOT``.
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Repository root (derived from this file's location)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Data root (all input/output data lives under here)
# ---------------------------------------------------------------------------
DATA_ROOT = Path(
    os.environ.get("SIMILR_DATA_ROOT", str(REPO_ROOT / "data"))
).expanduser()

# ---------------------------------------------------------------------------
# Dataset-specific roots (xyz and Dup may live in different folders)
# ---------------------------------------------------------------------------
# xyz (BOP) data root. Defaults to <DATA_ROOT>/xyzibd; override with
# SIMILR_XYZ_DATA_ROOT.
XYZ_DATA_ROOT = Path(
    os.environ.get("SIMILR_XYZ_DATA_ROOT", str(DATA_ROOT / "xyzibd"))
).expanduser()

# Dup data root. Defaults to <DATA_ROOT>/Dup; override with SIMILR_DUP_DATA_ROOT.
DUP_DATA_ROOT = Path(
    os.environ.get("SIMILR_DUP_DATA_ROOT", str(DATA_ROOT / "Dup"))
).expanduser()

# ---------------------------------------------------------------------------
# Marigold-V2 configuration
# ---------------------------------------------------------------------------
# Folder containing the Marigold-V2 repository (with scripts/infer.py).
MARIGOLD_DIR = Path(
    os.environ.get("MARIGOLD_DIR", str(REPO_ROOT / "marigold-v2"))
).expanduser()

# Python interpreter inside the dedicated marigold-v2 conda environment.
# Defaults to the conda env created by setup_marigold.sh.
def _default_marigold_python() -> Path:
    conda_base = Path(os.environ.get("CONDA_PREFIX", "")).parent
    if conda_base.name == "envs":
        return conda_base / "marigold-v2" / "bin" / "python"
    # Fall back to a common Miniconda location.
    return Path.home() / "miniconda3" / "envs" / "marigold-v2" / "bin" / "python"


MARIGOLD_PYTHON = Path(
    os.environ.get("MARIGOLD_PYTHON", str(_default_marigold_python()))
).expanduser()

# Where Marigold writes its staged predictions (keyed by dataset name).
INFER_OUT_ROOT = Path(
    os.environ.get("MARIGOLD_OUT_ROOT", str(DATA_ROOT / "output" / "marigold_v2"))
).expanduser()
