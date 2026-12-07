#!/usr/bin/env python3
"""Example main script that preprocesses xyz data into train.py-readable datasets.

This script demonstrates how to use the functions from
``xyz_data_preprocessing.py``. Edit the ``DATASETS`` list below to select which
xyz scenes + images to process, then run:

    python eigenes/xyz_data_preprocessing_main.py

Each entry creates a dataset folder (``folder_out``) with ``images/``,
``mask_visib_gt/``, ``mask_gt/`` and ``transforms*.json``, then runs Marigold-V2
inference for normals and attaches the normal map (``normal_path``) to the
transforms.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make sure the eigenes folder is importable.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from paths import DATA_ROOT, XYZ_DATA_ROOT
from xyz_data_preprocessing import preprocess_xyz_dataset

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# All paths are derived from paths.py (see paths.py). The xyz data root is
# XYZ_DATA_ROOT (default <DATA_ROOT>/xyzibd, override with SIMILR_XYZ_DATA_ROOT);
# generated datasets are written under DATA_ROOT (override with SIMILR_DATA_ROOT).
XYZ_BASE = XYZ_DATA_ROOT / "val"
OUT_BASE = DATA_ROOT

# Each entry: (scene, image_name, folder_out_name)
#   scene       : xyz scene sub-folder under XYZ_BASE, e.g. "000005"
#   image_name  : which image (frame) of the scene to use, e.g. "35"
#   folder_out  : output dataset folder name under OUT_BASE, e.g. "000005_35"
DATASETS = [
    #("000005", "35", "000005_35_test"),
    # ("000010", "33", "000010_33"),
    ("000015", "14", "000015_14_test"),
    # ("000020", "28", "000020_28"),
    # ("000025", "41", "000025_41"),
    # ("000030", "34", "000030_34"),
    # ("000040", "17", "000040_17"),
    # ("000050", "33", "000050_33"),
    # ("000060", "6", "000060_6"),
]

# Shared options
MM_TO_M = True          # xyz translations are in mm -> convert to m
SPLIT = 0.9             # fraction of instances used for training
CAMERA_NAME = "realsense"     # which camera of the xyz scene to use: options: xyz, rgb, photoneo, gray, realsense
WITH_NORMALS = True     # run Marigold-V2 normal inference ,requires Marigold-V2 installed and in PATH


def main() -> None:
    for scene, image_name, out_name in DATASETS:
        folder_out = str(Path(OUT_BASE) / out_name)
        print(f"\n{'='*70}\nProcessing scene={scene} image={image_name} -> {folder_out}\n{'='*70}")
        preprocess_xyz_dataset(
            xyz_base_folder=XYZ_BASE,
            scene=scene,
            image_name=image_name,
            folder_out=folder_out,
            mm_to_m=MM_TO_M,
            split=SPLIT,
            camera_name=CAMERA_NAME,
            with_normals=WITH_NORMALS,
        )
    print("\nDone.")


if __name__ == "__main__":
    main()
