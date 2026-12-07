#!/usr/bin/env python3
"""Preprocess xyz (BOP) data into a dataset folder readable by ``train.py``.

This module reuses the helper functions from ``dataset_creation_functions.py``
(``read_scene_gt``, ``get_image``, ``get_masks``, ``calculate_all_pc``,
``choose_test_cams``, ``write_c2m_json``, ``write_c2m_json_test_train``) to turn a
single xyz scene + image into the ``images/``, ``mask_visib_gt/``, ``mask_gt/``
folders plus ``transforms*.json`` that the reflections ``train.py`` consumes.

It then runs Marigold-V2 inference for normals and attaches the resulting normal
map to the dataset (copies ``<stem>_normal.png`` into ``images/`` and adds the
top-level ``normal_path`` key to every ``transforms*.json``).

Example
-------
    from xyz_data_preprocessing import create_dataset_from_xyz, run_marigold_normals

    out = create_dataset_from_xyz(
        xyz_base_folder=XYZ_DATA_ROOT / "val",
        scene="000005",
        image_name="35",
        folder_out=DATA_ROOT / "000005_35",
    )
    run_marigold_normals(out)
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

# Reuse the low-level helpers from the existing dataset-creation module.
from dataset_creation_functions import (
    read_scene_gt,
    get_image,
    get_masks,
    calculate_all_pc,
    choose_test_cams,
    write_c2m_json,
    write_c2m_json_test_train,
    get_camera_K,
)

# Central, env-overridable path configuration (see paths.py).
from paths import (
    DATA_ROOT,
    XYZ_DATA_ROOT,
    INFER_OUT_ROOT,
    MARIGOLD_DIR,
    MARIGOLD_PYTHON,
)

# ---------------------------------------------------------------------------
# Marigold-V2 configuration
# ---------------------------------------------------------------------------
INFER_SCRIPT = MARIGOLD_DIR / "scripts" / "infer.py"

# modality -> visualization sub-folder produced by scripts/infer.py
MODALITY_FOLDER = {
    "normals": "visualizations/normals",
    "depth": "visualizations/depth_spectral",
    "albedo": "visualizations/albedo",
}
# modality -> suffix attached to the copied image
MODALITY_SUFFIX = {
    "normals": "normal",
    "depth": "depth",
    "albedo": "albedo",
}


# ---------------------------------------------------------------------------
# Dataset creation from xyz data
# ---------------------------------------------------------------------------
def create_dataset_from_xyz(
    xyz_base_folder: str,
    scene: str,
    image_name: str,
    folder_out: str,
    mm_to_m: bool = True,
    split: float = 0.9,
    camera_name: str = "xyz",
) -> Path:
    """Create a dataset folder readable by ``train.py`` from a single xyz image.

    Parameters
    ----------
    xyz_base_folder : str
        Base folder containing the xyz scenes, e.g. ``DATA_ROOT / "xyzibd/val"``.
    scene : str
        Scene sub-folder name, e.g. ``"000005"``.
    image_name : str
        Which image (frame) of the scene to use, e.g. ``"35"``.
    folder_out : str
        Destination folder for the created dataset (created if missing).
    mm_to_m : bool
        Whether the xyz object translations are in mm and must be converted to m.
    split : float
        Fraction of instances used for training (rest go to the test split).
    camera_name : str
        Which camera of the xyz scene to use (``"xyz"``, ``"realsense"``, ...).

    Returns
    -------
    Path
        The created dataset folder (``folder_out``).
    """
    folder = os.path.join(xyz_base_folder, scene)
    # The helper functions expect a trailing slash on the source folder path.
    if not folder.endswith(os.sep):
        folder += os.sep
    folder_out = str(folder_out)
    # The helper functions write transforms as ``folder_out + "transforms.json"``,
    # so folder_out must end with a trailing slash to land inside the folder.
    if not folder_out.endswith(os.sep):
        folder_out += os.sep
    os.makedirs(folder_out, exist_ok=True)

    # --- camera intrinsics + GT object poses --------------------------------
    camera_data = read_scene_gt(folder, "camera", camera_name)
    object_data = read_scene_gt(folder, "object", camera_name)

    # --- source image -------------------------------------------------------
    image = get_image(folder, image_name, camera_name)
    os.makedirs(os.path.join(folder_out, "images"), exist_ok=True)
    cv2.imwrite(
        os.path.join(folder_out, "images", f"{int(image_name):06d}_000000.png"),
        image,
    )

    # --- per-instance poses -------------------------------------------------
    _, _, _, _, c2ms = calculate_all_pc(
        camera_data, object_data, image_name, 0.03, mm_to_m
    )

    # --- masks (copied into mask_visib_gt/ and mask_gt/) --------------------
    masks_visib = get_masks(
        folder, image_name, camera_name, folder_out, image, "mask_visib"
    )
    os.makedirs(os.path.join(folder_out, "mask_visib_gt"), exist_ok=True)
    for idx, mask_visib in enumerate(masks_visib):
        cv2.imwrite(
            os.path.join(
                folder_out, "mask_visib_gt", f"{int(image_name):06d}_{idx:06d}.png"
            ),
            mask_visib,
        )

    masks = get_masks(folder, image_name, camera_name, folder_out, image, "mask")
    os.makedirs(os.path.join(folder_out, "mask_gt"), exist_ok=True)
    for idx, mask in enumerate(masks):
        cv2.imwrite(
            os.path.join(folder_out, "mask_gt", f"{int(image_name):06d}_{idx:06d}.png"),
            mask,
        )

    # --- transforms (train / test / full) -----------------------------------
    K = get_camera_K(camera_data, image_name)
    c2ms_train, c2ms_test, c2ms_train_idx, c2ms_test_idx = choose_test_cams(
        c2ms, split=split
    )
    write_c2m_json_test_train(
        c2ms_train, c2ms_test, c2ms_train_idx, c2ms_test_idx,
        K, image_name, image, folder_out, da3_depth=False,
    )
    write_c2m_json(c2ms, K, image_name, image, folder_out, da3_depth=False)

    print(f"\nDataset created at {folder_out}")
    return Path(folder_out)


# ---------------------------------------------------------------------------
# Marigold-V2 normal inference
# ---------------------------------------------------------------------------
def source_images_from_transforms(dataset_dir: Path) -> list[Path]:
    """Return the absolute paths of the source images referenced by the transforms
    files (via 'file_path'), deduplicated."""
    transforms_files = sorted(glob.glob(str(dataset_dir / "transforms*.json")))
    seen: dict[Path, None] = {}
    for tf in transforms_files:
        try:
            with open(tf) as f:
                data = json.load(f)
        except Exception:
            continue
        for frame in data.get("frames", []):
            fp = frame.get("file_path")
            if not fp:
                continue
            p = dataset_dir / fp
            if p.exists():
                seen.setdefault(p.resolve(), None)
    if not seen:
        print(
            f"  !! {dataset_dir.name}: no source images found in transforms, "
            "falling back to all PNGs in images/",
            file=sys.stderr,
        )
        return sorted((dataset_dir / "images").glob("*.png"))
    return [Path(p) for p in seen]


def run_marigold_inference(
    name: str, images_dir: Path, sources: list[Path], modalities: list[str]
) -> Path:
    """Stage only the source images (as hardlinks) and run Marigold infer for each
    modality. Returns the staging output dir."""
    staging = INFER_OUT_ROOT / name
    staging.mkdir(parents=True, exist_ok=True)
    work = staging / "source_images"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    # Start from a clean output area so stale predictions are never picked up.
    stale_out = staging / "images"
    if stale_out.exists():
        shutil.rmtree(stale_out)
    for src in sources:
        dst = work / src.name
        if not dst.exists():
            try:
                os.link(src, dst)  # cheap hard link (same filesystem)
            except OSError:
                shutil.copy2(src, dst)
    for modality in modalities:
        print(f"[{name}] Running Marigold inference: {modality} ({len(sources)} image(s))")
        cmd = [
            str(MARIGOLD_PYTHON),
            str(INFER_SCRIPT),
            "--modality", modality,
            "--image_dir", str(work),
            "--output_dir", str(staging),
        ]
        subprocess.run(cmd, cwd=str(MARIGOLD_DIR), check=True)
    return staging


def collect_outputs(
    staging: Path, images_dir: Path, sources: list[Path], modalities: list[str]
) -> dict:
    """Copy Marigold visualisations into images_dir with ``_<suffix>`` names.

    Marigold writes:  <staging>/images/visualizations/<folder>/<rel>/<stem>.png
    Only outputs whose stem matches a staged source stem are copied back.

    Returns {suffix: [destination_path, ...]}.
    """
    src_stems = {Path(s).stem for s in sources}
    copied: dict[str, list[Path]] = {}
    for modality in modalities:
        folder = staging / "images" / MODALITY_FOLDER[modality]
        suffix = MODALITY_SUFFIX[modality]
        paths = sorted(folder.rglob("*.png"))
        if not paths:
            print(f"  !! no {suffix} predictions found under {folder}", file=sys.stderr)
            continue
        dest_list: list[Path] = []
        for src in paths:
            if src.stem not in src_stems:
                continue
            name = f"{src.stem}_{suffix}{src.suffix}"
            dest = images_dir / name
            shutil.copy2(src, dest)
            dest_list.append(dest)
        copied[suffix] = dest_list
        print(f"  [{suffix}] copied {len(dest_list)} image(s) -> {images_dir}")
    return copied


def update_transforms(dataset_dir: Path, suffix_dest: dict, indent: int = 4) -> None:
    """Add the top-level ``normal_path`` key to every ``transforms*.json``."""
    transforms_files = sorted(glob.glob(str(dataset_dir / "transforms*.json")))
    if not transforms_files:
        print(f"[{dataset_dir.name}] no transforms*.json found, skipping", file=sys.stderr)
        return

    # Derive the shared stem from the primary transform file.
    primary = dataset_dir / "transforms.json"
    stems: set[str] = set()
    if primary.exists():
        try:
            with open(primary) as f:
                for frame in json.load(f).get("frames", []):
                    fp = frame.get("file_path")
                    if fp:
                        stems.add(Path(fp).name)
        except Exception:
            stems = set()
    if not stems:
        try:
            with open(transforms_files[0]) as f:
                for frame in json.load(f).get("frames", []):
                    fp = frame.get("file_path")
                    if fp:
                        stems.add(Path(fp).name)
        except Exception:
            stems = set()
    if not stems:
        stem = "frame"
    else:
        stem = sorted(stems)[0]
        if len(stems) > 1:
            print(
                f"  !! {dataset_dir.name}: multiple stems {sorted(stems)}, using '{stem}'"
            )

    stem_base = Path(stem).stem
    normal_file = f"images/{stem_base}_normal.png"

    for tf in transforms_files:
        with open(tf) as f:
            data = json.load(f)
        data["normal_path"] = normal_file
        tmp = tf + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f, indent=indent)
            f.write("\n")
        os.replace(tmp, tf)
        print(f"  [transforms] updated {Path(tf).name}  (normal_path={normal_file})")


def run_marigold_normals(
    dataset_dir: str | Path,
    modalities: list[str] | None = None,
) -> Path:
    """Run Marigold-V2 inference for normals on a dataset and attach the result.

    Copies ``<stem>_normal.png`` into ``images/`` and adds the top-level
    ``normal_path`` key to every ``transforms*.json`` in the dataset folder.

    Parameters
    ----------
    dataset_dir : str | Path
        The dataset folder created by :func:`create_dataset_from_xyz`.
    modalities : list[str] | None
        Which modalities to run. Defaults to ``["normals"]``.

    Returns
    -------
    Path
        The dataset folder (unchanged).
    """
    dataset_dir = Path(dataset_dir)
    if modalities is None:
        modalities = ["normals"]
    images_dir = dataset_dir / "images"
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"dataset dir missing: {dataset_dir}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"images dir missing: {images_dir}")

    name = dataset_dir.name
    sources = source_images_from_transforms(dataset_dir)
    staging = run_marigold_inference(name, images_dir, sources, modalities)
    copied = collect_outputs(staging, images_dir, sources, modalities)
    update_transforms(dataset_dir, copied)
    return dataset_dir


# ---------------------------------------------------------------------------
# Convenience: full pipeline in one call
# ---------------------------------------------------------------------------
def preprocess_xyz_dataset(
    xyz_base_folder: str,
    scene: str,
    image_name: str,
    folder_out: str,
    mm_to_m: bool = True,
    split: float = 0.9,
    camera_name: str = "xyz",
    with_normals: bool = True,
) -> Path:
    """Create a dataset from xyz data and (optionally) attach Marigold normals."""
    out = create_dataset_from_xyz(
        xyz_base_folder=xyz_base_folder,
        scene=scene,
        image_name=image_name,
        folder_out=folder_out,
        mm_to_m=mm_to_m,
        split=split,
        camera_name=camera_name,
    )
    if with_normals:
        run_marigold_normals(out)
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Preprocess xyz data into a train.py-readable dataset "
                    "and attach Marigold-V2 normals."
    )
    parser.add_argument("--xyz_base", required=True,
                        help="Base folder containing the xyz scenes, e.g. "
                             "<DATA_ROOT>/xyzibd/val")
    parser.add_argument("--scene", required=True,
                        help="Scene sub-folder name, e.g. 000005")
    parser.add_argument("--image_name", required=True,
                        help="Which image (frame) of the scene to use, e.g. 35")
    parser.add_argument("--folder_out", required=True,
                        help="Destination folder for the created dataset")
    parser.add_argument("--no_mm_to_m", action="store_true",
                        help="Do NOT convert xyz translations from mm to m")
    parser.add_argument("--split", type=float, default=0.9,
                        help="Fraction of instances used for training (default 0.9)")
    parser.add_argument("--camera_name", default="xyz",
                        help="Which camera of the xyz scene to use (default 'xyz')")
    parser.add_argument("--no_normals", action="store_true",
                        help="Skip Marigold-V2 normal inference")
    args = parser.parse_args()

    preprocess_xyz_dataset(
        xyz_base_folder=args.xyz_base,
        scene=args.scene,
        image_name=args.image_name,
        folder_out=args.folder_out,
        mm_to_m=not args.no_mm_to_m,
        split=args.split,
        camera_name=args.camera_name,
        with_normals=not args.no_normals,
    )
