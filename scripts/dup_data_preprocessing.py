#!/usr/bin/env python3
"""Preprocess Dup data into a ``moomins_format`` folder readable by ``train.py``.

This script takes the raw Dup preprocessing outputs (which already contain the
SfM initialization results) and writes them into the ``moomins_format``
structure that the reflections ``train.py`` consumes, **without re-running SfM**.

Input (per object, e.g. ``data/Dup/train_split/airplane/``)::

    train/000_rgb.png            - source image
    train/000_instance_seg.png   - instance segmentation
    transforms_train.json        - reference camera pose + focal (NeuS frame)
    object_pred_pose.json        - per-instance object-to-world poses (NeuS frame)
    points_world.npy             - point cloud (NeuS frame)
    non_empty_indexes.txt        - valid instance indices

Output (per object, e.g. ``.../airplane/moomins_format/``)::

    images/000_rgb.png           - copied source image
    masks/000000.png, ...        - per-instance binary masks
    sparse/0/points3D.ply        - point cloud in raw COLMAP frame
    transforms_colmap.json       - full transforms (raw COLMAP frame)
    transforms_train_colmap.json - train split
    transforms_test_colmap.json  - test split
    images/000_rgb_normal.png    - Marigold normal map (if ``--with_normals``)
    normal_path in transforms    - reference to the normal map

For synthetic objects that provide Blender ground-truth poses
(``blender_object_gt_pose.json`` + ``blender_camera_gt_pose.json``), the script
also writes BOP-style GT transforms (``transforms.json``,
``transforms_train.json``, ``transforms_test.json``) into the same folder, using
the exact frame order / file paths / intrinsics from the COLMAP transforms but
replacing ``transform_matrix`` with the Blender ground-truth camera-to-object
pose (mirrors SfD ``7_2_generate_gt_transforms.py``).

The point cloud and poses are converted from the NeuS frame (as stored in
``points_world.npy`` / ``object_pred_pose.json``) to the raw COLMAP frame using
the same math as SfD's ``create_sparse.py`` (``recover_raw_points`` /
``derive_camera_poses``). This keeps the point cloud and the transforms in the
SAME coordinate system, which is what ``train.py``'s initialization requires.

Example
-------
    from dup_data_preprocessing import preprocess_dup_object

    out = preprocess_dup_object(
        instance_dir=DUP_DATA_ROOT / "train_split/airplane",
        with_normals=True,
    )
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

# Reuse the Marigold-V2 normal inference helpers from the xyz preprocessing.
from xyz_data_preprocessing import run_marigold_normals

# Central, env-overridable path configuration (see paths.py).
from paths import DUP_DATA_ROOT

# ---------------------------------------------------------------------------
# Coordinate-frame helpers (mirrors SfD create_sparse.py)
# ---------------------------------------------------------------------------
# The NeuS -> raw COLMAP axis flip used by SfD's `to_neus` convention.
_FLIP3 = np.array([1.0, -1.0, -1.0])

# OpenCV (y-down, z-forward) -> OpenGL/Blender (y-up, z-backward) axis change.
_CHANGE_Z = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)


def _load_stage7_outputs(instance_dir: str | Path):
    """Load transforms_train.json + object_pred_pose.json.

    Returns ``(focal, ref_camera_c2w, object_o2w)`` where ``ref_camera_c2w`` is
    the 4x4 camera-to-world of the shared reference camera and ``object_o2w``
    maps instance index -> 4x4 object-to-world pose (both in the NeuS frame).
    """
    transforms_path = os.path.join(instance_dir, "transforms_train.json")
    obj_pose_path = os.path.join(instance_dir, "object_pred_pose.json")

    for p in (transforms_path, obj_pose_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"Stage-7 output missing: {p}")

    with open(transforms_path) as f:
        transforms = json.load(f)
    if not transforms.get("frames"):
        raise ValueError(f"{transforms_path} has no frames")

    focal = float(transforms.get("focal", 800.0))
    ref_camera_c2w = np.asarray(
        transforms["frames"][0]["transform_matrix"], dtype=np.float64
    )

    with open(obj_pose_path) as f:
        obj_pose = json.load(f)

    object_o2w = {}
    for key, M in obj_pose.items():
        # key like "<object_name>_00" -> instance index 0
        inst_idx = int(key.rsplit("_", 1)[1])
        object_o2w[inst_idx] = np.asarray(M, dtype=np.float64)

    return focal, ref_camera_c2w, object_o2w


def _blender_to_opencv(M: np.ndarray) -> np.ndarray:
    """Apply SfD's NeuS -> raw COLMAP pose flip (an involution).

    Negates the rotation vector's y/z and the translation's y/z, converting a
    pose from the NeuS / flipped frame back to the raw COLMAP frame.
    """
    try:
        from scipy.spatial.transform import Rotation
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("scipy is required for the pose flip") from e

    flip = _FLIP3
    R = M[:3, :3]
    R2 = Rotation.from_matrix(R).as_rotvec() * flip
    R2 = Rotation.from_rotvec(R2).as_matrix()
    t2 = M[:3, 3] * flip
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = R2
    out[:3, 3] = t2
    return out


def _derive_camera_poses(ref_camera_c2w: np.ndarray, object_o2w: dict) -> dict:
    """Recover per-instance world->camera poses in the raw COLMAP frame.

    ``object_pred_pose`` and ``transforms_train`` live in the NeuS / flipped
    frame; ``points_world.npy`` points live in the raw COLMAP frame. To make
    poses and points agree in the raw COLMAP frame::

        neus_w2c[i] = inv(ref_camera_c2w) @ object_o2w[i]
        raw_w2c[i]  = blender_to_opencv(neus_w2c[i])

    Returns a dict mapping ``"{inst_idx:03d}_rgb.png"`` -> 4x4 world->camera.
    """
    inv_ref = np.linalg.inv(ref_camera_c2w)
    poses = {}
    for inst_idx, o2w in object_o2w.items():
        neus_w2c = inv_ref @ o2w
        poses[f"{inst_idx:03d}_rgb.png"] = _blender_to_opencv(neus_w2c)
    return poses


def _recover_raw_points(instance_dir: str | Path, object_o2w: dict) -> np.ndarray:
    """Recover raw-COLMAP-frame 3D points from points_world.npy + object poses.

    The stored NeuS points satisfy ``points_world_i = obj_pose[i] @ [p_flip; 1]``
    with ``p_flip = p_raw * [1, -1, -1]``, so::

        p_flip = inv(obj_pose[i]) @ points_world_i
        p_raw  = p_flip * [1, -1, -1]                          # raw COLMAP frame

    Per-instance observations are concatenated and deduplicated by rounded
    coordinate. Returns an ``(N, 3)`` float array (empty if points_world.npy is
    absent).
    """
    p = os.path.join(instance_dir, "points_world.npy")
    if not os.path.exists(p):
        return np.zeros((0, 3))
    data = np.load(p, allow_pickle=True).item()

    all_pts = []
    for inst_idx, o2w in object_o2w.items():
        key = f"points_world_{inst_idx}"
        if key not in data:
            continue
        pw = np.asarray(data[key], dtype=np.float64).reshape(-1, 3)
        if pw.size == 0:
            continue
        ph = np.concatenate([pw, np.ones((pw.shape[0], 1))], axis=1)
        p_flip = (np.linalg.inv(o2w) @ ph.T).T
        p_flip = p_flip[:, :3] / p_flip[:, 3:4]
        p_raw = p_flip * _FLIP3
        all_pts.append(p_raw)

    if not all_pts:
        return np.zeros((0, 3))
    pts = np.concatenate(all_pts, axis=0)
    # Deduplicate (same raw point observed by multiple instances).
    _, idx = np.unique(np.round(pts, 5), axis=0, return_index=True)
    return pts[np.sort(idx)]


# ---------------------------------------------------------------------------
# Mask splitting (mirrors SfD 7_1 split_instance_masks)
# ---------------------------------------------------------------------------
def _split_instance_masks(
    seg_image_path: str | Path, output_mask_dir: str | Path, n_instances: int
) -> list[str]:
    """Split a single multi-label instance segmentation image into N binary masks.

    SfD encodes instance ``i`` as grayscale value ``(i+1)/N * 255``. Returns the
    list of created mask filenames (``000000.png``, ``000001.png``, ...).
    """
    os.makedirs(output_mask_dir, exist_ok=True)

    seg_img = cv2.imread(str(seg_image_path), cv2.IMREAD_GRAYSCALE)
    if seg_img is None:
        raise FileNotFoundError(f"Cannot read segmentation image: {seg_image_path}")

    mask_files = []
    for inst_idx in range(n_instances):
        expected_value = int((inst_idx + 1) / n_instances * 255)
        binary_mask = (np.abs(seg_img.astype(int) - expected_value) < 10).astype(
            np.uint8
        ) * 255
        mask_filename = f"{inst_idx:06d}.png"
        cv2.imwrite(os.path.join(output_mask_dir, mask_filename), binary_mask)
        mask_files.append(mask_filename)

    return mask_files


def _count_instances(seg_image_path: str | Path) -> int:
    """Count distinct non-zero instance levels in the segmentation image."""
    seg = cv2.imread(str(seg_image_path), cv2.IMREAD_GRAYSCALE)
    if seg is None:
        raise FileNotFoundError(f"Cannot read segmentation image: {seg_image_path}")
    levels = np.unique(seg[seg > 0])
    return len(levels)


# ---------------------------------------------------------------------------
# Source image handling (PNG / EXR)
# ---------------------------------------------------------------------------
def _copy_source_image(rgb_path: str | Path, dst_path: str | Path) -> None:
    """Copy the source image to ``dst_path`` as an 8-bit RGB PNG.

    Handles EXR sources (linear HDR) by converting to sRGB PNG, matching SfD's
    ``7_1 copy_original_image``. PNG/JPG sources are copied as-is.
    """
    rgb_path = str(rgb_path)
    dst_path = str(dst_path)
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)

    if rgb_path.lower().endswith(".exr"):
        import imageio.v2 as imageio
        from PIL import Image

        img = imageio.imread(rgb_path)
        if img.ndim == 3 and img.shape[2] == 4:
            img = img[..., :3]
        # Linear HDR -> sRGB uint8 (clip + inverse gamma), matching 7_1.
        img = np.clip(img, 0, 1)
        img = np.power(img, 1.0 / 2.2)
        img = (img * 255).astype(np.uint8)
        Image.fromarray(img, mode="RGB").save(dst_path)
    else:
        shutil.copy2(rgb_path, dst_path)


# ---------------------------------------------------------------------------
# Point cloud writing (mirrors SfD points_world_to_points3D.write_ply)
# ---------------------------------------------------------------------------
def _write_ply(
    path: str | Path,
    pts: np.ndarray,
    normals: np.ndarray | None = None,
    color: tuple = (180, 180, 180),
) -> None:
    """Write a COLMAP-style PLY (x,y,z,nx,ny,nz,red,green,blue) readable by
    ``fetchPly`` in the reflections dataset reader.

    Parameters
    ----------
    path : str | Path
        Destination PLY path.
    pts : np.ndarray
        ``(N, 3)`` point positions.
    normals : np.ndarray | None
        Optional ``(N, 3)`` normals. Defaults to zeros.
    color : tuple
        RGB colour for every point (default gray).
    """
    from plyfile import PlyData, PlyElement

    os.makedirs(os.path.dirname(path), exist_ok=True)

    if normals is None:
        normals = np.zeros_like(pts)

    dtype = [
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ]
    elements = np.empty(len(pts), dtype=dtype)
    elements["x"] = pts[:, 0]
    elements["y"] = pts[:, 1]
    elements["z"] = pts[:, 2]
    elements["nx"] = normals[:, 0]
    elements["ny"] = normals[:, 1]
    elements["nz"] = normals[:, 2]
    elements["red"] = color[0]
    elements["green"] = color[1]
    elements["blue"] = color[2]

    vertex_element = PlyElement.describe(elements, "vertex")
    PlyData([vertex_element]).write(str(path))


def _write_10k_ply(
    path: str | Path,
    pts: np.ndarray,
    n_samples: int = 10_000,
    poisson_depth: int = 8,
) -> int:
    """Upsample a point cloud to ``n_samples`` points via mesh reconstruction.

    Creates a surface mesh from the input points (Open3D Poisson surface
    reconstruction, after estimating + consistently orienting normals), then
    samples ``n_samples`` points uniformly on that mesh. This is a geometry-
    preserving upsampling method: the denser cloud follows the reconstructed
    surface rather than just duplicating the sparse input.

    The output PLY uses the same COLMAP-style layout as ``points3D.ply``
    (x,y,z,nx,ny,nz,red,green,blue) so it is directly readable by ``fetchPly``
    in the reflections dataset reader (pass ``--sparse_name 10k.ply`` to train.py
    to use it for initialization).

    Parameters
    ----------
    path : str | Path
        Destination PLY path (e.g. ``sparse/0/10k.ply``).
    pts : np.ndarray
        ``(N, 3)`` input point positions (raw COLMAP frame).
    n_samples : int
        Number of points to sample on the reconstructed mesh.
    poisson_depth : int
        Open3D Poisson reconstruction depth (higher = finer detail).

    Returns
    -------
    int
        The number of points actually written (``n_samples`` on success, or the
        original count if mesh reconstruction failed and the input was copied).
    """
    import open3d as o3d

    os.makedirs(os.path.dirname(path), exist_ok=True)

    if len(pts) < 4:
        # Too few points to reconstruct a mesh; just copy the input.
        print(f"  WARNING: only {len(pts)} points, cannot reconstruct mesh for "
              f"{os.path.basename(path)}; copying input instead")
        _write_ply(path, pts)
        return len(pts)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)

    # Estimate + consistently orient normals (required by Poisson).
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=1.0, max_nn=30)
    )
    pcd.orient_normals_consistent_tangent_plane(30)

    try:
        mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=poisson_depth
        )
    except Exception as e:
        print(f"  WARNING: Poisson reconstruction failed ({e}); copying input instead")
        _write_ply(path, pts)
        return len(pts)

    if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
        print(f"  WARNING: empty mesh from Poisson reconstruction; copying input instead")
        _write_ply(path, pts)
        return len(pts)

    # Sample points uniformly on the mesh surface (returns a point cloud with
    # normals inherited from the mesh).
    sampled_pcd = mesh.sample_points_uniformly(number_of_points=n_samples)
    sampled = np.asarray(sampled_pcd.points)
    sampled_normals = np.asarray(sampled_pcd.normals)

    _write_ply(path, sampled, normals=sampled_normals)
    print(f"  Wrote {len(sampled)} upsampled point(s) -> {path}")
    return len(sampled)


# ---------------------------------------------------------------------------
# Transforms creation (mirrors SfD 7_1 create_transforms_from_colmap)
# ---------------------------------------------------------------------------
def _create_transforms(
    poses: dict,
    focal: float,
    w: int,
    h: int,
    output_path: str | Path,
    mask_files: list[str],
    split: float = 0.9,
) -> None:
    """Create transforms_colmap.json / transforms_train_colmap.json /
    transforms_test_colmap.json from the raw-COLMAP-frame world->camera poses.

    Each frame's ``transform_matrix`` is the camera-to-object transform in
    Blender convention: ``c2m = inv(w2c) @ change_z`` (exactly matching SfD's
    ``create_transforms_from_colmap``). The instance index is parsed from the
    pose key (``{inst_idx:03d}_rgb.png``) and used to reference the matching
    binary mask.
    """
    frames = []
    for name in sorted(poses.keys()):
        # Pose keys look like "003_rgb.png" -> instance index 3.
        inst_idx = int(os.path.splitext(name)[0].split("_")[0])
        w2c = poses[name]
        c2m = np.linalg.inv(w2c) @ _CHANGE_Z

        mask_filename = (
            f"masks/{mask_files[inst_idx]}"
            if mask_files is not None and 0 <= inst_idx < len(mask_files)
            else None
        )

        frame = {
            "file_path": "images/000_rgb.png",
            "mask_path": mask_filename,
            "mask_visib_path": mask_filename,
            "mask_gt_path": mask_filename,
            "mask_visib_gt_path": mask_filename,
            "transform_matrix": c2m.tolist(),
            "colmap_im_id": f"{inst_idx + 1:06d}",
            "instance_id": inst_idx,
        }
        frames.append(frame)

    header = {
        "w": w,
        "h": h,
        "fl_x": focal,
        "fl_y": focal,
        "cx": w / 2,
        "cy": h / 2,
        "camera_model": "SIMPLE_PINHOLE",
    }

    n_train = int(len(frames) * split)
    os.makedirs(output_path, exist_ok=True)

    for fname, subset in [
        ("transforms_colmap.json", frames),
        ("transforms_train_colmap.json", frames[:n_train]),
        ("transforms_test_colmap.json", frames[n_train:]),
    ]:
        out_path = os.path.join(output_path, fname)
        with open(out_path, "w") as f:
            json.dump({**header, "frames": subset}, f, indent=4)
        print(f"  Wrote {len(subset)} frames -> {out_path}")


# ---------------------------------------------------------------------------
# Blender GT transforms (mirrors SfD 7_2_generate_gt_transforms.py)
# ---------------------------------------------------------------------------
def _load_blender_gt_poses(instance_dir: str | Path):
    """Load blender_object_gt_pose.json if it exists.

    Maps ``'<object_name>_<NN>'`` -> 4x4 object-to-world matrix, keyed by the
    integer instance index parsed from each key's own numeric suffix. Returns
    ``None`` if the file does not exist.
    """
    gt_pose_path = os.path.join(instance_dir, "blender_object_gt_pose.json")
    if not os.path.exists(gt_pose_path):
        print(f"  Info: No blender_object_gt_pose.json found at {gt_pose_path}")
        return None

    with open(gt_pose_path) as f:
        gt_data = json.load(f)

    gt_pose_map = {int(key.rsplit("_", 1)[1]): matrix for key, matrix in gt_data.items()}
    print(f"  Loaded Blender GT poses from {gt_pose_path}")
    print(f"    Instance indices: {sorted(gt_pose_map.keys())}")
    return gt_pose_map


def _load_blender_gt_camera_pose(instance_dir: str | Path) -> np.ndarray:
    """Load the single shared camera-to-world pose from blender_camera_gt_pose.json."""
    camera_path = os.path.join(instance_dir, "blender_camera_gt_pose.json")
    if not os.path.exists(camera_path):
        raise FileNotFoundError(
            f"Cannot find {camera_path}. It is required alongside "
            "blender_object_gt_pose.json."
        )
    with open(camera_path) as f:
        camera_meta = json.load(f)
    camera_c2w = np.array(camera_meta["frames"][0]["transform_matrix"], dtype=np.float64)
    print(f"  Loaded Blender GT camera pose from {camera_path}")
    return camera_c2w


def _normalize_rotation_matrix(matrix: np.ndarray) -> np.ndarray:
    """Remove scaling from a 4x4 matrix to get pure rotation + translation.

    Uses the polar factor from an SVD of the 3x3 linear part (correct for
    anisotropic scale), matching SfD's ``normalize_rotation_matrix``.
    """
    mat = np.array(matrix, dtype=np.float64)
    linear = mat[:3, :3]
    t = mat[:3, 3].copy()

    u, _, vh = np.linalg.svd(linear)
    rotation = u @ vh
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vh

    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = t
    return result


def _convert_blender_gt_to_camera_to_object(
    blender_o2w: np.ndarray, blender_camera_c2w: np.ndarray
) -> np.ndarray:
    """Convert Blender object-to-world GT pose to camera-to-object format.

    ``c2o = inv(o2w_object) @ c2w_camera``. Both inputs are already in Blender's
    own OpenGL camera convention, so no ``change_z`` axis flip is applied.
    """
    blender_o2w_normalized = _normalize_rotation_matrix(blender_o2w)
    c2o = np.linalg.inv(blender_o2w_normalized) @ np.asarray(
        blender_camera_c2w, dtype=np.float64
    )
    return c2o


def _create_bop_style_transforms(
    gt_pose_map: dict,
    blender_camera_c2w: np.ndarray,
    reference_frames: list,
    reference_data: dict,
) -> dict:
    """Create BOP-style transforms.json from Blender GT poses.

    Frame order, file paths and mask paths exactly match the reference frames;
    only ``transform_matrix`` is replaced by the Blender ground truth.
    """
    header = {
        "w": reference_data.get("w"),
        "h": reference_data.get("h"),
        "fl_x": reference_data.get("fl_x"),
        "fl_y": reference_data.get("fl_y"),
        "cx": reference_data.get("cx"),
        "cy": reference_data.get("cy"),
        "camera_model": reference_data.get("camera_model", "PINHOLE"),
    }

    if header["w"] is None or header["fl_x"] is None:
        raise ValueError(
            "Reference data must contain camera intrinsics. Make sure the COLMAP "
            "transforms were created first."
        )

    frames = []
    for ref_frame in reference_frames:
        inst_idx = ref_frame.get("instance_id")
        if inst_idx is None:
            print(
                f"  Warning: reference frame has no 'instance_id', skipping "
                f"{ref_frame.get('colmap_im_id')}"
            )
            continue
        if inst_idx not in gt_pose_map:
            print(f"  Warning: No GT pose for instance {inst_idx}, skipping")
            continue

        blender_o2w = gt_pose_map[inst_idx]
        c2o = _convert_blender_gt_to_camera_to_object(blender_o2w, blender_camera_c2w)

        frame = {
            "file_path": ref_frame.get("file_path"),
            "mask_visib_path": ref_frame.get("mask_visib_path"),
            "mask_path": ref_frame.get("mask_path"),
            "mask_visib_gt_path": ref_frame.get("mask_visib_gt_path"),
            "mask_gt_path": ref_frame.get("mask_gt_path"),
            "transform_matrix": c2o.tolist(),
            "colmap_im_id": ref_frame.get("colmap_im_id"),
        }
        if "depth_path" in ref_frame:
            frame["depth_path"] = ref_frame["depth_path"]
        frames.append(frame)

    return {**header, "frames": frames}


def _create_gt_transforms(instance_dir: str | Path, moomins_dir: str | Path) -> bool:
    """Write BOP-style GT transforms into ``moomins_dir`` for synthetic objects.

    Returns ``True`` if GT transforms were written, ``False`` if the object has
    no Blender GT poses (real-world object).
    """
    gt_pose_map = _load_blender_gt_poses(instance_dir)
    if gt_pose_map is None:
        print("  Info: No Blender GT poses (real-world object), skipping GT transforms")
        return False

    blender_camera_c2w = _load_blender_gt_camera_pose(instance_dir)

    # Load the COLMAP transforms to get exact frame order / split / intrinsics.
    def _load(name):
        with open(os.path.join(moomins_dir, name)) as f:
            return json.load(f)

    all_data = _load("transforms_colmap.json")
    train_data = _load("transforms_train_colmap.json")
    test_data = _load("transforms_test_colmap.json")

    bop_all = _create_bop_style_transforms(
        gt_pose_map, blender_camera_c2w, all_data.get("frames", []), all_data
    )
    bop_train = _create_bop_style_transforms(
        gt_pose_map, blender_camera_c2w, train_data.get("frames", []), all_data
    )
    bop_test = _create_bop_style_transforms(
        gt_pose_map, blender_camera_c2w, test_data.get("frames", []), all_data
    )

    for fname, bop in [
        ("transforms.json", bop_all),
        ("transforms_train.json", bop_train),
        ("transforms_test.json", bop_test),
    ]:
        out_path = os.path.join(moomins_dir, fname)
        with open(out_path, "w") as f:
            json.dump(bop, f, indent=2)
        print(f"  Wrote {len(bop['frames'])} GT frames -> {out_path}")

    return True


# ---------------------------------------------------------------------------
# Main per-object preprocessing
# ---------------------------------------------------------------------------
def preprocess_dup_object(
    instance_dir: str | Path,
    split: float = 0.9,
    with_normals: bool = True,
    with_gt_transforms: bool = True,
    with_10k: bool = True,
) -> Path:
    """Create a ``moomins_format`` folder for one Dup object.

    Parameters
    ----------
    instance_dir : str | Path
        The object folder, e.g. ``data/Dup/train_split/airplane``.
    split : float
        Fraction of instances used for training (rest go to the test split).
    with_normals : bool
        Whether to run Marigold-V2 normal inference and attach the normal map.
    with_gt_transforms : bool
        Whether to write BOP-style GT transforms (``transforms.json`` etc.) for
        synthetic objects that provide Blender GT poses.
    with_10k : bool
        Whether to also write an upsampled ``sparse/0/10k.ply`` (mesh
        reconstruction + 10k surface sampling of the initial point cloud).

    Returns
    -------
    Path
        The created ``moomins_format`` folder.
    """
    instance_dir = Path(instance_dir)
    output_dir = instance_dir / "moomins_format"

    # --- locate raw inputs (PNG or EXR source image) ----------------------
    seg_path = instance_dir / "train" / "000_instance_seg.png"
    if not seg_path.exists():
        raise FileNotFoundError(f"Missing raw input: {seg_path}")

    rgb_path = None
    for ext in (".png", ".exr", ".jpg"):
        cand = instance_dir / "train" / f"000_rgb{ext}"
        if cand.exists():
            rgb_path = cand
            break
    if rgb_path is None:
        raise FileNotFoundError(
            f"No source image (000_rgb.png/.exr/.jpg) found in {instance_dir / 'train'}"
        )

    # --- load SfM results (NeuS frame) ------------------------------------
    focal, ref_camera_c2w, object_o2w = _load_stage7_outputs(instance_dir)
    print(f"Loaded {len(object_o2w)} instance pose(s), focal={focal:.3f}")

    # --- convert to raw COLMAP frame --------------------------------------
    poses = _derive_camera_poses(ref_camera_c2w, object_o2w)
    points = _recover_raw_points(instance_dir, object_o2w)
    print(f"Recovered {len(points)} point(s) in raw COLMAP frame")

    # --- clean / recreate output ------------------------------------------
    if output_dir.exists():
        print(f"  Removing existing {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- copy source image -------------------------------------------------
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    _copy_source_image(rgb_path, images_dir / "000_rgb.png")
    print(f"  Copied source image ({rgb_path.name}) -> {images_dir / '000_rgb.png'}")

    # --- copy GT normal image (synthetic objects only) ---------------------
    # train.py looks for <source_path>/images/000_normal.png as the GT normal
    # for evaluation. Only synthetic objects provide it (train/000_normal.png).
    gt_normal_src = instance_dir / "train" / "000_normal.png"
    if gt_normal_src.exists():
        shutil.copy2(gt_normal_src, images_dir / "000_normal.png")
        print(f"  Copied GT normal -> {images_dir / '000_normal.png'}")
    else:
        print(f"  Info: No GT normal (train/000_normal.png) found, skipping")

    # --- split instance masks ----------------------------------------------
    n_instances = _count_instances(seg_path)
    mask_files = _split_instance_masks(seg_path, output_dir / "masks", n_instances)
    print(f"  Split {len(mask_files)} instance mask(s)")

    # --- write point cloud --------------------------------------------------
    if len(points) > 0:
        ply_path = output_dir / "sparse" / "0" / "points3D.ply"
        _write_ply(ply_path, points)
        print(f"  Wrote {len(points)} point(s) -> {ply_path}")

        # Upsampled 10k point cloud (mesh reconstruction + surface sampling).
        if with_10k:
            _write_10k_ply(output_dir / "sparse" / "0" / "10k.ply", points)
    else:
        print("  WARNING: no points recovered, skipping point cloud")

    # --- create transforms --------------------------------------------------
    img = cv2.imread(str(images_dir / "000_rgb.png"))
    h, w = img.shape[:2]
    _create_transforms(poses, focal, w, h, output_dir, mask_files, split=split)

    # --- Blender GT transforms (synthetic objects only) ---------------------
    if with_gt_transforms:
        _create_gt_transforms(instance_dir, output_dir)

    # --- Marigold normals ---------------------------------------------------
    if with_normals:
        print(f"  Running Marigold-V2 normal inference ...")
        run_marigold_normals(output_dir, modalities=["normals"])

    print(f"\nPreprocessing finished -> {output_dir}")
    return output_dir


# ---------------------------------------------------------------------------
# Convenience: process all objects in a Dup split
# ---------------------------------------------------------------------------
def preprocess_dup_split(
    split_dir: str | Path,
    object_names: list[str] | None = None,
    split: float = 0.9,
    with_normals: bool = True,
    with_gt_transforms: bool = True,
    with_10k: bool = True,
) -> list[Path]:
    """Preprocess every object (or a subset) in a Dup split folder.

    Parameters
    ----------
    split_dir : str | Path
        e.g. ``data/Dup/train_split``.
    object_names : list[str] | None
        Optional subset of object folder names to process. Defaults to all.
    split : float
        Train/test split ratio.
    with_normals : bool
        Whether to run Marigold normal inference.
    with_gt_transforms : bool
        Whether to write BOP-style GT transforms for synthetic objects.
    with_10k : bool
        Whether to also write the upsampled ``sparse/0/10k.ply``.

    Returns
    -------
    list[Path]
        The created ``moomins_format`` folders.
    """
    split_dir = Path(split_dir)
    if object_names is None:
        object_names = sorted(
            d.name for d in split_dir.iterdir() if d.is_dir()
        )
    out = []
    for name in object_names:
        instance_dir = split_dir / name
        if not instance_dir.is_dir():
            print(f"  !! {instance_dir} is not a directory, skipping")
            continue
        print(f"\n{'=' * 70}\nProcessing {name}\n{'=' * 70}")
        out.append(
            preprocess_dup_object(
                instance_dir,
                split=split,
                with_normals=with_normals,
                with_gt_transforms=with_gt_transforms,
                with_10k=with_10k,
            )
        )
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Preprocess Dup data into moomins_format folders readable "
                    "by train.py (no SfM re-run)."
    )
    parser.add_argument(
        "--split_dir",
        type=str,
        default=str(DUP_DATA_ROOT / "train_split"),
        help="Dup split folder containing object sub-folders "
             "(default: <DUP_DATA_ROOT>/train_split)",
    )
    parser.add_argument(
        "--objects",
        type=str,
        nargs="*",
        default=None,
        help="Optional subset of object names to process (default: all).",
    )
    parser.add_argument(
        "--split",
        type=float,
        default=0.9,
        help="Train/test split ratio (default: 0.9).",
    )
    parser.add_argument(
        "--no_normals",
        action="store_true",
        help="Skip Marigold-V2 normal inference.",
    )
    parser.add_argument(
        "--no_gt_transforms",
        action="store_true",
        help="Skip writing BOP-style GT transforms for synthetic objects.",
    )
    parser.add_argument(
        "--no_10k",
        action="store_true",
        help="Skip writing the upsampled sparse/0/10k.ply.",
    )
    args = parser.parse_args()

    preprocess_dup_split(
        split_dir=args.split_dir,
        object_names=args.objects,
        split=args.split,
        with_normals=not args.no_normals,
        with_gt_transforms=not args.no_gt_transforms,
        with_10k=not args.no_10k,
    )
    print("\nDone.")
