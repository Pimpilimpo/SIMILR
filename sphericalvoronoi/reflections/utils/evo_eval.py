# this assumes that the sam3 masks match the gt masks in order. otherwise, this does not work at all
# if the following issue arises:
#Calculating APE for rotation angle in degrees pose relation...
#[ERROR] matrix is not a valid SO(3) group element
# change the check in is_so3 from 10-6 to something lower, at own risk: nano /usr/local/lib/python3.10/dist-packages/evo/core/lie_algebra.py

import json
import os
import numpy as np
import subprocess
import re
def _natural_sort_key(s):
    return [int(part) if part.isdigit() else part for part in re.split(r'(\d+)', s)]


def _sort_key_for_frame(frame):
    """Unique sort key: prefer mask_path stem, fall back to file_path stem."""
    key = frame.get("mask_path") or frame.get("mask_visib_path") or frame["file_path"]
    return os.path.splitext(os.path.basename(key))[0]


def compute_ape_per_pose(gt_c2o, est_c2o, correct_scale=True):
    """Per-camera APE with the real ``evo`` tool, matching ``run_evo`` exactly.

    Port of the checkpoint-time ``run_evo`` path (which writes kitti files and
    runs the ``evo_ape`` CLI), so the returned per-pose errors agree with the
    ``evo_ape.txt`` written at every save:

      1. build c2o ``PoseTrajectory3D`` pairs from the c2w/c2o transforms,
      2. Umeyama-Sim(3)-align the ESTIMATE to the GT in c2o,
      3. invert both to o2c (world-to-camera),
      4. translation APE = ``metrics.APE(translation_part)`` on
         ``(o2c_gt, o2c_est)`` where ``o2c_est`` is RE-ALIGNED to ``o2c_gt``
         (left-Sim3) -- the same alignment used for rotation, so trans and rot
         are measured consistently. (Note: this deliberately differs from the
         checkpoint-time ``run_evo`` translation stat, which skips the
         re-alignment and therefore reports a deceptively small value.)
      5. rotation APE     = ``metrics.APE(rotation_angle_deg)`` on
         ``(o2c_gt, o2c_est)`` after the same left-Sim3 re-alignment.

    Args:
        gt_c2o:  ground-truth c2w/c2o poses (list or ``[N,4,4]`` SE(3) mats).
        est_c2o: estimated c2w/c2o poses (same shape as ``gt_c2o``).
        correct_scale: whether evo's Sim(3) alignment may correct scale.

    Returns:
        dict with ``translation`` (per-pose, metres), ``rotation_deg``
        (per-pose, degrees), plus ``*_mean``/``*_median``/``*_max``/``*_min``.

    Raises:
        ImportError: if ``evo`` is not importable (install in the training env).
    """
    from evo.core.trajectory import PoseTrajectory3D
    from evo.core.metrics import APE, PoseRelation
    import copy

    # Accept c2o/w-to-w SE3 matrices (possibly torch/CUDA) as numpy float64.
    def _host(x):
        if hasattr(x, 'detach'):
            x = x.detach().cpu()
        a = np.asarray(x, dtype=np.float64)
        return a[None] if a.ndim == 2 else a

    gt_mat = _host(gt_c2o)
    est_mat = _host(est_c2o)
    n = gt_mat.shape[0]
    ts = np.arange(n, dtype=float)

    # 1. c2o trajectories (exactly what run_evo builds from transforms JSON).
    traj_gt = PoseTrajectory3D(poses_se3=[gt_mat[i].copy() for i in range(n)],
                               timestamps=ts)
    traj_est = PoseTrajectory3D(poses_se3=[est_mat[i].copy() for i in range(n)],
                                timestamps=ts)

    # 2. Align estimated c2o to GT c2o, in place (same as run_evo step 1).
    traj_est.align(traj_gt, correct_scale=correct_scale)

    # 3. Invert aligned c2o -> o2c (same as run_evo step 2).
    o2c_gt = [np.linalg.inv(p) for p in traj_gt.poses_se3]
    o2c_est = [np.linalg.inv(p) for p in traj_est.poses_se3]
    traj_gt_o2c = PoseTrajectory3D(poses_se3=o2c_gt, timestamps=ts)
    traj_est_o2c = PoseTrajectory3D(poses_se3=o2c_est, timestamps=ts)

    # 4. Translation APE: re-align the o2c est->gt with a proper left-Sim3
    #    (the SAME alignment the rotation metric uses), so trans and rot are
    #    measured consistently. Without this re-alignment the translation error
    #    is polluted by a right-multiplied residual `R_i * t` from inverting the
    #    c2o-aligned poses, which systematically masks the true o2c position
    #    error (see analysis). This is the mathematically clean convention.
    traj_est_o2c_al_t = copy.deepcopy(traj_est_o2c)
    traj_est_o2c_al_t.align(traj_gt_o2c, correct_scale=correct_scale)
    ape_t = APE(PoseRelation.translation_part)
    ape_t.process_data((traj_gt_o2c, traj_est_o2c_al_t))
    err_t = np.asarray(ape_t.error, dtype=np.float64)

    # 5. Rotation APE: evo RE-ALIGNS o2c_est->o2c_gt (same left-Sim3).
    traj_est_o2c_al = copy.deepcopy(traj_est_o2c)
    traj_est_o2c_al.align(traj_gt_o2c, correct_scale=correct_scale)
    ape_r = APE(PoseRelation.rotation_angle_deg)
    ape_r.process_data((traj_gt_o2c, traj_est_o2c_al))
    err_r = np.asarray(ape_r.error, dtype=np.float64)

    return {
        'translation': err_t,
        'rotation_deg': err_r,
        'translation_mean': float(np.mean(err_t)),
        'translation_median': float(np.median(err_t)),
        'translation_max': float(np.max(err_t)),
        'translation_min': float(np.min(err_t)),
        'rotation_mean_deg': float(np.mean(err_r)),
        'rotation_median_deg': float(np.median(err_r)),
        'rotation_max_deg': float(np.max(err_r)),
        'rotation_min_deg': float(np.min(err_r)),
    }


def compute_ape_from_transforms(gt_json_path, est_json_path, correct_scale=True):
    """Per-camera APE reading GT and estimate from transforms JSON files, with
    the EXACT frame matching ``run_evo`` uses (common sort-keys), so the numbers
    are identical to the checkpoint-time ``evo_ape.txt``.

    This is the lightweight (no plotting / no RPE) version of what ``run_evo``
    does before invoking the ``evo_ape`` CLI: it loads both transforms files,
    keeps the frames present in both (by ``_sort_key_for_frame``), builds the
    c2o matrices and delegates to ``compute_ape_per_pose``.

    Args:
        gt_json_path:  ground-truth transforms file (e.g. source ``transforms.json``).
        est_json_path: estimated transforms file (e.g. ``transforms_train.json``).
        correct_scale: pass-through to ``compute_ape_per_pose``.

    Returns:
        Same dict as ``compute_ape_per_pose``, plus ``'frame_keys'`` (the common
        sorted frame keys used, in order) under ``'sort_keys'`` if needed.
    """
    with open(gt_json_path) as f:
        gt_json = json.load(f)
    with open(est_json_path) as f:
        est_json = json.load(f)

    gt_dict = {_sort_key_for_frame(fr): np.array(fr['transform_matrix'])
               for fr in gt_json['frames']}
    est_dict = {_sort_key_for_frame(fr): np.array(fr['transform_matrix'])
                for fr in est_json['frames']}

    common_keys = sorted(gt_dict.keys() & est_dict.keys(), key=_natural_sort_key)
    skipped = len(gt_dict) - len(common_keys)
    if skipped:
        print(f"[compute_ape_from_transforms] {skipped} GT frame(s) not in "
              f"estimate — skipped")
    print(f"[compute_ape_from_transforms] Comparing {len(common_keys)} frames")

    gt_mats = [gt_dict[k] for k in common_keys]
    est_mats = [est_dict[k] for k in common_keys]
    ape = compute_ape_per_pose(gt_mats, est_mats, correct_scale=correct_scale)
    ape['sort_keys'] = common_keys
    return ape



def _parse_alignment(text):
    """Parse rotation matrix, translation vector, and scale from evo stdout."""
    alignment = {"rotation": None, "translation": None, "scale": None}

    scale_match = re.search(r"Scale correction:\s*([\d.e+\-]+)", text)
    if scale_match:
        alignment["scale"] = float(scale_match.group(1))

    rot_match = re.search(r"Rotation of alignment:\s*(\[\[.*?\]\])", text, re.DOTALL)
    if rot_match:
        alignment["rotation"] = rot_match.group(1).strip()

    trans_match = re.search(r"Translation of alignment:\s*(\[.*?\])", text, re.DOTALL)
    if trans_match:
        alignment["translation"] = trans_match.group(1).strip()

    return alignment


def _save_alignment(alignment, path):
    with open(path, 'w') as f:
        f.write(f"Rotation of alignment:\n{alignment['rotation']}\n\n")
        f.write(f"Translation of alignment:\n{alignment['translation']}\n\n")
        f.write(f"Scale correction: {alignment['scale']}\n")
    print(f"Saved alignment to {path}")


def run_evo(gt_transforms_path, est_transforms_path, output_path):
    """Compare estimated poses against GT poses from transforms JSON files.

    Handles mismatched frame counts by comparing only frames whose sort-keys
    appear in both files (GT may have more poses than the estimate).

    Args:
        gt_transforms_path:  path to GT transforms JSON (e.g. transforms.json)
        est_transforms_path: path to estimated transforms JSON
        output_path:         directory for KITTI files and evo results
    """
    with open(gt_transforms_path) as f:
        gt_json = json.load(f)
    with open(est_transforms_path) as f:
        est_json = json.load(f)

    gt_dict  = {_sort_key_for_frame(fr): np.array(fr["transform_matrix"]) for fr in gt_json["frames"]}
    est_dict = {_sort_key_for_frame(fr): np.array(fr["transform_matrix"]) for fr in est_json["frames"]}

    common_keys = sorted(gt_dict.keys() & est_dict.keys(), key=_natural_sort_key)
    skipped = len(gt_dict) - len(common_keys)
    if skipped:
        print(f"[run_evo] {skipped} GT frame(s) not in estimate — skipped")
    print(f"[run_evo] Comparing {len(common_keys)} frames")

    # --- ALIGN IN C2O SPACE THEN INVERT TO O2C ---
    from evo.core.trajectory import PoseTrajectory3D
    
    gt_list = [gt_dict[k] for k in common_keys]
    est_list = [est_dict[k] for k in common_keys]
    ts = np.arange(len(common_keys), dtype=float)
    
    traj_gt = PoseTrajectory3D(poses_se3=gt_list, timestamps=ts)
    traj_est = PoseTrajectory3D(poses_se3=est_list, timestamps=ts)
    
    import copy
    traj_est_orig = copy.deepcopy(traj_est)
    
    # 1. Globally align estimated c2o to GT c2o. This modifies traj_est in place.
    traj_est.align(traj_gt, correct_scale=True)
    
    # Calculate the Sim3 transform applied by evo: X_aligned = s * R_sim3 * X_orig + t_sim3
    # From P_aligned = Sim3 * P_orig (where P are C2W matrices)
    # R_aligned = R_sim3 * R_orig => R_sim3 = R_aligned * R_orig^T
    R_orig_0 = traj_est_orig.poses_se3[0][:3, :3]
    t_orig_0 = traj_est_orig.poses_se3[0][:3, 3]
    R_aligned_0 = traj_est.poses_se3[0][:3, :3]
    t_aligned_0 = traj_est.poses_se3[0][:3, 3]
    
    R_sim3 = R_aligned_0 @ R_orig_0.T
    
    # Find scale using distance between first two distinct translations
    s = 1.0
    for i in range(1, len(traj_est_orig.poses_se3)):
        t_orig_i = traj_est_orig.poses_se3[i][:3, 3]
        t_aligned_i = traj_est.poses_se3[i][:3, 3]
        dist_orig = np.linalg.norm(t_orig_i - t_orig_0)
        if dist_orig > 1e-6:
            dist_aligned = np.linalg.norm(t_aligned_i - t_aligned_0)
            s = dist_aligned / dist_orig
            break
            
    t_sim3 = t_aligned_0 - s * R_sim3 @ t_orig_0
    
    # The 4x4 transformation matrix for points: X_new = Transform @ X_old
    transform_matrix = np.eye(4)
    transform_matrix[:3, :3] = s * R_sim3
    transform_matrix[:3, 3] = t_sim3
    
    # 2. Invert the aligned c2o poses to get o2c (i.e. world-to-camera)
    # Inverse of a valid SE3 matrix gives W2C directly!
    o2c_gt_dict = {k: np.linalg.inv(pose) for k, pose in zip(common_keys, traj_gt.poses_se3)}
    o2c_est_dict = {k: np.linalg.inv(pose) for k, pose in zip(common_keys, traj_est.poses_se3)}

    os.makedirs(output_path, exist_ok=True)
    kitti_gt  = os.path.join(output_path, "kitti_gt.txt")
    kitti_est = os.path.join(output_path, "kitti_est.txt")

    def _write_kitti(path, keys, pose_dict):
        with open(path, 'w') as fh:
            for k in keys:
                pose = pose_dict[k].copy()
                #pose=np.linalg.inv(pose) # convert back to C2O for evo input, since evo will invert again internally
                row = pose[:3, :4].flatten()
                fh.write(' '.join(f'{v:.10f}' for v in row) + '\n')
        print(f"Wrote {len(keys)} poses → {path}")

    def _write_transforms_json(path, keys, pose_dict):
        frames = []
        for k in keys:
            frames.append({
                "file_path": k,
                "transform_matrix": pose_dict[k].tolist()
            })
        with open(path, 'w') as fh:
            json.dump({"frames": frames}, fh, indent=4)
        print(f"Wrote {len(keys)} poses to json → {path}")

    _write_kitti(kitti_gt,  common_keys, o2c_gt_dict)
    _write_kitti(kitti_est, common_keys, o2c_est_dict)

    # _write_transforms_json(os.path.join(output_path, "transforms_o2c_gt.json"), common_keys, o2c_gt_dict)
    # _write_transforms_json(os.path.join(output_path, "transforms_o2c_est.json"), common_keys, o2c_est_dict)

    out_dir = output_path
    alignment = {"rotation": None, "translation": None, "scale": None}

    # --- APE ---
    try:
        # We DO use --align -s here so the translation APE re-aligns o2c_est to o2c_gt
        # with a left-Sim3 -- the exact same convention as compute_ape_per_pose step 4
        # (and the rotation metric below), so the reported trans stat is consistent
        # with the per-camera logs. (Without --align the value is a bit smaller but
        # polluted by the right-multiplied residual from inverting the c2o-aligned poses.)
        command_trans = f"evo_ape kitti {kitti_gt} {kitti_est} --align -s -r trans_part --change_unit mm --verbose --save_results {out_dir}/evo_ape_trans --plot --plot_mode=xyz --save_plot {out_dir}/evo_ape_trans"
        print(command_trans)
        result = subprocess.run(command_trans, shell=True, check=True, input="y\n", stdout=subprocess.PIPE, text=True)
        print(result.stdout)
        result_text = result.stdout
        max_value    = re.search(r"max\s+([\d.]+)", result_text).group(1)
        mean_value   = re.search(r"mean\s+([\d.]+)", result_text).group(1)
        median_value = re.search(r"median\s+([\d.]+)", result_text).group(1)
        min_value    = re.search(r"min\s+([\d.]+)", result_text).group(1)
        rmse_value   = re.search(r"rmse\s+([\d.]+)", result_text).group(1)
        sse_value    = re.search(r"sse\s+([\d.]+)", result_text).group(1)
        std_value    = re.search(r"std\s+([\d.]+)", result_text).group(1)
        ape_trans = [max_value, mean_value, median_value, min_value, rmse_value, sse_value, std_value]
        alignment = _parse_alignment(result_text)
    except Exception as e:
        print(f"run_evo ape trans failed: {e}")
        ape_trans = [""] * 7

    try:
        command_rot = f"evo_ape kitti {kitti_gt} {kitti_est} --align -s -r angle_deg --verbose --save_results {out_dir}/evo_ape_rot --plot --plot_mode=xyz --save_plot {out_dir}/evo_ape_rot"
        print(command_rot)
        result_rot = subprocess.run(command_rot, shell=True, check=True, input="y\n", stdout=subprocess.PIPE, text=True)
        print(result_rot.stdout)
        result_text_rot = result_rot.stdout
        max_value_rot    = re.search(r"max\s+([\d.]+)", result_text_rot).group(1)
        mean_value_rot   = re.search(r"mean\s+([\d.]+)", result_text_rot).group(1)
        median_value_rot = re.search(r"median\s+([\d.]+)", result_text_rot).group(1)
        min_value_rot    = re.search(r"min\s+([\d.]+)", result_text_rot).group(1)
        rmse_value_rot   = re.search(r"rmse\s+([\d.]+)", result_text_rot).group(1)
        sse_value_rot    = re.search(r"sse\s+([\d.]+)", result_text_rot).group(1)
        std_value_rot    = re.search(r"std\s+([\d.]+)", result_text_rot).group(1)
        ape_rot = [max_value_rot, mean_value_rot, median_value_rot, min_value_rot, rmse_value_rot, sse_value_rot, std_value_rot]
        if alignment["scale"] is None:
            alignment = _parse_alignment(result_text_rot)
    except Exception as e:
        print(f"run_evo ape rot failed: {e}")
        ape_rot = [""] * 7

    # --- RPE ---
    try:
        command_rpe_trans = f"evo_rpe kitti {kitti_gt} {kitti_est} -r trans_part --change_unit mm --verbose --save_results {out_dir}/evo_rpe_trans --plot --plot_mode=xyz --save_plot {out_dir}/evo_rpe_trans"
        print(command_rpe_trans)
        result_rpe_trans = subprocess.run(command_rpe_trans, shell=True, check=True, input="y\n", stdout=subprocess.PIPE, text=True)
        print(result_rpe_trans.stdout)
        result_text_rpe_trans = result_rpe_trans.stdout
        max_v    = re.search(r"max\s+([\d.]+)", result_text_rpe_trans).group(1)
        mean_v   = re.search(r"mean\s+([\d.]+)", result_text_rpe_trans).group(1)
        median_v = re.search(r"median\s+([\d.]+)", result_text_rpe_trans).group(1)
        min_v    = re.search(r"min\s+([\d.]+)", result_text_rpe_trans).group(1)
        rmse_v   = re.search(r"rmse\s+([\d.]+)", result_text_rpe_trans).group(1)
        sse_v    = re.search(r"sse\s+([\d.]+)", result_text_rpe_trans).group(1)
        std_v    = re.search(r"std\s+([\d.]+)", result_text_rpe_trans).group(1)
        rpe_trans = [max_v, mean_v, median_v, min_v, rmse_v, sse_v, std_v]
    except Exception as e:
        print(f"run_evo rpe trans failed: {e}")
        rpe_trans = [""] * 7

    try:
        command_rpe_rot = f"evo_rpe kitti {kitti_gt} {kitti_est} -r angle_deg --verbose --save_results {out_dir}/evo_rpe_rot --plot --plot_mode=xyz --save_plot {out_dir}/evo_rpe_rot"
        print(command_rpe_rot)
        result_rpe_rot = subprocess.run(command_rpe_rot, shell=True, check=True, input="y\n", stdout=subprocess.PIPE, text=True)
        print(result_rpe_rot.stdout)
        result_text_rpe_rot = result_rpe_rot.stdout
        max_v_rot    = re.search(r"max\s+([\d.]+)", result_text_rpe_rot).group(1)
        mean_v_rot   = re.search(r"mean\s+([\d.]+)", result_text_rpe_rot).group(1)
        median_v_rot = re.search(r"median\s+([\d.]+)", result_text_rpe_rot).group(1)
        min_v_rot    = re.search(r"min\s+([\d.]+)", result_text_rpe_rot).group(1)
        rmse_v_rot   = re.search(r"rmse\s+([\d.]+)", result_text_rpe_rot).group(1)
        sse_v_rot    = re.search(r"sse\s+([\d.]+)", result_text_rpe_rot).group(1)
        std_v_rot    = re.search(r"std\s+([\d.]+)", result_text_rpe_rot).group(1)
        rpe_rot = [max_v_rot, mean_v_rot, median_v_rot, min_v_rot, rmse_v_rot, sse_v_rot, std_v_rot]
    except Exception as e:
        print(f"run_evo rpe rot failed: {e}")
        rpe_rot = [""] * 7

    _save_alignment(alignment, os.path.join(out_dir, "alignment.txt"))
    # Also save the exact transformation matrix
    np.savetxt(os.path.join(out_dir, "alignment_matrix.txt"), transform_matrix)
    print(f"Alignment: rotation={alignment['rotation']}, translation={alignment['translation']}, scale={alignment['scale']}")

    return ape_trans, ape_rot, rpe_trans, rpe_rot, alignment, transform_matrix


