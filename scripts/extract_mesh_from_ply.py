# Extract a mesh (and post-processed mesh) from a saved Gaussian Splat .ply file.
# Cameras are sampled uniformly on a sphere around the object – no dataset needed.
#this is the script used for generating meshes in the paper!
# Usage:
#   python extract_mesh_from_ply.py \
#       --ply_path /path/to/point_cloud/iteration_30000/point_cloud.ply \
#       [--output_dir /path/to/output]       # defaults to same dir as ply
#       [--n_cameras 200]                    # number of sphere cameras
#       [--camera_distance_factor 2.5]       # sphere radius = factor * object radius
#       [--fov_deg 60.0]
#       [--image_width 800] [--image_height 800]
#       [--sdf_trunc 0.02] [--voxel_size 0.004] [--cluster_to_keep 1]
#       [--num_probes 128] [--num_sites 2048] [--map_res 48]

import sys
import os
import math
import argparse
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
_REFLECTIONS_DIR = os.path.join(_REPO_ROOT, "sphericalvoronoi", "reflections")
if _REFLECTIONS_DIR not in sys.path:
    sys.path.insert(0, _REFLECTIONS_DIR)

import torch
import numpy as np
from PIL import Image

import torch.nn.functional as F

from sphericalvoronoi.reflections.arguments import PipelineParams
from  sphericalvoronoi.reflections.scene import GaussianModel
from  sphericalvoronoi.reflections.utils.mesh_utils import GaussianExtractor, post_process_mesh
from  sphericalvoronoi.reflections.utils.graphics_utils import getProjectionMatrix
from  sphericalvoronoi.reflections.utils.camera_utils import get_rays
from  sphericalvoronoi.reflections.scene.cameras import MiniCam
from  sphericalvoronoi.reflections.gaussian_renderer import render_df_T

try:
    import open3d as o3d
except ImportError:
    o3d = None


def _fibonacci_sphere_cameras(
    center: np.ndarray,
    radius: float,
    n_cameras: int,
    fov_deg: float,
    image_width: int,
    image_height: int,
    znear: float = 0.01,
    zfar: float = 100.0,
) -> list:
    """
    Sample `n_cameras` cameras uniformly on a sphere of the given `radius`
    centred at `center`, all pointing inward toward `center`.

    Returns a list of MiniCam objects (with extra .mask and .projection_matrix
    attributes added so that GaussianExtractor / to_cam_open3d work correctly).
    """
    fovX = math.radians(fov_deg)
    fovY = 2.0 * math.atan(math.tan(fovX / 2.0) * image_height / image_width)

    proj = getProjectionMatrix(
        znear=znear, zfar=zfar, fovX=fovX, fovY=fovY
    ).transpose(0, 1).cuda()  # stored column-major, same as in train.py

    cameras = []
    phi = math.pi * (3.0 - math.sqrt(5.0))  # golden angle

    for i in range(n_cameras):
        # Fibonacci lattice on the unit sphere
        y_unit = 1.0 - (i / float(n_cameras - 1)) * 2.0
        r_unit = math.sqrt(max(1.0 - y_unit * y_unit, 0.0))
        theta = phi * i
        x_unit = math.cos(theta) * r_unit
        z_unit = math.sin(theta) * r_unit

        cam_pos = center + radius * np.array([x_unit, y_unit, z_unit])

        # Camera looks toward center (forward = inward direction)
        forward = center - cam_pos
        forward = forward / np.linalg.norm(forward)

        # Stable up vector
        world_up = np.array([0.0, 1.0, 0.0])
        if abs(np.dot(forward, world_up)) > 0.99:
            world_up = np.array([0.0, 0.0, 1.0])

        right = np.cross(forward, world_up)
        right = right / np.linalg.norm(right)
        up = np.cross(right, forward)
        up = up / np.linalg.norm(up)

        # Build camera-to-world (OpenGL: camera looks down -Z, Y up)
        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, 0] = right
        c2w[:3, 1] = up
        c2w[:3, 2] = -forward   # OpenGL +Z = backward
        c2w[:3, 3] = cam_pos

        # Convert OpenGL → COLMAP convention (Y down, Z forward) —
        # same flip as dataset_readers.py before deriving R, T.
        c2w[:3, 1:3] *= -1

        w2c = np.linalg.inv(c2w)
        # world_view_transform is stored as the **transpose** of w2c
        world_view_transform = torch.tensor(w2c.T, dtype=torch.float32).cuda()
        full_proj_transform = (
            world_view_transform.unsqueeze(0).bmm(proj.unsqueeze(0))
        ).squeeze(0)

        # Compute per-pixel ray directions (H, W, 3) using the same convention
        # as real Camera objects.  get_rays expects R = w2c[:3,:3].T and T = w2c[:3,3].
        R_cam = w2c[:3, :3].T
        T_cam = w2c[:3, 3]
        _, rays_d = get_rays(image_width, image_height, fovX, fovY, R_cam, T_cam)
        rays_d = F.normalize(rays_d.cuda(), dim=-1)  # (H, W, 3)

        cam = MiniCam(
            width=image_width,
            height=image_height,
            fovy=fovY,
            fovx=fovX,
            znear=znear,
            zfar=zfar,
            world_view_transform=world_view_transform,
            full_proj_transform=full_proj_transform,
        )
        # Extra attributes expected by to_cam_open3d, extract_mesh_bounded and render_df
        cam.projection_matrix = proj
        cam.mask = None
        cam.rays_d = rays_d
        cameras.append(cam)

    return cameras


def extract_mesh_from_ply(
    ply_path,
    pipe,
    sdf_trunc,
    voxel_size,
    cluster_to_keep,
    num_probes,
    num_sites,
    map_res,
    n_cameras,
    camera_distance_factor,
    fov_deg,
    image_width,
    image_height,
    output_dir=None,
):
    if o3d is None:
        print("Open3D is required. Install it with: pip install open3d")
        return

    if not os.path.exists(ply_path):
        print(f"PLY file not found: {ply_path}")
        return

    iteration_dir = os.path.dirname(ply_path)
    print(f"Loading from : {ply_path}")

    # Load gaussians directly – no Scene / dataset required.
    gaussians = GaussianModel(num_probes=num_probes, num_sites=num_sites, map_res=map_res)
    gaussians.load_ply(ply_path)
    # For mesh extraction only the depth maps matter; skip the PBR/envmap path
    # entirely to avoid initialisation issues with the envmap/probe tensors.
    gaussians.use_specular = False
    gaussians.use_probes = False

    # Estimate object bounding sphere from gaussian positions.
    xyz = gaussians.get_xyz.detach().cpu().numpy()
    center = np.median(xyz, axis=0)
    dists = np.linalg.norm(xyz - center, axis=-1)
    object_radius = float(np.percentile(dists, 95))
    cam_radius = camera_distance_factor * object_radius
    depth_trunc = cam_radius + object_radius * 1.5   # far enough to cover the back

    print(f"Object center  : {center}")
    print(f"Object radius  : {object_radius:.4f}")
    print(f"Camera radius  : {cam_radius:.4f}")
    print(f"Depth trunc    : {depth_trunc:.4f}")

    # ----------------------------------------------------------------
    # The diff-surfel-rasterization CUDA kernel hard-codes a near-plane
    # cull at  p_view.z <= 0.2  (auxiliary.h line ~199).  For small
    # objects (radius < ~10 cm) all Gaussians fall below this threshold
    # and radii=0 is returned for every point.
    # Fix: scale the whole scene so that the minimum camera-space z of
    # any Gaussian exceeds 0.2, then undo the scale on the mesh at the end.
    # ----------------------------------------------------------------
    CUDA_NEAR = 0.2          # hardcoded threshold in the CUDA kernel
    min_z_cam = max((camera_distance_factor - 1.0) * object_radius, 1e-8)
    scene_scale = max(1.0, CUDA_NEAR * 1.5 / min_z_cam)
    if scene_scale > 1.0:
        print(f"Scene too small — scaling by {scene_scale:.2f}x "
              f"to clear CUDA near-plane (z_cam > {CUDA_NEAR})")
        # Scale Gaussian positions and (log-)scales in-place
        gaussians._xyz     = gaussians._xyz.detach()     * scene_scale
        gaussians._scaling = gaussians._scaling.detach() + math.log(scene_scale)
        # Update bounding-sphere numbers accordingly
        center         = center * scene_scale
        object_radius *= scene_scale
        cam_radius    *= scene_scale
        depth_trunc   *= scene_scale
        sdf_trunc     *= scene_scale
        voxel_size    *= scene_scale

    print(f"Sampling {n_cameras} sphere cameras …")

    viewpoint_stack = _fibonacci_sphere_cameras(
        center=center,
        radius=cam_radius,
        n_cameras=n_cameras,
        fov_deg=fov_deg,
        image_width=image_width,
        image_height=image_height,
    )

    # ------------------------------------------------------------------
    # Quick single-frame diagnostic BEFORE the full reconstruction loop
    # ------------------------------------------------------------------
    _cam0 = viewpoint_stack[0]
    print("\n=== DIAGNOSTIC: first camera ===")
    print(f"  camera_center       : {_cam0.camera_center.cpu().numpy()}")
    # Project object center through the view matrix
    _c = torch.tensor([*center.tolist(), 1.0], dtype=torch.float32, device="cuda")
    _wvt = _cam0.world_view_transform  # stored as w2c.T; CUDA reads it as w2c
    _p_cam = _wvt.T @ _c
    print(f"  object center → cam : {_p_cam.cpu().numpy()}")
    _p_clip = _cam0.full_proj_transform.T @ _c
    print(f"  object center → clip: {_p_clip.cpu().numpy()}")
    if abs(_p_clip[3].item()) > 1e-6:
        _p_ndc = _p_clip[:3] / _p_clip[3]
        print(f"  object center → NDC : {_p_ndc.cpu().numpy()}")

    # Gaussian property sanity checks
    _xyz = gaussians.get_xyz
    _opa = gaussians.get_opacity
    _scl = gaussians.get_scaling
    print(f"  n_gaussians : {_xyz.shape[0]}")
    print(f"  xyz range   : {_xyz.min(0).values.detach().cpu().numpy().round(4)}"
          f"  →  {_xyz.max(0).values.detach().cpu().numpy().round(4)}")
    print(f"  opacity     : min={_opa.min().item():.4f}  max={_opa.max().item():.4f}"
          f"  mean={_opa.mean().item():.4f}")
    print(f"  scaling     : min={_scl.min().item():.6f}  max={_scl.max().item():.6f}"
          f"  shape={list(_scl.shape)}")
    print(f"  active_sh_degree: {gaussians.active_sh_degree}")

    # Render one frame and print alpha/depth + rasterizer radii
    from functools import partial as _partial
    _render_fn = _partial(render_df_T, pipe=pipe,
                          bg_color=torch.tensor([0,0,0], dtype=torch.float32, device="cuda"))
    with torch.no_grad():
        _pkg = _render_fn(_cam0, gaussians)
    _alpha = _pkg['rend_alpha']  # (1, H, W)
    _depth = _pkg['surf_depth']  # (1, H, W)
    _radii = _pkg['radii']
    _nz = _depth[_depth > 0]
    _nz_mean = _nz.mean().item() if _nz.numel() > 0 else float('nan')
    print(f"  radii       : max={_radii.max().item()}  nonzero={(_radii > 0).sum().item()}")
    print(f"  render_alpha: max={_alpha.max().item():.4f}  mean={_alpha.mean().item():.6f}")
    print(f"  surf_depth  : max={_depth.max().item():.4f}  mean(>0)={_nz_mean:.4f}")
    print("=================================\n")
    # ------------------------------------------------------------------

    gaussExtractor = GaussianExtractor(gaussians, render_df_T, pipe)
    gaussExtractor.reconstruction(viewpoint_stack)

    if output_dir is None:
        output_dir = iteration_dir
    os.makedirs(output_dir, exist_ok=True)

    # --- debug: save the first few depth images ---
    debug_dir = os.path.join(output_dir, "debug_depth")
    os.makedirs(debug_dir, exist_ok=True)
    n_debug = min(5, len(gaussExtractor.depthmaps))
    for idx in range(n_debug):
        d = gaussExtractor.depthmaps[idx]  # (1, H, W) or (H, W)
        if d.dim() == 3:
            d = d[0]
        d_np = d.numpy()
        nonzero = d_np[d_np > 0]
        nz_mean = nonzero.mean() if len(nonzero) > 0 else float('nan')
        print(f"  depth[{idx:03d}]  min={d_np.min():.4f}  max={d_np.max():.4f}"
              f"  mean(nonzero)={nz_mean:.4f}"
              f"  frac_nonzero={len(nonzero)/d_np.size:.3f}")
        # normalise to 0-255 for saving as PNG
        d_vis = np.clip(d_np, 0, depth_trunc)
        if d_vis.max() > 0:
            d_vis = (d_vis / d_vis.max() * 255).astype(np.uint8)
        else:
            d_vis = np.zeros_like(d_np, dtype=np.uint8)
        Image.fromarray(d_vis).save(os.path.join(debug_dir, f"depth_{idx:03d}.png"))
    print(f"Debug depth images saved to: {debug_dir}")

    # Use the bounding radius estimated from the camera poses (available after
    # reconstruction) to pick a depth_trunc that Open3D won't complain about.
    depth_trunc = max(depth_trunc, gaussExtractor.radius * 2.5)
    print(f"TSDF depth_trunc (final): {depth_trunc:.4f}")

    base = (
        f"mesh"
        f"_sdf{str(sdf_trunc).replace('.', '')}"
        f"_vox{str(voxel_size).replace('.', '')}"
        f"_sphere{n_cameras}cam"
    )

    mesh = gaussExtractor.extract_mesh_bounded(
        sdf_trunc=sdf_trunc,
        voxel_size=voxel_size,
        depth_trunc=depth_trunc,
    )
    print(f"Mesh vertices: {len(mesh.vertices)}")

    # Undo scene scaling so the mesh is in the original coordinate space
    if scene_scale > 1.0 and len(mesh.vertices) > 0:
        verts = np.asarray(mesh.vertices) / scene_scale
        mesh.vertices = o3d.utility.Vector3dVector(verts)
        print(f"Mesh scaled back by 1/{scene_scale:.2f}")


    # it is necessary, but this is done later now, in the actual evaluation code, in the eval_mesh_3d.py script, IF the --moomins flag is passed!
    # change_z=np.array([[1, 0, 0,0], [0, -1, 0,0], [0, 0, -1,0], [0, 0, 0, 1]]) 
    # #before saving the mesh, change the coordinate system definition. by applying change_z the, mesh is saved in the same frame as SfD does for global.
    # #this in turn allows for simple evaluation of the mesh with the Sfd pipeline!
    # mesh.transform(change_z)
    mesh_path = os.path.join(output_dir, f"mesh.ply")
    o3d.io.write_triangle_mesh(mesh_path, mesh)
    print(f"Saved mesh              : {mesh_path}")

    if len(mesh.vertices) == 0:
        print("WARNING: mesh has 0 vertices — skipping post-processing.")
    else:
        mesh_pp = post_process_mesh(mesh, cluster_to_keep=cluster_to_keep)
        mesh_pp_path = os.path.join(output_dir, f"postprocessed.ply")
        o3d.io.write_triangle_mesh(mesh_pp_path, mesh_pp)
        print(f"Saved postprocessed mesh: {mesh_pp_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract a mesh from a saved Gaussian Splat .ply file "
                    "using uniformly-sampled sphere cameras (no dataset needed)."
    )
    pp = PipelineParams(parser)

    parser.add_argument(
        "--ply_path", type=str, required=True,
        help="Path to point_cloud.ply  "
             "(e.g. output/scene/point_cloud/iteration_30000/point_cloud.ply)",
    )
    parser.add_argument(
        "--output_dir", type=str, default=None,
        help="Where to write the mesh files. Defaults to the same directory as the ply.",
    )
    # Sphere camera parameters
    parser.add_argument("--n_cameras",               type=int,   default=200,
                        help="Number of cameras to sample on the sphere.")
    parser.add_argument("--camera_distance_factor",  type=float, default=2.5,
                        help="Camera sphere radius = factor * object bounding radius.")
    parser.add_argument("--fov_deg",                 type=float, default=60.0,
                        help="Horizontal field of view in degrees.")
    parser.add_argument("--image_width",             type=int,   default=800)
    parser.add_argument("--image_height",            type=int,   default=800)
    # Gaussian model
    parser.add_argument("--map_res",    type=int,   default=48)
    parser.add_argument("--num_sites",  type=int,   default=2048)
    parser.add_argument("--num_probes", type=int,   default=128)
    # Mesh extraction
    parser.add_argument("--sdf_trunc",       type=float, default=0.02,
                        help="SDF truncation value for TSDF fusion.")
    parser.add_argument("--voxel_size",      type=float, default=0.004,
                        help="Voxel size for TSDF volume.")
    parser.add_argument("--cluster_to_keep", type=int,   default=1,
                        help="Number of largest mesh clusters to keep after post-processing.")

    args = parser.parse_args(sys.argv[1:])

    extract_mesh_from_ply(
        ply_path=args.ply_path,
        pipe=pp.extract(args),
        sdf_trunc=args.sdf_trunc,
        voxel_size=args.voxel_size,
        cluster_to_keep=args.cluster_to_keep,
        num_probes=args.num_probes,
        num_sites=args.num_sites,
        map_res=args.map_res,
        n_cameras=args.n_cameras,
        camera_distance_factor=args.camera_distance_factor,
        fov_deg=args.fov_deg,
        image_width=args.image_width,
        image_height=args.image_height,
        output_dir=args.output_dir,
    )
