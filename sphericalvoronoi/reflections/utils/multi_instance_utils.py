
from scene.cameras import Camera
import numpy as np
from utils.graphics_utils import fov2focal
from PIL import Image
import cv2
from utils.general_utils import PILtoTorch
from utils.graphics_utils import getWorld2View2, focal2fov, fov2focal
import torch
import torch.nn.functional as F
from utils.camera_utils import get_rays
def create_dummy_from_k_R_T(cam,R,T):   # this function creates a dummy camera for rendering from all intrinsics of an existing camera and specifed Translation and Rotation

    width=cam.image_width
    height=cam.image_height


    fx = cam.fl_x
    fy = cam.fl_y
    cx = cam.cx
    cy = cam.cy
    fovx=cam.FoVx
    fovy=cam.FoVy
    rays_o, rays_d = get_rays(width, height, cam.FoVx, cam.FoVy, R, T, cx=cx, cy=cy)
    rays_d = F.normalize(rays_d.cuda(), dim=-1)
    new_cam = Camera(
    colmap_id=9999,  # or any unique id
    R=R,
    T=T,
    FoVx=fovx,
    FoVy=fovy,
    image=cam.original_image,
    image_name="dummy.png",
    uid=9999,
    mask=None,     #use none here so that the GT image is not masked at all!
    mask_visib=None,
    mask_xor=None,
    data_device=cam.data_device,
    fl_x=fx,
    fl_y=fy,
    cx=cx,
    cy=cy,
    rays_o=rays_o,
    rays_d=rays_d,
    optimize_pose=False, #the dummy camera should not be optimized, only the object poses
    pose_noise_rot_deg=0.0, #no rot or trans noise 
    pose_noise_trans_cm=0.0,
    pretrain_normal=cam.pretrain_normal if hasattr(cam, "pretrain_normal") else None,

)

    return new_cam





def multi_instance_visibility_filter(visibility_filter, n_orig_gaussians,mode="any"):   #default sum, as this way the visibility filter encodes info on IF and HOW MANY times a gaussian was visible. Later on, if a bool decision is needed, the user can threshold the sum to get a bool value.
    """
function for calculating the visibility filter for the original gaussians from the copied transformed gaussians. returns true when the gaussian was visible in at least one instance
    """
    n_total = visibility_filter.shape[0]
    n_cameras = n_total // n_orig_gaussians
    assert n_total % n_orig_gaussians == 0, "n_cameras should be integer"
    # Reshape to (n_cameras, n_orig_gaussians, ...)
    reshaped = visibility_filter.reshape(n_cameras, n_orig_gaussians, *visibility_filter.shape[1:])
    # Logical OR over cameras (dim=0)
    if mode == "any":
        result = reshaped.any(dim=0)
    elif mode == "percentage":  #this mode can be used for visualization of how frequent a single gaussian is seen across instances
        visibility_sum = reshaped.sum(dim=0).float()
        visibility_ratio = visibility_sum / n_cameras
        result = visibility_ratio 
    elif mode=="sum":   
        result = reshaped.sum(dim=0).float()
    return result


def multi_instance_radii(radii, n_orig_gaussians,args):
    """
function for calculating the radii for the original gaussians from the copied transformed gaussians. Uses the maximum radius across all instances
    """
    n_total = radii.shape[0]
    n_cameras = n_total // n_orig_gaussians
    assert n_total % n_orig_gaussians == 0, "n_cameras should be integer"
    # Reshape to (n_cameras, n_orig_gaussians, ...)
    reshaped = radii.reshape(n_cameras, n_orig_gaussians, *radii.shape[1:])
    # Take the maximum over cameras (dim=0)
    if args.dens_radius == "max":
        result = reshaped.max(dim=0).values
    elif args.dens_radius == "mean":
        result = reshaped.float().mean(dim=0)

    return result


def multi_instance_viewspace_points(viewspace_points, n_orig_gaussians, visibility_filter, args):
    """Return per-point densification gradient magnitudes for the ORIGINAL (canonical)
    gaussians, derived from the REAL autograd .grad of the flattened screen-space means.

    - viewspace_points: [n_views*n_orig, 2] flattened screen-space means (real .grad
      populated by loss.backward()).
    - visibility_filter: [n_views*n_orig] bool/sum per flattened gaussian.

    Returns a 1-D [n_orig] tensor of aggregated gradient magnitudes (no grad attached,
    since densification consumes magnitudes, not directions).
    """
    n_total = viewspace_points.shape[0]
    n_views = n_total // n_orig_gaussians
    assert n_total % n_orig_gaussians == 0, "n_views should be integer"

    g = viewspace_points.grad                       # real autograd gradient [n_total, 2]
    g = g.reshape(n_views, n_orig_gaussians, -1)     # [n_views, n_orig, dim]
    # Per-view magnitude FIRST (avoids destructive vector interference across views).
    grad_norms = torch.norm(g[..., :2], dim=-1)              # [n_views, n_orig]

    if args.dens_viewspace == "mean":
        agg = grad_norms.mean(dim=0)
    elif args.dens_viewspace == "max":
        agg = grad_norms.max(dim=0).values
    elif args.dens_viewspace == "adj_mean":
        vis = visibility_filter.reshape(n_views, n_orig_gaussians).float()
        agg = (grad_norms * vis).sum(dim=0) / vis.sum(dim=0).clamp(min=1.0)
    elif args.dens_viewspace == "sum":
        agg = grad_norms.sum(dim=0)
    else:
        raise ValueError(f"Unknown dens_viewspace: {args.dens_viewspace}")
    return agg
def multi_instance_densification_stats(viewspace_points, n_orig_gaussians):
    """Per-canonical-gaussian densification statistics in the convention of single-image 3DGS.

    Differences to `multi_instance_viewspace_points` + visibility filter:
    - A (instance, gaussian) pair only counts as a view if the gaussian actually contributes to
      the image there (non-zero gradient). The frustum/radii visibility is True for virtually
      everything and does not account for occlusion by the object itself or by other instances.
    - The loss is normalised by the whole composite image that contains K objects, so the
      gradient of a single copy is ~1/K of what a single-object image would give. Multiplying by K
      restores single-object units, so the usual 3DGS densify_grad_threshold (2e-4) applies.

    Returns (grad_sum, count), both [n_orig_gaussians]: sum over contributing instance-views of
    K * ||dL/dmean2D||, and the number of contributing instance-views.
    """
    n_total = viewspace_points.shape[0]
    n_views = n_total // n_orig_gaussians
    assert n_total % n_orig_gaussians == 0, "n_views should be integer"
    g = viewspace_points.grad.reshape(n_views, n_orig_gaussians, -1)
    grad_norms = torch.norm(g[..., :2], dim=-1)             # [n_views, n_orig]
    contributes = (grad_norms > 0).float()
    return (grad_norms * n_views).sum(dim=0), contributes.sum(dim=0)


def draw_probes_on_image(image, camera, positions):
    """
    Project 3D probe positions onto the rendered image via the camera.
    image: [3, H, W] Tensor
    camera: Scene Camera object
    positions: [N, 3] Tensor
    return: [3, H, W] Tensor with red dots
    """
    with torch.no_grad():
        H, W = camera.image_height, camera.image_width
        
        # 1. Transform World -> Clip
        # Assuming positions are [N, 3]
        pts_hom = torch.cat([positions, torch.ones_like(positions[:, :1])], dim=1) # [N, 4]
        
        # In 3DGS codebases, full_proj_transform matches row-vector multiply: v' = v @ M
        clip_space = pts_hom @ camera.full_proj_transform
        
        # 2. Perspective Divide -> NDC
        w = clip_space[:, 3:4]
        # Avoid division by zero and filter points behind camera (w < 0 usually)
        mask_front = (w[:, 0] > 0.01)
        
        if not mask_front.any():
            return image

        clip_space = clip_space[mask_front]
        w = w[mask_front]
        
        ndc = clip_space[:, :3] / w
        
        # 3. Filter frustum [-1, 1]
        mask_frustum = (ndc[:, 0] >= -1) & (ndc[:, 0] <= 1) & \
                       (ndc[:, 1] >= -1) & (ndc[:, 1] <= 1)
        
        valid_ndc = ndc[mask_frustum]
        
        if valid_ndc.shape[0] == 0:
            return image
            
        # 4. Viewport Transform
        # NDC [-1, 1] -> Pixel [0, W], [0, H]
        px = ((valid_ndc[:, 0] + 1) * 0.5 * W).long()
        py = ((valid_ndc[:, 1] + 1) * 0.5 * H).long()
        
        # 5. Draw Red Dots
        out_img = image.clone()
        
        # Draw with a small kernel (cross shape) to make them visible
        offsets = [0, -2, 2]
        for dx in offsets:
            for dy in offsets:
                # Clamp to image bounds
                draw_x = torch.clamp(px + dx, 0, W-1)
                draw_y = torch.clamp(py + dy, 0, H-1)
                
                # Set Red (1, 0, 0)
                out_img[0, draw_y, draw_x] = 1.0
                out_img[1, draw_y, draw_x] = 0.0
                out_img[2, draw_y, draw_x] = 0.0
                
        return out_img