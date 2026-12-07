#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
import cv2
import math
from utils.graphics_utils import getWorld2View2, getProjectionMatrixCenterShift, focal2fov
from pytorch3d.transforms import matrix_to_rotation_6d, rotation_6d_to_matrix, matrix_to_quaternion, quaternion_to_matrix


def random_rotation_matrix(angle_deg, device="cuda"):
    """Generate a random rotation matrix with a rotation of `angle_deg` degrees
    around a uniformly sampled random axis.
    
    Args:
        angle_deg: float, rotation angle in degrees.
        device: torch device.
    Returns:
        R_noise: (3, 3) rotation matrix.
    """
    if angle_deg == 0.0:
        return torch.eye(3, device=device)
    
    # Random unit axis (uniformly on sphere)
    axis = torch.randn(3, device=device)
    axis = axis / axis.norm()
    
    # Convert angle to radians (as tensor for torch.sin/cos)
    angle_rad = torch.tensor(angle_deg * (np.pi / 180.0), device=device, dtype=torch.float32)
    
    # Rodrigues' rotation formula
    K = torch.tensor([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0]
    ], device=device, dtype=torch.float32)
    
    R_noise = torch.eye(3, device=device) + torch.sin(angle_rad) * K + (1 - torch.cos(angle_rad)) * (K @ K)
    return R_noise


class Camera(nn.Module):
    def __init__(self, 
                    colmap_id, R, T, FoVx, FoVy,fl_x,fl_y, image, 
                    image_name, uid,
                    trans=np.array([0.0, 0.0, 0.0]), scale=1.0, data_device = "cuda",              
                    rays_o=None, rays_d=None,mask=None,mask_visib=None,mask_xor=None,cx=None,cy=None,
                    optimize_pose=False,pose_noise_rot_deg=0.0,pose_noise_trans_cm=0.0,
                    pose_rot_repr="rot6d",pretrain_normal=None
    ):
        super(Camera, self).__init__()

        self.uid = uid
        self.colmap_id = colmap_id
        self.R = R      # this is the GT rotation
        self.T = T      # this is the GT translation
        self.FoVx = FoVx
        self.FoVy = FoVy
        self.fl_x = fl_x
        self.fl_y = fl_y
        self.mask = mask
        self.mask_visib = mask_visib
        self.cx=cx
        self.cy=cy
        self.image_name = image_name
        self.optimize_pose = optimize_pose
        self.pose_rot_repr = pose_rot_repr  # "rot6d" or "quaternion"
        self.pretrain_normal=pretrain_normal
  

        try:
            self.data_device = torch.device(data_device)
        except Exception as e:
            print(e)
            print(f"[Warning] Custom device {data_device} failed, fallback to default cuda device" )
            self.data_device = torch.device("cuda")

        self.original_image = image.clamp(0.0, 1.0).to(self.data_device)
        self.image_width = self.original_image.shape[2]
        self.image_height = self.original_image.shape[1]
        if mask is not None:
            self.mask=mask.to(self.data_device).contiguous()
        if mask_visib is not None:
            self.mask_visib=mask_visib.to(self.data_device).contiguous()
        if mask_xor is not None:
            self.mask_xor=mask_xor.to(self.data_device).contiguous()

        self.zfar = 100.0
        self.znear = 0.01

        self.trans = trans
        self.scale = scale
        # --- Optimizable object pose parameters ---
        R_tensor = torch.tensor(R, dtype=torch.float32, device="cuda")
        T_tensor = torch.tensor(T, dtype=torch.float32, device="cuda")

        if pose_noise_rot_deg > 0.0 and optimize_pose:
            R_noise = random_rotation_matrix(pose_noise_rot_deg, device="cuda")
            R_noisy = R_tensor @ R_noise.T
        else:
            R_noisy = R_tensor

        if pose_noise_trans_cm > 0.0 and optimize_pose:
            noise_meters = pose_noise_trans_cm / 100.0
            T_noise = torch.randn(3, device="cuda")
            T_noise = T_noise / T_noise.norm() * noise_meters
            T_noisy = T_tensor + T_noise
        else:
            T_noisy = T_tensor

        
        # Store GT references (using Gram-Schmidt roundtrip for rot6d consistency)
        self.R_gt_ortho = rotation_6d_to_matrix(
            matrix_to_rotation_6d(R_tensor.unsqueeze(0))
        ).squeeze(0).detach().clone()
        self.T_gt = T_tensor.detach().clone()

        # Initialize rotation parameter based on chosen representation
        if pose_rot_repr == "quat":
            quat_init = matrix_to_quaternion(R_noisy.unsqueeze(0)).squeeze(0)  # [4], wxyz convention
            self.quat_opt = nn.Parameter(quat_init, requires_grad=optimize_pose)
            # Still store rot6d_opt as a non-parameter buffer for compatibility
            self.rot6d_opt = None
        else:  # "rot6d" (default)
            rot6d_init = matrix_to_rotation_6d(R_noisy.unsqueeze(0)).squeeze(0)  # [6]
            self.rot6d_opt = nn.Parameter(rot6d_init, requires_grad=optimize_pose)
            self.quat_opt = None

        self.T_opt = nn.Parameter(T_noisy.clone(), requires_grad=optimize_pose)
        self.world_view_transform = torch.tensor(getWorld2View2(R, T, trans, scale)).transpose(0, 1).cuda()
        self.projection_matrix = getProjectionMatrixCenterShift(
            znear=self.znear, 
            zfar=self.zfar, 
            focal_x=self.fl_x,
            focal_y=self.fl_y,
            cx=self.cx,
            cy=self.cy,
            width=self.image_width,
            height=self.image_height,
            fovX=self.FoVx, 
            fovY=self.FoVy
        ).transpose(0, 1).cuda() 
        self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]
        
        self.rays_o = rays_o
        self.rays_d = rays_d

    @torch.no_grad()
    def refresh_from_opt_pose(self):
        """Recompute world_view_transform, full_proj_transform, camera_center and
        rays_d from the current optimised pose (R_opt / T_opt).  Call this once
        per iteration (or before evaluation) when pose_optimization is enabled."""
        if not self.optimize_pose:
            return
        from utils.graphics_utils import getWorld2View2
        from utils.camera_utils import get_rays
        import torch.nn.functional as _F

        R_np = self.R_opt.detach().cpu().numpy()          # (3, 3)
        T_np = self.T_opt.detach().cpu().numpy()           # (3,)

        self.world_view_transform = torch.tensor(
            getWorld2View2(R_np, T_np, self.trans, self.scale)
        ).transpose(0, 1).cuda()
        self.full_proj_transform = (
            self.world_view_transform.unsqueeze(0)
            .bmm(self.projection_matrix.unsqueeze(0))
        ).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]

        rays_o, rays_d = get_rays(
            self.image_width, self.image_height,
            self.FoVx, self.FoVy,
            R_np, T_np,
            cx=self.cx, cy=self.cy
        )
        self.rays_d = _F.normalize(rays_d.cuda(), dim=-1)
        self.rays_o = rays_o

    @property
    def R_opt(self):
        if self.pose_rot_repr == "quat":
            # Normalize quaternion to ensure valid rotation
            q_normalized = F.normalize(self.quat_opt, dim=-1)
            return quaternion_to_matrix(q_normalized)
        else:
            return rotation_6d_to_matrix(self.rot6d_opt)

class MiniCam:
    def __init__(self, width, height, fovy, fovx, znear, zfar, world_view_transform, full_proj_transform):
        self.image_width = width
        self.image_height = height    
        self.FoVy = fovy
        self.FoVx = fovx
        self.znear = znear
        self.zfar = zfar
        self.world_view_transform = world_view_transform
        self.full_proj_transform = full_proj_transform
        view_inv = torch.inverse(self.world_view_transform)
        self.camera_center = view_inv[3][:3]

