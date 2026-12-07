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

from scene.cameras import Camera
import numpy as np
import torch
import torch.nn.functional as F
from utils.general_utils import PILtoTorch
from utils.graphics_utils import fov2focal

WARNED = False

def get_rays(W, H, FoVx, FoVy, R, T, cx=None, cy=None):
    fx = fov2focal(FoVx, W)
    fy = fov2focal(FoVy, H)

    if cx is None:
        cx = 0.5 * W
    if cy is None:
        cy = 0.5 * H

    K = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
    ])
    
    RT = torch.cat([
        torch.Tensor(np.transpose(R)), 
        torch.Tensor(T)[...,None] 
    ], dim=-1)

    w2c = torch.cat([
        RT,
        torch.Tensor([[0,0,0,1]])
    ], dim=0)
    c2w = np.linalg.inv(w2c)
    c2w = torch.Tensor(c2w)
    c2w[:3, 1:3] *= -1
    
    i, j = torch.meshgrid(torch.linspace(0, W-1, W), torch.linspace(0, H-1, H))
    i = i.t()
    j = j.t()
    dirs = torch.stack([(i-K[0][2])/K[0][0], -(j-K[1][2])/K[1][1], -torch.ones_like(i)], -1)
    rays_d = torch.sum(dirs[..., np.newaxis, :] * c2w[:3,:3], -1)
    rays_o = c2w[:3,-1].expand(rays_d.shape)
    return rays_o, rays_d


def loadCam(args, id, cam_info, resolution_scale):
    orig_w, orig_h = cam_info.image.size

    if args.resolution in [1, 2, 3, 4, 5, 6, 8]:
        resolution = round(orig_w/(resolution_scale * args.resolution)), round(orig_h/(resolution_scale * args.resolution))
    else:  # should be a type that converts to float
        if args.resolution == -1:
            if orig_w > 1600:
                global WARNED
                if not WARNED:
                    print("[ INFO ] Encountered quite large input images (>1.6K pixels width), rescaling to 1.6K.\n "
                        "If this is not desired, please explicitly specify '--resolution/-r' as 1")
                    WARNED = True
                global_down = orig_w / 1600
            else:
                global_down = 1
        else:
            global_down = orig_w / args.resolution

        scale = float(global_down) * float(resolution_scale)
        resolution = (int(orig_w / scale), int(orig_h / scale))
    
    resized_image_rgb = PILtoTorch(cam_info.image, resolution)

    gt_image = resized_image_rgb
    mask = PILtoTorch(cam_info.mask, resolution)
    mask_visib = PILtoTorch(cam_info.mask_visib, resolution)
    mask_xor = mask * (1.0 - mask_visib) if mask is not None and mask_visib is not None else None

    # Scale intrinsics to match the actual (possibly downscaled) image resolution
    W = gt_image.shape[2]
    H = gt_image.shape[1]
    scale_x = W / orig_w
    scale_y = H / orig_h
    fl_x = cam_info.fl_x * scale_x
    fl_y = cam_info.fl_y * scale_y
    cx = cam_info.cx * scale_x
    cy = cam_info.cy * scale_y
    pretrain_normal = cam_info.pretrain_normal if cam_info.pretrain_normal is not None else None
    if pretrain_normal is not None:
        if isinstance(pretrain_normal, np.ndarray):
            pretrain_normal = torch.from_numpy(pretrain_normal).float()
        # Handle different storage formats: [H*W, 3] flat array or [H, W, 3]
        if pretrain_normal.dim() == 2 and pretrain_normal.shape[0] == H * W:
            # Flat array format [H*W, 3] -> reshape to [H, W, 3] -> permute to [3, H, W]
            pretrain_normal = pretrain_normal.view(H, W, 3).permute(2, 0, 1)
        elif pretrain_normal.dim() == 3 and pretrain_normal.shape[-1] == 3:
            # Format [H, W, 3] -> permute to [3, H, W]
            pretrain_normal = pretrain_normal.permute(2, 0, 1)
        # Resize pretrain normal to match the scaled image so that mask-centroid sampling
        # in translation_from_mask indexes the correct pixel.
        if pretrain_normal.shape[-2] != H or pretrain_normal.shape[-1] != W:
            d = pretrain_normal.unsqueeze(0)  # [1, 3, H, W]
            d = F.interpolate(d, size=(H, W), mode='nearest')
            pretrain_normal = d.squeeze(0)  # [3, H, W]
        
        # DECODE from [0,1] image encoding back to [-1,1] normal vector space
        # Normal maps are typically encoded as: encoded = (normal + 1) / 2
        # So we decode: normal = encoded * 2 - 1
        pretrain_normal = pretrain_normal * 2.0 - 1.0
        
        pretrain_normal = pretrain_normal.to(args.data_device)
    
    if mask is not None:
        mask = mask.to(args.data_device)
    if mask_visib is not None:
        mask_visib = mask_visib.to(args.data_device)
    if mask_xor is not None:
        mask_xor = mask_xor.to(args.data_device)
   

    if resized_image_rgb.shape[0] == 4:
        loaded_mask = resized_image_rgb[3:4, ...]

    rays_o, rays_d = get_rays(W, H, cam_info.FovX, cam_info.FovY, cam_info.R, cam_info.T, cx=cx, cy=cy)
    rays_d = F.normalize(rays_d.cuda(), dim=-1)
    
    return Camera(
        colmap_id=cam_info.uid, 
        R=cam_info.R, T=cam_info.T, 
        FoVx=cam_info.FovX, FoVy=cam_info.FovY, fl_x=fl_x, fl_y=fl_y, 
        image=gt_image,
        image_name=cam_info.image_name, uid=id, data_device=args.data_device,
        rays_o=rays_o, rays_d=rays_d, mask=mask, mask_visib=mask_visib, 
                  mask_xor=mask_xor, cx=cx, cy=cy,optimize_pose=args.pose_optimization,
                  pose_noise_rot_deg=args.pose_noise_rot_deg,pose_noise_trans_cm=args.pose_noise_trans_cm,pose_rot_repr=args.pose_rot_repr, pretrain_normal=pretrain_normal

    )

def cameraList_from_camInfos(cam_infos, resolution_scale, args):
    camera_list = []
    for id, c in enumerate(cam_infos):
        camera_list.append(loadCam(args, id, c, resolution_scale))
    return camera_list

def camera_to_JSON(id, camera : Camera):
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = camera.R.transpose()
    Rt[:3, 3] = camera.T
    Rt[3, 3] = 1.0

    W2C = np.linalg.inv(Rt)
    pos = W2C[:3, 3]
    rot = W2C[:3, :3]
    serializable_array_2d = [x.tolist() for x in rot]
    camera_entry = {
        'id' : id,
        'img_name' : camera.image_name,
        'width' : camera.width,
        'height' : camera.height,
        'position': pos.tolist(),
        'rotation': serializable_array_2d,
        'fy' : fov2focal(camera.FovY, camera.height),
        'fx' : fov2focal(camera.FovX, camera.width)
    }
    return camera_entry
