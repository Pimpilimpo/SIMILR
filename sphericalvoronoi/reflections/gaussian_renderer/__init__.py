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



# raasterizer_T accumulates T per instance stopping at accumulated opacity of 1.

import torchvision
import torch
import math
import os


from diff_surfel_rasterization_T import GaussianRasterizationSettings as GaussianRasterizationSettings_T
from diff_surfel_rasterization_T import GaussianRasterizer as GaussianRasterizer_T
from scene.gaussian_geom_model import GaussianModel
from utils.point_utils import depth_to_normal
import torch.nn.functional as F


def dot(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.sum(x*y, -1, keepdim=True)


def reflect(x: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    return 2*dot(x, n)*n - x

DIR="result/"


def render_df_T(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, override_color = None, config_name='results', dump_images=False, idx=1,is_train=False, iteration=None, canonical_illumination_model=None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    
    Args:
        pc: Transformed geometry (for multi-instance, this is the copied instances)
        canonical_illumination_model: Optional reference to canonical model for shared illumination.
            If None, uses pc's own illumination (single-instance mode).
    """
    
    rets = {}
    image_height = int(viewpoint_camera.image_height)
    image_width = int(viewpoint_camera.image_width)
 
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    include_inst_opacity = hasattr(pc, 'id') and pc.id is not None and pc.id.numel() > 0

    raster_settings = GaussianRasterizationSettings_T(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color*0.0,
        scale_modifier=1.0,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=False,
        include_feature=True,
        include_instance_opacity=include_inst_opacity
        # pipe.debug
    )

    rasterizer = GaussianRasterizer_T(raster_settings=raster_settings)
    
    means3D = pc.get_xyz
    means2D = screenspace_points
    opacity = pc.get_opacity
    scales = None
    rotations = None
    cov3D_precomp = None
    scales = pc.get_scaling
    rotations = pc.get_rotation
    
    albedo = pc.get_albedo
    pos = pc.get_xyz
    roughness = pc.get_roughness
    ids = pc.id                     # get the instance ids of the gaussians
    input_ts = torch.cat([roughness, pos], dim=-1)
    

        
    albedo_map, out_ts, radii, allmap, render_instance_opacity = rasterizer(
        means3D = means3D,
        means2D = means2D,
        shs = None,
        colors_precomp = albedo,
        language_feature_precomp = input_ts,
        instance_id_precomp = ids if include_inst_opacity else None,
        opacities = opacity,
        scales = scales,
        rotations = rotations,
        cov3D_precomp = cov3D_precomp
    )
    
    # additional regularizations
    render_alpha = allmap[1:2]

    # get normal map
    # transform normal from view space to world space
    render_normal = allmap[2:5]
    render_normal = (render_normal.permute(1,2,0) @ (viewpoint_camera.world_view_transform[:3,:3].T)).permute(2,0,1)
    
        
    #get median depth map
    render_depth_median = allmap[5:6]
    render_depth_median = torch.nan_to_num(render_depth_median, 0, 0)

    # get expected depth map
    render_depth_expected = allmap[0:1]
    render_depth_expected = (render_depth_expected / render_alpha)
    render_depth_expected = torch.nan_to_num(render_depth_expected, 0, 0)
    

    surf_depth = render_depth_expected * (1-pipe.depth_ratio) + (pipe.depth_ratio) * render_depth_median
    surf_normal = depth_to_normal(viewpoint_camera, surf_depth)
    surf_normal = surf_normal.permute(2,0,1)
    # remember to multiply with accum_alpha since render_normal is unnormalized.
    surf_normal = surf_normal * (render_alpha).detach()

    # get dist map
    render_dist = allmap[6:7]

    out_ts = out_ts.permute(1,2,0)
    
    albedo_map = albedo_map.permute(1,2,0)
    roughness_map = out_ts[..., :1]
    pos_map = out_ts[..., 1:]
    
    
    normals = render_normal.permute(1,2,0)
    # FIX: Normalize normals before reflection to handle edges where alpha < 1
    normals = F.normalize(normals, dim=-1)
    viewdirs = viewpoint_camera.rays_d
    wo = F.normalize(reflect(-viewdirs, normals), dim=-1)
    
    with torch.no_grad():
        select_index = (render_alpha.reshape(-1,) > 0.05).nonzero(as_tuple=True)[0]
    
    wo = wo.reshape(-1, 3)[select_index]

    roughness_map = roughness_map.reshape(-1, 1)[select_index]
    albedo_map = albedo_map.reshape(-1, 3)[select_index]
    viewdirs = viewdirs.reshape(-1, 3)[select_index]

    spec_light = None
    diff_light = albedo_map 
    if  pc.use_specular:
        # Use canonical illumination model if provided (multi-instance mode)
        illum_pc = canonical_illumination_model #if canonical_illumination_model is not None else pc
        pos_map = pos_map.reshape(-1, 3)[select_index]
        spec_light,c_far,c_near = illum_pc.compute_specular(wo, pos_map, roughness_map,iteration=iteration)
        diff_light = albedo_map
        pbr_rgb =  spec_light + diff_light
    else:
        pbr_rgb = albedo_map

    
    output_rgb = torch.zeros(image_height, image_width, 3).cuda()
    output_rgb.reshape(-1, 3)[select_index] = pbr_rgb
    output_rgb = output_rgb.permute(2,0,1)
    

    rg_map = torch.zeros(image_height, image_width, 3).cuda()
    rg_map.reshape(-1, 3)[select_index] = roughness_map
    rg_map = rg_map.permute(2,0,1)
    
    
    albedo_map = torch.zeros(image_height, image_width, 3).cuda()
    albedo_map.reshape(-1, 3)[select_index] = diff_light
    albedo_map = albedo_map.permute(2,0,1)
    

    if spec_light is not None:
        specular_map = torch.zeros(image_height, image_width, 3).cuda()
        specular_map.reshape(-1, 3)[select_index] = spec_light
        specular_map = specular_map.permute(2,0,1)
        c_far_map = torch.zeros(image_height, image_width, 3).cuda()
        c_far_map.reshape(-1, 3)[select_index] = c_far
        c_far_map = c_far_map.permute(2,0,1)
        if pc.use_probes:
            c_near_map = torch.zeros(image_height, image_width, 3).cuda()
            c_near_map.reshape(-1, 3)[select_index] = c_near
            c_near_map = c_near_map.permute(2,0,1)
        else:
            c_near_map = None
    else:
        specular_map = None
        c_far_map = None
        c_near_map = None
    
    rets.update({
        'render': output_rgb,
        'rend_alpha': render_alpha,
        'rend_normal': render_normal,
        'rend_dist': render_dist,
        'surf_depth': surf_depth,
        'surf_normal': surf_normal,
        "viewspace_points": means2D,
        "visibility_filter" : radii > 0,
        "radii": radii,
        "roughness_map": roughness_map,
        "select_index": select_index,
        'pred_normals': None,
        'opacities': opacity,
        'render_instance_opacity': render_instance_opacity,
        'roughness_map': rg_map,
        'specular_map': (specular_map) if specular_map is not None else None,
        'c_far_map': (c_far_map) if c_far_map is not None else None,
        'c_near_map': (c_near_map) if c_near_map is not None else None,
        'albedo_map': albedo_map,
        'pos_map': pos_map,
        # Aliases for PGSR compatibility
        'rendered_normal': render_normal,
        'depth_normal': surf_normal
    }) 
    
    
    with torch.no_grad():
        
        if dump_images:
            
            os.makedirs(os.path.join(pc.model_path, config_name, 'albedo'), exist_ok=True)
            os.makedirs(os.path.join(pc.model_path, config_name, 'specular'), exist_ok=True)
            os.makedirs(os.path.join(pc.model_path, config_name, 'roughness'), exist_ok=True)
            os.makedirs(os.path.join(pc.model_path, config_name, 'normals'), exist_ok=True)
            os.makedirs(os.path.join(pc.model_path, config_name, 'positions'), exist_ok=True)
            os.makedirs(os.path.join(pc.model_path, config_name, 'outputs'), exist_ok=True)
            
            
            out = output_rgb * render_alpha + (1-render_alpha) * bg_color[:, None, None]
            albedo_map = torch.zeros(image_height, image_width, 3).cuda()
            albedo_map.reshape(-1, 3)[select_index] = diff_light
            albedo_map = albedo_map.permute(2,0,1)
            
            render_normal = F.normalize(render_normal, dim=0)
            torchvision.utils.save_image(((render_normal+1)/2) * render_alpha, os.path.join(pc.model_path, config_name, 'normals', f'{idx}.png'))
            torchvision.utils.save_image(albedo_map, os.path.join(pc.model_path, config_name, 'albedo', f'{idx}.png'))
            torchvision.utils.save_image(out, os.path.join(pc.model_path, config_name, 'outputs', f'{idx}.png'))
            
            
            if pc.use_specular:
                specular_map = torch.zeros(image_height, image_width, 3).cuda()
                specular_map.reshape(-1, 3)[select_index] = spec_light
                specular_map = specular_map.permute(2,0,1)
                
                rg_map = torch.zeros(image_height, image_width, 3).cuda()
                rg_map.reshape(-1, 3)[select_index] = roughness_map
                rg_map = rg_map.permute(2,0,1)
                
                p_map = torch.zeros(image_height, image_width, 3).cuda()
                p_map.reshape(-1, 3)[select_index] = pos_map
                p_map = p_map.permute(2,0,1)
                
                x_min, x_max = pc._xyz.min(), pc._xyz.max()
                p_map = (p_map - x_min) / (x_max - x_min + 1e-10)
                

                torchvision.utils.save_image(specular_map,os.path.join(pc.model_path, config_name, 'specular', f'{idx}.png'))
                torchvision.utils.save_image(rg_map, os.path.join(pc.model_path, config_name, 'roughness', f'{idx}.png'))
                torchvision.utils.save_image(p_map, os.path.join(pc.model_path, config_name, 'positions', f'{idx}.png'))
            
    return rets