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

from argparse import ArgumentParser, Namespace
import os

class GroupParams:
    pass

class ParamGroup:
    def __init__(self, parser: ArgumentParser, name : str, fill_none = False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None 
            if shorthand:
                if t == bool:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, action="store_true")
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=t)
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action="store_true")
                else:
                    group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group

class ModelParams(ParamGroup): 
    def __init__(self, parser, sentinel=False):
        self._source_path = ""
        self._model_path = ""
        self._images = "images"
        self._resolution = -1
        self._white_background = False
        self.data_device = "cuda"
        self.eval = False
        self.render_items = ['RGB', 'Alpha', 'Normal', 'Depth', 'Edge', 'Curvature']
        self.name = ""  
        #ADC
        self.dens_viewspace = "sum"         # sum
        self.dens_radius = "max"            
        self.dens_visibility_filter="sum"   # sum. 

        self.pose_optimization = False
        self.pose_noise_rot_deg = 0.0   # rotation noise in degrees
        self.pose_noise_trans_cm = 0.0  # translation noise in centimeters
        self.pose_rot_repr="rot6d"   # rotation representation for pose optimization, either "rot6d" or "quat"

        self.pose_ape_log_interval = 100  # iterations between APE logging events
        self.use_gt_masks = False  # whether to use GT masks or SAM masks. 
        self.use_colmap = False  # whether to use COLMAP-based initialization (if false, use GT-based initialization)

        self.sparse_name ="points3D.ply"
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g

class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.depth_ratio = 0.0
        super().__init__(parser, "Pipeline Parameters")

class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.iterations = 30_000
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 30_000
        self.opacity_lr = 0.05
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.percent_dense = 0.01
        self.lambda_dssim = 0.2
        self.lambda_dist = 1000.0
        self.lambda_normal = 0.05
        self.opacity_cull = 0.05
        self.alpha_lr = 0.001
        self.colors_lr = 0.00015
        self.map_lr = 0.00

        self.positions_lp_lr = 0.001
        self.roughness_lr = 0.006
        self.sites_lr = 0.002
        self.dc_lr = 0.0004
        self.nn_k = 8
        self.topk = 8
        self.densification_interval = 100
        self.opacity_reset_interval = 3000 
        self.densify_from_iter = 500
        self.densify_until_iter = 15_000
        self.densify_grad_threshold = 0.00005

        self.lambda_alpha_loss=0.
        self.alpha_until=30000

        # new params

        # ---- Instance-mask consistency loss ----
        self.lambda_instance_mask = 1.   # 0 disables the loss
        self.instance_mask_from_iter = 0.  # enable from this iteration onward
        self.instance_mask_until_iter = -1  # -1 = keep until end

        # pretrained normal training
        self.pretrain_normal_loss_weight = 1.  # Weight for the pretrained normal loss
        self.use_pretrain_normal = False  # Whether to use the pretrained normal loss
        self.use_pretrain_normal_until_iter = 30_000  # Use the pretrained normal loss until this iteration
        self.pretrain_normal_flip_x = 1.0
        self.pretrain_normal_flip_y = -1.0
        self.pretrain_normal_flip_z = -1.0

        # Pose optimization params
        self.pose_R_lr = 0.001  
        self.pose_T_lr = 0.001
        self.pose_optimize_from_iter = 500
        self.pose_lr_final_factor = 0.01
        self.pose_gauge_fix_cam = -1  # Fix the pose of this camera (index) to remove gauge freedom; -1 = none


        # other new params
        self.lambda_opacity_loss = 0.001    #needed for xyz , not necessarely for dub?
        self.multi_instance = True
        self.max_num_gaussians = 100_000

        super().__init__(parser, "Optimization Parameters")