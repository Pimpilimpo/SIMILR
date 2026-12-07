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
import os
# Fix CUDA architecture compatibility - force compilation for compute_80 (A100) instead of 89 (4090)
os.environ['TORCH_CUDA_ARCH_LIST'] = '8.0'

import numpy as np
import os
import torch
from utils.loss_utils import get_normal_loss, l1_loss, ssim, instance_mask_consistency_loss,  compute_normal_angular_error_deg
try:
    from fused_ssim import fused_ssim
    FUSED_SSIM_AVAILABLE = True
except:
    input("[Debug] no fused ssim avaliable. press enter to continue")
    FUSED_SSIM_AVAILABLE = False

from gaussian_renderer import network_gui,render_df_T
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state,get_expon_lr_func
import uuid
from tqdm import tqdm
from utils.image_utils import psnr, render_net_image
from utils.render_progress_video import assemble_training_video
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
from lpipsPyTorch import lpips
import json
import torch.nn.functional as F
import torchvision
import time 

from utils.multi_instance_utils import create_dummy_from_k_R_T,multi_instance_radii,multi_instance_viewspace_points,multi_instance_densification_stats,multi_instance_visibility_filter,draw_probes_on_image
from utils.evo_eval import compute_ape_from_transforms
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
    print('TB found')
except ImportError:
    TENSORBOARD_FOUND = False
    print('Tb not found')

def _tb_normal_image(tag_writer, name, tensor, global_step):
    """Encode a [-1,1] normal map (3,H,W) as [0,1] RGB and log to TensorBoard."""
    n = tensor.detach() if tensor.requires_grad else tensor
    n = (n + 1.0) / 2.0          # [-1,1] -> [0,1]
    n = n.clamp(0.0, 1.0)
    n = n.squeeze() if n.dim() > 3 else n
    tag_writer.add_images(name, n[None], global_step=global_step)


def log_normals_to_tb(tb_writer, render_pkg, global_step, side_by_side=True):
    """Log the rendered and the depth-derived (surf) normal maps to TensorBoard.

    - "normal/rend_normal": the rasteriser normal map (view/world space) from
      the current render.
    - "normal/surf_normal": the normal map computed from the rendered depth
      (`depth_to_normal`) -- an independent check of the same surface.
    - Optionally "normal/rend_vs_surf": a side-by-side image stitching both maps
      for a quick visual comparison of their agreement.

    Both are encoded from [-1,1] to [0,1] for display. All no-op if TensorBoard
    is unavailable.
    """
    if tb_writer is None:
        return
    _tb_normal_image(tb_writer, "normal/rend_normal",
                     render_pkg.get("rend_normal"), global_step)
    _tb_normal_image(tb_writer, "normal/surf_normal",
                     render_pkg.get("surf_normal"), global_step)
    if side_by_side and "rend_normal" in render_pkg and "surf_normal" in render_pkg:
        rn = ((render_pkg["rend_normal"].detach() + 1.0) / 2.0).clamp(0.0, 1.0)
        sn = ((render_pkg["surf_normal"].detach() + 1.0) / 2.0).clamp(0.0, 1.0)
        rn = rn.squeeze() if rn.dim() > 3 else rn   # [3, H, W]
        sn = sn.squeeze() if sn.dim() > 3 else sn
        gap = torch.ones(3, rn.shape[-2], 3, device=rn.device, dtype=rn.dtype)  # small seam
        combined = torch.cat([rn, gap, sn], dim=-1)   # [3, H, 2*W + 3]
        tb_writer.add_images("normal/rend_vs_surf", combined[None],
                             global_step=global_step)

def binary_cross_entropy(input, target):
    """
    F.binary_cross_entropy is not numerically stable in mixed-precision training.
    """
    return -(target * torch.log(input + 1e-10) + (1 - target) * torch.log(1 - input + 1e-10)).mean()


def write(string):
    with open(os.path.join(args.model_path, 'results.csv'), 'a') as f:
        print(string, file=f)


def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint):
    first_iter = 0

    dataset.load_path = args.load_path
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(num_probes=args.num_probes, num_sites=args.num_sites, map_res=args.map_res,nn_k=args.nn_k,topk=args.topk)
    scene = Scene(dataset, gaussians,multi_instance=args.multi_instance)
    gaussians.training_setup(opt)

    if checkpoint or args.eval_only:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)
        
    gaussians.model_path = args.model_path

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    ema_dist_for_log = 0.0
    ema_normal_for_log = 0.0

    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    
    viewpoint_stack = scene.getTrainCameras(scale=1.0).copy()

    gaussians.use_specular = False
    gaussians.use_probes = False
    gaussians.train()
    #create dummy cam for multi object rendering. this cam can be initialized before the training loop as the position is static (hopefully...)
    render_fun = render_df_T
    multi_obj_cam=create_dummy_from_k_R_T(cam=scene.train_cameras[1.0][0],    R = np.array(     [[1.0, 0.0, 0.0],              
        [0.0, 1, 0.0],
        [0.0, 0.0, 1.0]]),

    T = np.array([0, 0, 0])) # Assuming no translation for dummy camera)

    # Pre-allocate a reusable GaussianModel for multi-instance rendering (geometry-only cache)
    # Illumination is shared from canonical model during render, so cache only needs geometry buffers
    copied_gaussians_cache = GaussianModel(num_probes=args.num_probes, num_sites=args.num_sites, map_res=args.map_res, nn_k=args.nn_k, topk=args.topk)
    
        #use a static viewstack
    viewpoint_stack_static = scene.getTrainCameras().copy() # use a static viewpoint stack for the multi-object loss. needs to be inside the training loop as the poses might change during training later on
    # Get dimensions from first camera
    first_cam = viewpoint_stack_static[0]
    H_first_cam, W_first_cam = first_cam.image_height, first_cam.image_width
    gt_image_static=multi_obj_cam.original_image.cuda()
    

    # Helper: build batched masks from the fixed (non-optimizable) GT masks.
    def build_batched_masks(vp_stack, device):
        """Returns masks_batched, masks_visib_batched as [N, H, W] tensors
        from the fixed GT masks stored on each camera."""
        m_visib = torch.stack([
            vp.mask_visib.to(device) for vp in vp_stack
            if vp.mask_visib is not None
        ], dim=0)
        m = torch.stack([
            vp.mask.to(device) for vp in vp_stack
            if vp.mask is not None
        ], dim=0)
        return m, m_visib


    masks_batched, masks_visib_batched = build_batched_masks(viewpoint_stack_static, dataset.data_device)

    # Union over instances -> [H, W] masks for photometric / normal supervision.
    mask_visib_total = torch.max(masks_visib_batched, dim=0).values  # [H, W]
    mask_total = torch.max(masks_batched, dim=0).values  # [H, W]
    mask_diff = mask_total - mask_visib_total

    # === Training-progress visualization (--render) ===
    # When enabled, save a full-scene RGB frame every `render_interval` iters

    render_dir = None
    _render_frame_counter = 0
    render_iters = set()
    if args.render:
        render_dir = os.path.join(scene.model_path, "render_progress")
        os.makedirs(render_dir, exist_ok=True)
        # Union of visible masks (detached) from the FULL stack, used to composite
        # the GT frame over white exactly where the objects appear.
        mask_visib_all = torch.max(masks_visib_batched.detach(), dim=0).values  # [H, W]
        # Which iterations get a recorded frame: from 1 to opt.iterations every
        # render_interval, plus always the final iteration.
        _ri = max(1, args.render_interval)
        render_iters = set(range(1, opt.iterations + 1, _ri))
        render_iters.add(opt.iterations)

    def _save_training_frame(tensor_rgb, frame_idx, iteration_tag=None):
        """Downscale + annotate a [3, H, W] cuda RGB tensor and write it as a PNG.
        Returns the absolute path of the written file (or None on failure)."""
        try:
            frame = tensor_rgb.detach().float().clamp(0.0, 1.0)
            if frame.ndim == 4:
                frame = frame[0]
            h, w = frame.shape[-2], frame.shape[-1]
            max_w = args.render_max_width
            if w > max_w:
                scale = max_w / float(w)
                nw, nh = max_w, max(int(round(h * scale)), 1)
                frame = F.interpolate(frame.unsqueeze(0), size=(nh, nw),
                                      mode="bilinear", align_corners=False).squeeze(0)
            # Move to CPU as a [H, W, 3] uint8 numpy array for drawing/encoding.
            frame = frame.permute(1, 2, 0).cpu().numpy()
            frame = (frame * 255.0).astype(np.uint8)
            # Annotate with the iteration tag (if any).
            if iteration_tag is not None:
                import cv2 as _cv2
                # Black background strip at the bottom for readable white text.
                bar_h = max(18, int(round(frame.shape[0] * 0.04)))
                bar = np.zeros((bar_h, frame.shape[1], 3), dtype=np.uint8)
                frame = np.concatenate([frame, bar], axis=0)
                _cv2.putText(frame, iteration_tag, (8, frame.shape[0] - 6),
                             _cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
                             _cv2.LINE_AA)
            from PIL import Image
            Image.fromarray(frame).save(
                os.path.join(render_dir, f"frame_{frame_idx:06d}.png"))
            return os.path.join(render_dir, f"frame_{frame_idx:06d}.png")
        except Exception as e:
            print(f"[WARN] --render frame save failed (iter {iteration_tag}): {e}")
            return None

    if args.render:
        # Frame 0 = the GT supervision image, composited over white (excluding
        # regions occluded by e.g. the bin), so the video starts from the reference.
        _gt_for_render = (gt_image_static * mask_visib_all[None, ...]
                          + torch.ones_like(gt_image_static)
                          * (1.0 - mask_visib_all[None, ...]))
        _save_training_frame(_gt_for_render, 0, iteration_tag="GT")
        _render_frame_counter += 1


    if args.use_pretrain_normal:
        # Check if pretrain_normal was actually loaded from the dataset
        if viewpoint_stack_static[0].pretrain_normal is None:
            print("[WARNING] --use_pretrain_normal was set, but no pretrain_normal data was "
                  "loaded for the first camera (pretrain_normal_path may be missing or invalid). "
                  "Disabling pretrained normal supervision for this run.")
            pretrain_normal = None
            pretrain_normal_flip = None
        else:
            pretrain_normal=viewpoint_stack_static[0].pretrain_normal.to("cuda")  # Assuming all cameras share the same pretrain normal map, shape [3, H, W], decoded to [-1, 1]
            # Per-axis sign flip applied to `pretrain_normal` before comparing it to the renderer's
            # own normal
            pretrain_normal_flip = torch.tensor(
                [args.pretrain_normal_flip_x, args.pretrain_normal_flip_y, args.pretrain_normal_flip_z],
                device="cuda", dtype=pretrain_normal.dtype)

    _flip = torch.tensor(
        [args.pretrain_normal_flip_x, args.pretrain_normal_flip_y, args.pretrain_normal_flip_z],
        device="cuda", dtype=torch.float32)
    if _flip.is_cuda is False:
        _flip = _flip.to("cuda")

    def _load_eval_rgb(path):
        """Load a [3,H,W] cuda tensor. `is_normal=True` -> decode edges to [-1,1] & flip.
        `is_normal=False` -> sRGB [0,1]. Returns None if missing/unreadable."""
        try:
            import cv2 as _v
            if not os.path.exists(path):
                return None
            img = _v.imread(path, _v.IMREAD_UNCHANGED)
            if img is None or img.ndim != 3:
                return None
            img = _v.cvtColor(img[..., :3], _v.COLOR_BGR2RGB)
            img = img.astype(np.float32) / 255.0 * 2.0 - 1.0      # [-1,1]
            t = torch.from_numpy(img.transpose(2, 0, 1)).float().to("cuda")
            t = t * _flip[:, None, None]
            if (t.shape[-2] != H_first_cam or t.shape[-1] != W_first_cam):
                t = F.interpolate(t.unsqueeze(0), size=(H_first_cam, W_first_cam),
                                  mode="bilinear", align_corners=False).squeeze(0)
            return t
        except Exception:
            return None

    gt_normal_for_eval = None
    marigold_normal_for_eval = None
    _gt_normal_path = os.path.join(args.source_path, "images", "000_normal.png")
    _mari_normal_path = os.path.join(args.source_path, "images", "000_rgb_marigold_normal.png")
    gt_normal_for_eval = _load_eval_rgb(_gt_normal_path)
    marigold_normal_for_eval = _load_eval_rgb(_mari_normal_path)

    if gt_normal_for_eval is not None:
        print(f"[EvalGT] Loaded GT normal from {_gt_normal_path} "
              f"({gt_normal_for_eval.shape[-2]}x{gt_normal_for_eval.shape[-1]})")
    else:
        print(f"[EvalGT] GT normal not available at {_gt_normal_path}")
    if marigold_normal_for_eval is not None:
        print(f"[EvalGT] Loaded Marigold normal from {_mari_normal_path}")
    else:
        print(f"[EvalGT] Marigold normal not available at {_mari_normal_path}")

    # --- Pose optimizer setup ---
    pose_optimizer = None
    if args.pose_optimization and args.multi_instance:
        pose_params = []
        # Gauge fixing: since all instances share one canonical shape, a global rigid
        # (rotation + translation), and even depth/scale, transform of that shared shape
        # can be exactly compensated by the opposite transform of every per-instance pose
        # without changing any rendered image. Nothing in the loss constrains this null
        # space, so it drifts freely (correlated rot/trans "error" growth on all cameras).
        # Freezing one reference camera's pose at its initial value anchors the shared frame
        # and removes this ambiguity. Which camera is anchored is set via `--pose_gauge_fix_cam`
        # (default 0 = first camera); pass `-1` to disable gauge fixing entirely.
        gauge_anchor_uid = args.pose_gauge_fix_cam
        gauge_anchor_cam = None
        if gauge_anchor_uid >= 0:
            for cam in viewpoint_stack_static:
                if cam.optimize_pose and cam.uid == gauge_anchor_uid:
                    gauge_anchor_cam = cam
                    break
        for cam in viewpoint_stack_static:
            if cam.optimize_pose:
                # Freeze the chosen gauge-anchor camera's pose instead of adding it to the optimizer.
                if cam is gauge_anchor_cam:
                    if cam.pose_rot_repr == "quat":
                        cam.quat_opt.requires_grad_(False)
                    else:
                        cam.rot6d_opt.requires_grad_(False)
                    cam.T_opt.requires_grad_(False)
                    print(f"[Pose Optimization] Fixing camera {cam.uid} as gauge anchor (pose frozen at init)")
                    continue
                # Use the correct rotation parameter based on representation
                if cam.pose_rot_repr == "quat":
                    pose_params.append({'params': [cam.quat_opt], 'lr': opt.pose_R_lr, 'name': f'quat_opt_{cam.uid}'})
                else:
                    pose_params.append({'params': [cam.rot6d_opt], 'lr': opt.pose_R_lr, 'name': f'rot6d_opt_{cam.uid}'})
                pose_params.append({'params': [cam.T_opt], 'lr': opt.pose_T_lr, 'name': f'T_opt_{cam.uid}'})
        if pose_params:
            pose_optimizer = torch.optim.Adam(pose_params, lr=0.0, eps=1e-15)
            pose_lr_scheduler = get_expon_lr_func(
                lr_init=1.0,
                lr_final=opt.pose_lr_final_factor,
                max_steps=opt.iterations
            )
            if gauge_anchor_uid >= 0 and gauge_anchor_cam is None:
                print(f"[WARNING] --pose_gauge_fix_cam={gauge_anchor_uid} did not match any optimize_pose camera in the viewpoint stack. "
                      "No gauge anchor frozen; pose drift may occur.")
            print(f"[Pose Optimization] Registered {len(pose_params)} pose parameter groups for {len(pose_params)//2} cameras")
            print(f"[Pose Optimization] Rotation representation: {args.pose_rot_repr}")
        else:
            print("[Pose Optimization] No cameras with optimize_pose=True found")



    mask_for_normal = None
    angular_error_pretrain = None
    start = time.time()
    _l1_csv = None
    if args.log_l1_every_iteration and not args.eval_only:
        _l1_csv_path = os.path.join(scene.model_path, "l1_loss.csv")
        os.makedirs(scene.model_path, exist_ok=True)
        _l1_csv = open(_l1_csv_path, "w", newline="")
        _l1_csv.write("iteration,l1_loss\n")
        _l1_csv.flush()
        print(f"[L1] Logging L1 loss every iteration to {_l1_csv_path}")

    # Optional per-iteration L1 error-image dumps (--log_l1 500 501 ...). At each
    # requested iteration we save |render - gt| into <name>/l1_error/iter%06d.png.
    _l1_error_dir = None
    if args.log_l1 and not args.eval_only:
        _l1_error_dir = os.path.join(scene.model_path, "l1_error")
        os.makedirs(_l1_error_dir, exist_ok=True)
        _l1_error_iters = set(int(i) for i in args.log_l1)
        print(f"[L1] Will dump per-pixel L1 error images at iterations "
              f"{sorted(_l1_error_iters)} into {_l1_error_dir}")

        
    for iteration in range(first_iter, opt.iterations + 1):   



        iter_start.record()
        # --- Update pose learning rate ---
        if pose_optimizer is not None and iteration >= opt.pose_optimize_from_iter:
            lr_scale = pose_lr_scheduler(iteration)
            for pg in pose_optimizer.param_groups:
                if 'rot6d_opt' in pg['name'] or 'quat_opt' in pg['name']:
                    pg['lr'] = opt.pose_R_lr * lr_scale 
                elif 'T_opt' in pg['name']:
                    pg['lr'] = opt.pose_T_lr * lr_scale

        bg = torch.rand((3), device="cuda") if args.rand_bg else torch.zeros((3), device='cuda')
        
        if args.eval_only:
            training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), 
                            testing_iterations, scene, render_fun, (pipe, bg), eval_lpips=False, dump_images=False)
            return
        
        if ((iteration == 1 or iteration % 501 == 0 )and gaussians.use_probes):
            gaussians.compute_top_idx()
     
        if iteration == args.warmup_iters_envmap: # first warmup_iters iter diffuse only
            gaussians.use_specular = True
        if iteration == args.warmup_iters_probes: # enable learning of probe positions
            gaussians.use_probes = True
            gaussians.compute_top_idx()
            print("[Debug]: Be sure that the light probes are initialized correctly!!!")
        if iteration == 28_000: #disable learning of positions and sites 
            for param in gaussians.optimizer.param_groups:
                if param['name'] in ['sites_lp', 'positions_lp']: 
                    param['lr'] = 0

        gaussians.update_learning_rate(iteration)
        loss = 0.0
        pbr_rgb = None
        Ll1 = 0.0

        n_orig_gaussians=gaussians.get_xyz.shape[0]
        
        copied_gaussians=gaussians.create_transformed_gaussians(viewpoint_stack_static, args,iteration, copied_gaussians_cache=copied_gaussians_cache)
 
        render_pkg = render_fun(multi_obj_cam, copied_gaussians, pipe, bg, iteration, dump_images=False, is_train=False, iteration=iteration, 
                                canonical_illumination_model=gaussians) # Pass canonical model for shared illumination
        viewspace_point_tensor_multi_instance, visibility_filter_multi_instance, radii_multi_instance =  render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]
        if iteration ==1:
            torchvision.utils.save_image(render_pkg['render'], 'rendered.png')

        ''' 
        When using the multi instance loss, the visibility filter needs to be calculated for the original gaussians, not the transformed ones.
        '''
        visibility_filter=multi_instance_visibility_filter(visibility_filter_multi_instance,n_orig_gaussians,args.dens_visibility_filter)
        radii=multi_instance_radii(radii_multi_instance,n_orig_gaussians,args)
        
        mask_visib_for_gt = mask_visib_total
        mask_diff_for_gt =  mask_diff

        gt_image=gt_image_static*mask_visib_for_gt[None, ...]+ bg[:, None, None] * (1.0 - mask_visib_for_gt[None, ...].float())
        
        pbr_rgb = render_pkg["render"] * render_pkg["rend_alpha"] + (1-render_pkg["rend_alpha"]) * bg[:, None, None]        # do not use the mask but rendered alpha here  
        #here, add masking for parts that are occluded not by other instances but by e.g. the bin FIXME
        pbr_rgb=pbr_rgb*(1-mask_diff_for_gt[None,...])+bg[:, None, None]*(mask_diff_for_gt[None,...]) # set pixels to background color where objects are occluded by the bin or sth else, so that they do not contribute to the loss. do not use the mask_visib_total here, because it can happen that objects are occluded by other objects but not by the bin, and those should still contribute to the loss. only mask out parts that are occluded by the bin or sth else, which can be identified by mask_diff
        image=pbr_rgb

        Ll1 = l1_loss(pbr_rgb, gt_image)


        # --- SSIM ---

        if FUSED_SSIM_AVAILABLE:
            ssim_value = fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))
        else:
            ssim_value = ssim(pbr_rgb, gt_image)
            

        loss_pbr = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)
        loss += loss_pbr

        n_instances = len(viewpoint_stack_static)    
        
        inst_opacity = render_pkg.get('render_instance_opacity')
        ins_loss = torch.tensor(0.0, device="cuda")          # default when gated off / not available
        ins_loss_weighted = torch.tensor(0.0, device="cuda")
        inst_active = (args.lambda_instance_mask > 0.0
                       and iteration >= args.instance_mask_from_iter
                       and (args.instance_mask_until_iter < 0 or iteration < args.instance_mask_until_iter)
                       and inst_opacity is not None)

        # Classic alpha loss vs the GT instance-union mask. Skipped when the
        # instance-mask loss is active, since that loss already supervises the
        # rendered-opacity coverage per pixel
        if iteration < args.alpha_until and not inst_active:
            alpha=render_pkg["rend_alpha"]


            alpha_loss = binary_cross_entropy(alpha, mask_total[None, ...].float())  

            loss += args.lambda_alpha_loss*alpha_loss
        else:
            alpha_loss=torch.tensor(0.0, device="cuda")

        if inst_active:
            if inst_opacity.shape[0] <= 1:
                # Only the all-zero bg channel (or empty) -> nothing to supervise.
                ins_loss = torch.tensor(0.0, device="cuda")
                ins_loss_weighted = torch.tensor(0.0, device="cuda")
            elif masks_visib_batched.shape[0] == (inst_opacity.shape[0] - 1):
                ins = inst_opacity[1:]                       # [K, H, W], bg (id 0) dropped
                gt_visib = masks_visib_batched       # [K, H, W] GT visible masks
                alpha_hw = render_pkg["rend_alpha"].squeeze(0)
                ins_loss = instance_mask_consistency_loss(
                    ins, alpha_hw,
                    gt_visib_masks=gt_visib,
                )

                ins_loss_weighted = args.lambda_instance_mask * ins_loss 

                loss += ins_loss_weighted
            else:
                # Instance count != mask count -> cannot align; skip rather than feed a
                # garbage target that can destabilise training.
                print(f"[WARN] iter {iteration}: instance-mask loss SKIPPED: "
                      f"inst_opacity channels ({(inst_opacity.shape[0])-1} after bg drop) "
                      f"!= masks channels ({masks_visib_batched.shape[0]}).")
                ins_loss = torch.tensor(0.0, device="cuda")
                ins_loss_weighted = torch.tensor(0.0, device="cuda")



        lambda_normal = args.lambda_normal#0.05 if iteration < 700 else 0.05
        rend_normal = render_pkg['rend_normal']
        surf_normal = render_pkg['surf_normal']

        dot = (rend_normal * surf_normal).sum(dim=0)          # [H, W]                  # this loss calculation is somewhat odd. in background regions, where there is no geometry, the loss will be 1, but there are no gradients, so it simply inflates the loss but does not really change anyhting at all...
        normal_loss = lambda_normal * (1.0 - dot.clamp(-1.0, 1.0)).mean()
        loss += normal_loss                                  

        rend_dist = render_pkg['rend_dist']
        dist_loss = opt.lambda_dist * rend_dist.mean()
        loss += dist_loss


        loss += args.lambda_opacity_loss * gaussians.get_opacity.abs().mean()



        pretrain_normal_loss = torch.tensor(0.0, device="cuda")
        if args.use_pretrain_normal and iteration < args.use_pretrain_normal_until_iter and pretrain_normal is not None:
            # Valid pixels: visible, not occluded by e.g. the bin, not dropped/removed this
            # iteration, and not permanently ignored 
            valid_normal_mask = mask_visib_for_gt * (1.0 - mask_diff_for_gt)
            mask_for_normal = (valid_normal_mask.squeeze() > 0.5)  # [H, W] bool

            if mask_for_normal.any():
                # rend_normal is [3, H, W]; permute to [H, W, 3] then index with [H, W] mask -> [N, 3]
                normal_pred = rend_normal.permute(1, 2, 0)[mask_for_normal]  # [N, 3]
                normal_gt = (pretrain_normal.permute(1, 2, 0) * pretrain_normal_flip)[mask_for_normal]  # [N, 3]
                pretrain_normal_loss = get_normal_loss(normal_pred, normal_gt)

                with torch.no_grad():
                    normal_pred_n = F.normalize(normal_pred, dim=-1)
                    normal_gt_n = F.normalize(normal_gt, dim=-1)
                    dot_pretrain = (normal_pred_n * normal_gt_n).sum(-1).clamp(-1.0, 1.0)
                    angular_error_pretrain = torch.acos(dot_pretrain)  # [N], radians

            loss += args.pretrain_normal_loss_weight * pretrain_normal_loss




        total_loss = loss
        total_loss.backward()
        if args.multi_instance:
            if args.dens_viewspace == "contrib_norm":
                dens_grad_sum, dens_count = multi_instance_densification_stats(
                    viewspace_point_tensor_multi_instance, n_orig_gaussians)
            else:
                viewspace_mag = multi_instance_viewspace_points(
                    viewspace_point_tensor_multi_instance, n_orig_gaussians,
                    visibility_filter_multi_instance, args)
        if _l1_csv is not None:
            _l1_csv.write(f"{iteration},{float(Ll1):.8e}\n")
            _l1_csv.flush()

        # Dump the per-pixel L1 error image 
        if _l1_error_dir is not None and iteration in _l1_error_iters:
            with torch.no_grad():
                err = (pbr_rgb - gt_image).abs()          # [3, H, W]
                # Normalize to [0,1] for a readable grayscale-ish map (per-channel max).
                err_norm = err / err.max().clamp_min(1e-8)
                _err_path = os.path.join(_l1_error_dir, f"iter{iteration:06d}.png")
                torchvision.utils.save_image(err_norm, _err_path)
                print(f"[L1] Saved per-pixel L1 error image at iter {iteration} -> {_err_path}")
                # Also save the rendered RGB image at this iteration so the error map can
                # be inspected against what was actually rendered (e.g. to see whether a
                # densification spike comes from misplaced/oversized new gaussians).
                _rgb_path = os.path.join(_l1_error_dir, f"iter{iteration:06d}_render.png")
                torchvision.utils.save_image(pbr_rgb.clamp(0.0, 1.0), _rgb_path)
                print(f"[L1] Saved rendered RGB image at iter {iteration} -> {_rgb_path}")
        iter_end.record()

        if iteration % 500 == 0 and tb_writer is not None:
            with torch.no_grad():
                log_image = image.squeeze() if image.dim() > 3 else image
                log_gt = gt_image.squeeze() if gt_image.dim() > 3 else gt_image
                
                tb_writer.add_images("train/render", log_image[None], global_step=iteration)
                tb_writer.add_images("train/gt", log_gt[None], global_step=iteration)
                if "rend_alpha" in render_pkg:
                    log_alpha = render_pkg["rend_alpha"].squeeze() if render_pkg["rend_alpha"].dim() > 3 else render_pkg["rend_alpha"]
                    tb_writer.add_images("alpha", log_alpha[None], global_step=iteration)
                # Log mask_total alongside alpha for comparison
                log_mask_total = mask_total.detach()
                if log_mask_total.dim() == 2:
                    log_mask_total = log_mask_total.unsqueeze(0)  # [1, H, W]
                tb_writer.add_images("mask_total", log_mask_total[None], global_step=iteration)
                # Log both the rendered and the depth-derived surface normals.
                log_normals_to_tb(tb_writer, render_pkg, global_step=iteration)

                # ---- Normal error vs GT (masked), SV-rendered + Marigold baseline ----
                # Each tag holds BOTH curves: the SV-rendered error (time-varying) and the
                # constant Marigold (pretrained) error against the same GT. Both are
                # evaluated on the SAME foreground mask so the Marigold line is a fair,
                # constant baseline.
                eval_err = {}
                valid_eval = mask_visib_for_gt * (1.0 - mask_diff_for_gt)
                mask_eval = (valid_eval.squeeze() > 0.5)  # [H, W] bool
                _has_eval = mask_eval.any()

                # --- Normal angular error vs GT (MEAN; separate tags for SV & Marigold) ---
                if gt_normal_for_eval is not None and _has_eval:
                    n_mean, _, _ = compute_normal_angular_error_deg(
                        rend_normal, gt_normal_for_eval, mask_eval)
                    tb_writer.add_scalar('eval/sv_normal_err_deg_vs_gt', n_mean, iteration)
                    # Constant Marigold (pretrained) baseline against the same GT.
                    if marigold_normal_for_eval is not None:
                        m_mean, _, _ = compute_normal_angular_error_deg(
                            marigold_normal_for_eval, gt_normal_for_eval, mask_eval)
                        tb_writer.add_scalar('eval/marigold_normal_err_deg_vs_gt', m_mean, iteration)
                    eval_err['normal_sv'] = n_mean
                    eval_err['normal_marigold'] = (m_mean if marigold_normal_for_eval is not None else float('nan'))
                elif gt_normal_for_eval is not None:
                    tb_writer.add_scalar('eval/sv_normal_err_deg_vs_gt', float('nan'), iteration)
                if "albedo_map" in render_pkg:
                    log_albedo = render_pkg["albedo_map"].squeeze() if render_pkg["albedo_map"].dim() > 3 else render_pkg["albedo_map"]
                    tb_writer.add_images("diffuse", log_albedo[None], global_step=iteration)
                if "specular_map" in render_pkg and gaussians.use_specular:
                    log_specular = render_pkg["specular_map"].squeeze() if render_pkg["specular_map"].dim() > 3 else render_pkg["specular_map"]
                    tb_writer.add_images("specular", log_specular[None], global_step=iteration)
                if "roughness_map" in render_pkg:
                    log_roughness = render_pkg["roughness_map"].squeeze() if render_pkg["roughness_map"].dim() > 3 else render_pkg["roughness_map"]
                    tb_writer.add_images("roughness", log_roughness[None], global_step=iteration)
                if "c_far_map" in render_pkg and gaussians.use_specular:
                    log_c_far = render_pkg["c_far_map"].squeeze() if render_pkg["c_far_map"].dim() > 3 else render_pkg["c_far_map"]
                    tb_writer.add_images("c_far", log_c_far[None], global_step=iteration)
                if "c_near_map" in render_pkg and gaussians.use_specular and gaussians.use_probes:
                    log_c_near = render_pkg["c_near_map"].squeeze() if render_pkg["c_near_map"].dim() > 3 else render_pkg["c_near_map"]
                    current_cam_for_viz =  multi_obj_cam
                    probes_to_viz = gaussians.positions
                    image_with_probes = draw_probes_on_image(log_c_near, current_cam_for_viz, probes_to_viz)
                    tb_writer.add_images("c_near_with_probes", image_with_probes[None], global_step=iteration)
                if "surf_depth" in render_pkg:
                    depth = render_pkg["surf_depth"]
                    depth = depth.squeeze() if depth.dim() > 2 else depth
                    depth_norm = depth.max()
                    depth = depth / depth_norm
                    # Add channel dimension for grayscale image: [H, W] -> [1, H, W]
                    if depth.dim() == 2:
                        depth = depth[None]
                    tb_writer.add_images("depth", depth[None], global_step=iteration)

                # Visualize pretrain normal vs rendered normal difference
                if args.use_pretrain_normal and mask_for_normal is not None and angular_error_pretrain is not None and pretrain_normal is not None:
                    diff_map = torch.zeros_like(rend_normal[0])  # [H, W]
                    diff_map[mask_for_normal] = angular_error_pretrain  # Fill in errors (radians)
                    max_err = diff_map.max()
                    diff_vis = (diff_map / max_err if max_err > 0 else diff_map).unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
                    tb_writer.add_images("pretrain_normal_error", diff_vis, iteration)
                    normal_vis_mask = mask_for_normal[None, ...].float()
                    pred_vis = (rend_normal * 0.5 + 0.5).clamp(0, 1) * normal_vis_mask
                    gt_vis = ((pretrain_normal * pretrain_normal_flip[:, None, None]) * 0.5 + 0.5).clamp(0, 1) * normal_vis_mask
                    tb_writer.add_images("pretrain_normal/pred", pred_vis[None], global_step=iteration)
                    tb_writer.add_images("pretrain_normal/gt", gt_vis[None], global_step=iteration)


                    
                if hasattr(gaussians, "map") and gaussians.map.numel() > 0:
                    # map is [1, 6, H, W, 3] - visualize cubemap faces correctly
                    # Apply tone mapping for visualization (Reinhard-like)
                    cubemap = gaussians.map[0]  # [6, H, W, 3]
                    # Tone map: simple Reinhard compression for HDR visualization
                    cubemap_vis = cubemap / (1.0 + cubemap.abs())
                    # Permute to [6, 3, H, W] for grid visualization
                    cubemap_vis = cubemap_vis.permute(0, 3, 1, 2).clamp(0, 1)
                    grid = torchvision.utils.make_grid(cubemap_vis, nrow=3, padding=2, pad_value=0.3)
                    tb_writer.add_image("cubemap_tonemapped", grid, global_step=iteration)


        with torch.no_grad():
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            ema_dist_for_log = 0.4 * dist_loss.item() + 0.6 * ema_dist_for_log
            ema_normal_for_log = 0.4 * normal_loss.item() + 0.6 * ema_normal_for_log



            if iteration % 10 == 0:
                loss_dict = {
                    "Loss": f"{ema_loss_for_log:.{5}f}",
                    "normal": f"{ema_normal_for_log:.{5}f}",
                    "Points": f"{len(gaussians.get_xyz)}"
                }
                progress_bar.set_postfix(loss_dict)

                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            if tb_writer is not None:
                # --- evo-based per-camera APE vs the GT poses (periodic) ---
                # Computes per-camera APE against the ACTUAL GT poses 
                if (args.pose_optimization and args.multi_instance
                        and args.pose_ape_log_interval > 0
                        and (iteration % args.pose_ape_log_interval == 0 or iteration ==1)):
                    pose_cams = [c for c in viewpoint_stack_static if c.optimize_pose]
                    gt_transforms_path = os.path.join(args.source_path, "transforms.json")
                    if pose_cams and os.path.exists(gt_transforms_path):
                        # Write current estimated poses in the exact saved format.
                        import uuid as _uuid
                        tmp_dir = os.path.join(args.model_path, "ape_tmp")
                        os.makedirs(tmp_dir, exist_ok=True)
                        tmp_est = os.path.join(tmp_dir, f"est_{_uuid.uuid4().hex}.json")
                        scene.save_transforms_json(pose_cams, tmp_est)
                        ape = compute_ape_from_transforms(gt_transforms_path, tmp_est)
                        os.remove(tmp_est)

                        # Per-camera translation + rotation APE (evo).
                        cam_by_key = {getattr(c, 'image_name', c.uid): c
                                      for c in pose_cams}
                        for key, t_err, r_err in zip(
                                ape['sort_keys'], ape['translation'], ape['rotation_deg']):
                            cam = cam_by_key.get(key)
                            if cam is None:
                                continue
                            tb_writer.add_scalar(
                                f'pose_evo/evo_ape_trans_cam_{cam.uid}', t_err, iteration)
                            tb_writer.add_scalar(
                                f'pose_evo/evo_ape_rot_deg_cam_{cam.uid}', r_err, iteration)
                        tb_writer.add_scalar('pose_mean/evo_ape_trans_mean', ape['translation_mean'], iteration)
                        tb_writer.add_scalar('pose_mean/evo_ape_rot_deg_mean', ape['rotation_mean_deg'], iteration)
                        print(f"[EVO APE] iter {iteration}: "
                              f"trans mean={ape['translation_mean']:.4f} m "
                              f"median={ape['translation_median']:.4f} m | "
                              f"rot mean={ape['rotation_mean_deg']:.4f} deg "
                              f"median={ape['rotation_median_deg']:.4f} deg")
                # Log per-instance screen radii statistics
                if args.multi_instance and iteration % 100 == 0:
                    
                    for i in range(n_instances):
                        start_idx = i * n_orig_gaussians
                        end_idx = (i + 1) * n_orig_gaussians
                        
                        instance_radii = radii_multi_instance[start_idx:end_idx]
                        instance_vis = visibility_filter_multi_instance[start_idx:end_idx]
                        
                        # Get visible radii only and convert to float
                        vis_radii = instance_radii[instance_vis].float()
                        
                        if vis_radii.numel() > 0:
                            # Log statistics
                            tb_writer.add_scalar(f'radii/mean_instance_{i}', vis_radii.mean().item(), iteration)

                avg_grad = (gaussians.xyz_gradient_accum / gaussians.denom.clamp(min=1)).mean()
                tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
                tb_writer.add_scalar('train_loss_patches/alpha_loss', alpha_loss.item(), iteration)
                tb_writer.add_scalar('train_loss_patches/total_loss', total_loss.item(), iteration)
                tb_writer.add_scalar('train_loss_patches/psnr', psnr(pbr_rgb, gt_image).mean().item(), iteration)
                tb_writer.add_scalar('train_loss_patches/dist_loss', ema_dist_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/normal_loss', ema_normal_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/n_gaussians', len(gaussians.get_xyz), iteration)
                tb_writer.add_scalar('train_loss_patches/xyz_gradient_accum',avg_grad,iteration)
                tb_writer.add_scalar('train_loss_patches/iter_time', iter_start.elapsed_time(iter_end), iteration)

                tb_writer.add_scalar('train_loss_patches/instance_mask_loss', ins_loss.item() if isinstance(ins_loss, torch.Tensor) else ins_loss, iteration)
                tb_writer.add_scalar('train_loss_patches/instance_mask_loss_weighted', ins_loss_weighted.item() if isinstance(ins_loss_weighted, torch.Tensor) else ins_loss_weighted, iteration)
                tb_writer.add_scalar('train_loss_patches/pretrain_normal_loss', pretrain_normal_loss.item() if isinstance(pretrain_normal_loss, torch.Tensor) else pretrain_normal_loss, iteration)
                if args.use_pretrain_normal and angular_error_pretrain is not None and pretrain_normal is not None:
                    tb_writer.add_scalar('train_loss_patches/pretrain_normal_angular_error_deg', angular_error_pretrain.mean().item() * (180.0 / np.pi), iteration)

                
                # Log specular component stats when active
                if gaussians.use_specular:
                    tb_writer.add_scalar('specular/mean_albedo', render_pkg['albedo_map'].mean().item(), iteration)
                    if render_pkg.get('specular_map') is not None:
                        tb_writer.add_scalar('specular/mean_intensity', render_pkg['specular_map'].mean().item(), iteration)
                    tb_writer.add_scalar('specular/mean_roughness', render_pkg['roughness_map'].mean().item(), iteration)
                    
                # Log probe statistics
                if gaussians.use_probes and hasattr(gaussians, 'positions'):
                    tb_writer.add_scalar('probes/n_probes', gaussians.positions.shape[0], iteration)
                    if hasattr(gaussians, '_kappa_levels'):
                        tb_writer.add_scalar('probes/mean_kappa', gaussians._kappa_levels.mean().item(), iteration)
                
                dump_images = eval_lpips = iteration == args.iterations
            
            if iteration == args.iterations:
                end = time.time()
            training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render_fun, (pipe, bg),
                            eval_lpips=eval_lpips, dump_images=dump_images)


            # ---- Training-progress frame (--render) -------------------------
            # Every `render_interval` iterations (and at the final iteration) record a
            # full-scene RGB frame: ALL instances, so the video shows the true
            # reconstruction as it converges. Uses `bg` (the actual training background
            # color) so the scene matches what was optimised. Runs only when --render
            # was set.
            if args.render and iteration in render_iters:
                _frame_path = None
                try:
                    with torch.no_grad():
                        _rend_copy, _ = gaussians.create_transformed_gaussians(
                            viewpoint_stack_static, args, iteration)   # ALL instances
                        _rend_pkg = render_fun(
                            multi_obj_cam, _rend_copy, pipe, bg, iteration,
                            dump_images=False, is_train=False, iteration=iteration,
                            canonical_illumination_model=gaussians)
                        _rend_img = _rend_pkg["render"] * _rend_pkg["rend_alpha"] \
                            + bg[:, None, None] * (1.0 - _rend_pkg["rend_alpha"])
                        _frame_path = _save_training_frame(
                            _rend_img, _render_frame_counter,
                            iteration_tag=f"iter {iteration}")
                    if _frame_path is not None:
                        _render_frame_counter += 1
                except Exception as _e:
                    print(f"[WARN] --render frame failed at iter {iteration}: {_e}")
                torch.cuda.empty_cache()

            if (iteration in saving_iterations):
 
  
           
                with torch.no_grad():
                    eval_copy = gaussians.create_transformed_gaussians(
                        viewpoint_stack_static, args, iteration)   # ALL instances
                    eval_render_pkg = render_fun(
                        multi_obj_cam, eval_copy, pipe, bg, iteration,
                        dump_images=False, is_train=False, iteration=iteration,
                        canonical_illumination_model=gaussians)
 

         
                mask_visib_all = torch.max(masks_visib_batched.detach(), dim=0).values
                mask_total_all = torch.max(masks_batched.detach(), dim=0).values
                mask_diff_all = mask_total_all - mask_visib_all      # occluded by bin, etc.

                valid_eval = mask_visib_all * (1.0 - mask_diff_all)

                mask_eval_save = (valid_eval.squeeze() > 0.5)  # [H, W] bool
                sv_n_mean = sv_n_med = sv_n_std = float('nan')
                mari_n_mean = float('nan')


                sv_psnr_objmask = float('nan')
                sv_psnr_union = float('nan')
                sv_psnr_vis = float('nan')
                sv_psnr_nomask = float('nan')
                if "render" in eval_render_pkg and eval_render_pkg["render"] is not None:
                    _pred_tm = torch.pow(
                        eval_render_pkg["render"].float().detach().clamp(0.0, 1.0), 1.0 / 2.2)   # [3, H, W]
                    _gt_tm = torch.pow(gt_image_static.float().detach().clamp(0.0, 1.0), 1.0 / 2.2)
                    # align GT to render dims/batch if needed (both should be [3, H, W])
                    if _gt_tm.ndim != _pred_tm.ndim:
                        _gt_tm = _gt_tm.unsqueeze(0) if _gt_tm.ndim == 3 else _gt_tm.squeeze(0)
                    if _pred_tm.ndim == 4:
                        _pred_tm = _pred_tm[0]          # drop batch
                        _gt_tm = _gt_tm[0]
                    _pred_hw = _pred_tm.permute(1, 2, 0)          # [H, W, 3]
                    _gt_hw = _gt_tm.permute(1, 2, 0)

                    def _masked_psnr_3d(_m):
                        """_m: [H,W] bool -> masked tone-mapped PSNR (SfD convention)."""
                        if not _m.any():
                            return float('nan')
                        _pf = _pred_hw[_m]
                        _gf = _gt_hw[_m]
                        if _pf.numel() == 0:
                            return float('nan')
                        _mse = F.mse_loss(_pf.reshape(-1, 3), _gf.reshape(-1, 3)).cpu().item()
                        return -10.0 * np.log(_mse + 1e-8) / np.log(10.0)

                    # V1: full silhouette union == SfD object_mask (rgb_psnr_obj_mask.txt).
                    _mask_obj = (mask_total_all.detach().squeeze() > 0.5)
                    sv_psnr_objmask = _masked_psnr_3d(_mask_obj)

                    # V2: silhouette union ∩ rendered-alpha>0.5 == SfD object_mask&network_mask.
                    if "rend_alpha" in eval_render_pkg and eval_render_pkg["rend_alpha"] is not None:
                        _alpha_hw = eval_render_pkg["rend_alpha"].float().detach()
                        _alpha_hw = _alpha_hw.squeeze(0) if _alpha_hw.ndim == 3 else _alpha_hw
                        _mask_union = (_mask_obj & (_alpha_hw > 0.5))
                        sv_psnr_union = _masked_psnr_3d(_mask_union)

                    # V3: visible foreground minus bin-occlusion (existing training-eval mask).
                    sv_psnr_vis = _masked_psnr_3d(mask_eval_save)

                    # V4: full image, nothing masked (diagnostic unmasked basis).
                    _mask_all = torch.ones(_gt_hw.shape[0], _gt_hw.shape[1],
                                           dtype=torch.bool, device=_gt_hw.device)
                    sv_psnr_nomask = _masked_psnr_3d(_mask_all)

                if mask_eval_save.any():
                    if gt_normal_for_eval is not None:
                        sv_n_mean, sv_n_med, sv_n_std = compute_normal_angular_error_deg(
                            eval_render_pkg["rend_normal"], gt_normal_for_eval, mask_eval_save)
                    if gt_normal_for_eval is not None and marigold_normal_for_eval is not None:
                        mari_n_mean, _, _ = compute_normal_angular_error_deg(
                            marigold_normal_for_eval, gt_normal_for_eval, mask_eval_save)

                # Write into the --name subfolder (scene.model_path) rather than the
                # shared base args.model_path, so runs with different --name under the
                # same -m base don't overwrite each other's eval_stats.txt. (scene.model_path
                # already has the --name appended, exactly as the saved_renders block below.)
                eval_stats_path = os.path.join(scene.model_path, "eval_stats.txt")
                os.makedirs(scene.model_path, exist_ok=True)
                _header = ("iter\tsv_psnr_objmask\tsv_psnr_union\tsv_psnr_vis\tsv_psnr_nomask\t"
                           "sv_normal_mean_deg\tsv_normal_median_deg\tsv_normal_std_deg\t"
                           "marigold_normal_mean_deg")
                if not os.path.exists(eval_stats_path):
                    with open(eval_stats_path, "w") as f:
                        f.write(_header + "\n")
                with open(eval_stats_path, "a") as f:
                    f.write(f"{iteration}\t{sv_psnr_objmask:.3f}\t{sv_psnr_union:.3f}\t{sv_psnr_vis:.3f}\t{sv_psnr_nomask:.3f}\t"
                            f"{sv_n_mean:.3f}\t{sv_n_med:.3f}\t{sv_n_std:.3f}\t"
                            f"{mari_n_mean:.3f}\n")
                print(f"[EvalStats] iter {iteration}: PSNR objmask {sv_psnr_objmask:.3f} dB, "
                      f"union {sv_psnr_union:.3f} dB, visible {sv_psnr_vis:.3f} dB, "
                      f"nomask {sv_psnr_nomask:.3f} dB; "
                      f"SV normal mean {sv_n_mean:.3f} deg "
                      f"(Marigold {mari_n_mean:.3f}) -> {eval_stats_path}")

                # ---- Save rendered images (white bg, normal, normal-flipped, depth, albedo) ----
                # Writes the current training render to disk once per saving iteration so the
                # geometry/lighting can be inspected without TensorBoard. The normal map is
                # also saved with the per-axis sign flip applied so it visually matches the
                # Marigold pretrained normal (see pretrain_normal_flip_x/y/z).
                try:
                    import torchvision as _tv
                    # Use scene.model_path (==<output_base>/<name>, name-appended in
                    # prepare_output_and_logger on the *dataset* object) rather than the
                    # global args.model_path, which does NOT get the --name sub-folder
                    # appended. Otherwise saved_renders lands in the shared base folder
                    # and gets overwritten across different --name runs.
                    render_dir = os.path.join(scene.model_path, "saved_renders")
                    os.makedirs(render_dir, exist_ok=True)

                    # Use the full-scene (all gaussians, all instances) render so the saved
                    # normal / depth / rgb images reflect the complete trained scene rather
                    # than the saving iteration's randomly-dropout-subsampled render.
                    _render = eval_render_pkg.get("render")
                    _alpha = eval_render_pkg.get("rend_alpha")

                    @torch.no_grad()
                    def _save_map(t, name, normalize_t=False):
                        if t is None:
                            return
                        t = t.float().detach().cpu()
                        if t.ndim == 2:
                            t = t[None]
                        if normalize_t:
                            # Per-image dynamic range stretch (only for e.g. depth)
                            vmin, vmax = t.min(), t.max()
                            if (vmax - vmin) > 1e-8:
                                t = (t - vmin) / (vmax - vmin)
                        # For RGB maps we clamp (NOT min/max-stretch) so the white
                        # background stays exactly 1.0 / pure white.
                        t = t.clamp(0.0, 1.0)
                        _tv.utils.save_image(t, os.path.join(render_dir, f"iter{iteration}_{name}.png"))

                    # 1) White-background render: raw rgb * alpha + white * (1 - alpha).
                    if _render is not None and _alpha is not None:
                        _white = torch.ones(3, 1, 1, device=_render.device, dtype=_render.dtype)
                        _white_rgb = _render * _alpha + _white * (1.0 - _alpha)
                        _save_map(_white_rgb, "white")

                    # 2) Rendered normal [-1,1] -> [0,1], background composited to white
                    #    (raw normal = 1.0 -> encodes to 1.0) via alpha, like the RGB maps.
                    _rd_norm = eval_render_pkg.get("rend_normal")
                    if _rd_norm is not None and _alpha is not None:
                        _norm_bg = _rd_norm * _alpha + 1.0 * (1.0 - _alpha)   # bg -> white
                        _save_map((_norm_bg * 0.5 + 0.5), "normal")

                    # 3) Normal with the pretrain-normal (Marigold) per-axis flip applied,
                    #    same white alpha-composited background.
                    _flip_t = torch.tensor(
                        [args.pretrain_normal_flip_x, args.pretrain_normal_flip_y,
                         args.pretrain_normal_flip_z],
                        device=_rd_norm.device, dtype=_rd_norm.dtype) if _rd_norm is not None else None
                    if _rd_norm is not None and _flip_t is not None and _alpha is not None:
                        _mari_norm = _rd_norm * _flip_t[:, None, None] * _alpha + 1.0 * (1.0 - _alpha)
                        _save_map((_mari_norm * 0.5 + 0.5), "normal_marigold")

                    # 4) Rendered surface depth as a Marigold-style TURBO heatmap
                    #    (same normalization + cv2.applyColorMap as Marigold's depth
                    #    visualization) composited over a white background via alpha.
                    _depth = eval_render_pkg.get("surf_depth")
                    if _depth is not None and _alpha is not None:
                        _d = _depth.float().detach().cpu()
                        _d = _d.squeeze(0) if _d.ndim == 3 else _d          # [H, W]
                        _a = _alpha.float().detach().cpu()
                        _a = _a.squeeze(0) if _a.ndim == 3 else _a          # [H, W]
                        _a_np = _a.numpy()
                        # Normalize over the foreground (alpha>0.5) depth range, as Marigold
                        # normalizes its depth map before applying the colormap.
                        _fg = _d[_a > 0.5]
                        if _fg.numel() > 0:
                            _dmin, _dmax = _fg.min().item(), _fg.max().item()
                        else:
                            _dmin, _dmax = _d.min().item(), _d.max().item()
                        if _dmax > _dmin:
                            _dn = (_d - _dmin) / (_dmax - _dmin)
                        else:
                            _dn = torch.zeros_like(_d)
                        _u8 = (_dn.clamp(0.0, 1.0) * 255).round().to(torch.uint8).numpy()   # [H, W]
                        import cv2 as _cv2
                        _heat = _cv2.applyColorMap(_u8, _cv2.COLORMAP_TURBO)                # [H, W, 3] BGR
                        _heat_bg = (_heat.astype(np.float32) * _a_np[..., None]
                                    + 255.0 * (1.0 - _a_np[..., None]))                     # white bg
                        _cv2.imwrite(os.path.join(render_dir, f"iter{iteration}_depth.png"),
                                     np.clip(_heat_bg, 0, 255).astype(np.uint8))

                    # 5) Rendered albedo, white background composited via alpha.
                    _albedo = eval_render_pkg.get("albedo_map")
                    if _albedo is not None and _alpha is not None:
                        _albedo_bg = _albedo * _alpha + 1.0 * (1.0 - _alpha)
                        _save_map(_albedo_bg, "albedo")
                except Exception as _e:
                    print(f"[WARN] Failed to save renders at iter {iteration}: {_e}")

                print("\n[ITER {}] Saving Gaussians".format(iteration))
                if args.multi_instance:  # if multi instance training, pass the copied gaussians as well as the multi instance  visibility filter
                    scene.save(iteration,args, render_fun, pipe, viewpoint_stack_static,copied_gaussians,visibility_filter_multi_instance)



            if iteration in saving_iterations:
                try:
                    del eval_copy, eval_render_pkg
                except NameError:
                    pass
                torch.cuda.empty_cache()
                

            if iteration < opt.densify_until_iter:
                visibility_filter_bool= visibility_filter>0
                gaussians.max_radii2D[visibility_filter_bool] = torch.max(gaussians.max_radii2D[visibility_filter_bool], radii[visibility_filter_bool]) 
                if args.multi_instance:
                    gaussians.xyz_gradient_accum[visibility_filter > 0] += viewspace_mag[visibility_filter > 0, None]
                    gaussians.denom[visibility_filter > 0] += visibility_filter[visibility_filter > 0, None]                    

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:                                                   
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, opt.opacity_cull, scene.cameras_extent, size_threshold,args.max_num_gaussians) 
                    if gaussians.color_representation == 'voronoi':
                        gaussians.update_sites_mask()
                        gaussians.compute_top_idx()
                
                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter) or iteration ==1000:            
                    gaussians.reset_opacity()


            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none = True)

            # --- Pose optimizer step ---
                if pose_optimizer is not None and iteration >= opt.pose_optimize_from_iter:
                    pose_optimizer.step()
                    pose_optimizer.zero_grad(set_to_none=True)



            torch.cuda.empty_cache()

            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")
                
            
        with torch.no_grad():        
            if network_gui.conn == None:
                network_gui.try_connect(dataset.render_items)
            while network_gui.conn != None:
                try:
                    net_image_bytes = None
                    custom_cam, do_training, keep_alive, scaling_modifer, render_mode = network_gui.receive()
                    if custom_cam != None:
                        render_pkg = render_df(custom_cam, gaussians, pipe, bg, scaling_modifer)   
                        net_image = render_net_image(render_pkg, dataset.render_items, render_mode, custom_cam)
                        net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                    metrics_dict = {
                        "#": gaussians.get_opacity.shape[0],
                        "loss": ema_loss_for_log
                        # Add more metrics as needed
                    }
                    # Send the data
                    network_gui.send(net_image_bytes, dataset.source_path, metrics_dict)
                    if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                        break
                except Exception as e:
                    # raise e
                    network_gui.conn = None

    # Close the dense per-iteration L1 CSV (opened above the loop) once training
    # finishes or the loop breaks at `iteration == 7001`.
    if _l1_csv is not None:
        _l1_csv.close()
        _l1_csv = None

    # ---- Assemble the training-progress video (--render) ----
    # Runs once after the whole training loop. Frames were recorded every
    # `render_interval` iterations (frame_000000 = GT) and are reassembled here
    # into the requested format (mp4 default, gif, or png = keep frames only).
    # The color-convention bug (RGB frames written to cv2.VideoWriter, which
    # expects BGR, swapping red/blue & blue/yellow in the MP4) is fixed inside
    # utils/render_progress_video.assemble_training_video.
    if args.render and _render_frame_counter > 1:
        try:
            out, _nframes = assemble_training_video(
                render_dir, fmt=args.render_format, fps=args.render_fps)
            if out is None:
                print("[--render] No video was assembled (no usable frames).")
        except Exception as e:
            print(f"[--render] Video assembly error: {e}")

    train_time = end - start
    write(f"train_time, {train_time}")
    

def prepare_output_and_logger(args):    
    if not args.model_path:
        if args.name:
            args.model_path = os.path.join("/scratch/sfu/2d-gaussian-splatting/output", args.name)
        elif os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
            args.model_path = os.path.join("/scratch/sfu/2d-gaussian-splatting/output", unique_str[0:10])
        else:
            unique_str = str(uuid.uuid4())
            args.model_path = os.path.join("/scratch/sfu/2d-gaussian-splatting/output", unique_str[0:10])
    else:
        if args.name:
            args.model_path = os.path.join(args.model_path, args.name)
        
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer


@torch.no_grad()
def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, 
                    renderArgs, dump_images=False, eval_lpips=False):
  
    os.makedirs(os.path.join(args.model_path, 'render_test'), exist_ok=True)
    os.makedirs(os.path.join(args.model_path, 'render_train'), exist_ok=True)
    os.makedirs(os.path.join(args.model_path, 'gt_test'), exist_ok=True)

    # Report test and samples of training set
    if iteration in testing_iterations or args.eval_only:
        
        bg = renderArgs[1]
        
        scene.gaussians.eval()
        
        if scene.gaussians.color_representation == 'voronoi':
                to_zero = 0 if scene.gaussians._mask is None else (scene.gaussians._mask == 0).sum() / scene.gaussians._mask.numel()
        else:
            to_zero = 0
        torch.cuda.empty_cache()
        test_cameras = sorted(scene.getTestCameras(), key=lambda x: x.colmap_id)
        train_cameras = sorted(scene.getTrainCameras(), key=lambda x: x.colmap_id)
        validation_configs = [{'name': 'test', 'cameras' : test_cameras}, 
                              {'name': 'train', 'cameras' : train_cameras}]
        
        
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        for config in validation_configs:
            
            if config['name'] == 'train':
                continue

            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                ssim_test = 0.0
                lpips_test = 0.0
                fps_list = []
                dump_images = config['name'] == 'test' and iteration == 30_000
                for idx, viewpoint in enumerate(config['cameras']):
                    viewpoint.refresh_from_opt_pose()  # sync world_view_transform / rays_d with R_opt / T_opt
                    torch.cuda.synchronize()
                    start.record()
                    render_pkg = renderFunc(viewpoint, scene.gaussians, *renderArgs, dump_images=dump_images, config_name=config['name'], idx=idx)
                    image = torch.clamp(render_pkg["render"], 0.0, 1.0).to("cuda")
                    image = (image * render_pkg["rend_alpha"] + (1-render_pkg["rend_alpha"]) * bg[:, None, None]).clamp(0., 1.)
                    end.record()
                    torch.cuda.synchronize()
                    elapsed_ms = start.elapsed_time(end)  
                    fps = 1000 / elapsed_ms
                    fps_list.append(fps)
                    
                    rend_normal  = render_pkg['rend_normal']

                    if tb_writer and (idx < 5):
                        from utils.general_utils import colormap
                        depth = render_pkg["surf_depth"]
                        norm = depth.max()
                        depth = depth / norm
                        depth = colormap(depth.cpu().numpy()[0], cmap='turbo')
                        tb_writer.add_images(config['name'] + "_view_{}/depth".format(viewpoint.image_name), depth[None], global_step=iteration)
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)

                        try:
                            rend_alpha = render_pkg['rend_alpha']
                            rend_normal = render_pkg["rend_normal"] * 0.5 + 0.5
                            surf_normal = render_pkg["surf_normal"] * 0.5 + 0.5
                            tb_writer.add_images(config['name'] + "_view_{}/rend_normal".format(viewpoint.image_name), rend_normal[None], global_step=iteration)
                            tb_writer.add_images(config['name'] + "_view_{}/surf_normal".format(viewpoint.image_name), surf_normal[None], global_step=iteration)
                            tb_writer.add_images(config['name'] + "_view_{}/rend_alpha".format(viewpoint.image_name), rend_alpha[None], global_step=iteration)

                            rend_dist = render_pkg["rend_dist"]
                            rend_dist = colormap(rend_dist.cpu().numpy()[0])
                            tb_writer.add_images(config['name'] + "_view_{}/rend_dist".format(viewpoint.image_name), rend_dist[None], global_step=iteration)
                        except:
                            pass

                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if gt_image.shape[0] == 4:
                        gt_image = gt_image[:3,...] * gt_image[3:,...] + (1-gt_image[3:,...]) * bg[:, None, None]
                        
                    if dump_images:
                        torchvision.utils.save_image(gt_image, f"{args.model_path}/gt_test/{idx}.png")
                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                    ssim_test += ssim(image, gt_image).mean().double()
                    if eval_lpips:
                        #lpips expects inputs in [-1, 1] but previous baselines did not do that, so we kept it like this for fair comparison
                        lpips_test += lpips(image, gt_image, net_type='vgg').mean().double()
                psnr_test /= len(config['cameras'])
                ssim_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])  
                fps_test = np.mean(fps_list[2:])
                if eval_lpips:
                    lpips_test /= len(config['cameras'])
                #if config['name'] == 'test':
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                write(f'ITER={iteration},{config["name"]},{psnr_test},{ssim_test},{lpips_test},{scene.gaussians._xyz.shape[0]},{fps_test}')
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)

        torch.cuda.empty_cache()
        scene.gaussians.train()


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument('--eval_only', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[1,1000,7_000, 30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[7000, 30000])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    parser.add_argument("--seed", type=int, default=0,
                        help="RNG seed for reproducible runs (seeds Python `random`, "
                             "NumPy, torch CPU+CUDA). Determines the pose noise applied in "
                             "Camera.__init__. Default 0 preserves prior behaviour; "
                             "pass -1 to disable seeding (nondeterministic).")
    parser.add_argument("--load_path", type=str, default = None)        
    parser.add_argument('--map_res', type=int, default=256) 
    parser.add_argument('--num_sites', type=int, default=2048)
    parser.add_argument('--num_probes', type=int, default=128)
    parser.add_argument('--warmup_iters_envmap', type=int, default=1000)
    parser.add_argument('--warmup_iters_probes', type=int, default=1000)
    parser.add_argument("--rand_bg", action="store_true", default=False)
    parser.add_argument('--log_l1_every_iteration', action='store_true', default=False,
                        help="Append the raw photometric L1 loss to "
                             "'<model_path>/l1_loss.csv' (columns: iteration,l1_loss) "
                             "for EVERY training iteration, regardless of how often "
                             "the scalar is logged to tensorboard. Produces a dense "
                             "per-iteration L1 series for variation analysis "
                             "without any over-iteration averaging/smoothing.")
    parser.add_argument('--log_l1', nargs='+', type=int, default=None,
                        help="Space-separated list of iteration numbers at which to dump "
                             "the per-pixel L1 error image |render - gt| into the --name "
                             "subfolder under <model_path>/l1_error/iter%06d.png. "
                             "Example: --log_l1 500 501 saves the error maps of those two "
                             "iterations. Useful for debugging loss spikes at specific "
                             "densification steps.")
    parser.add_argument("--save_verbose", action="store_true", default=False,
                        help="Save the envmap + light-probe .pt sidecar along with "
                             "each saved iteration's point_cloud.ply, so external "
                             "scripts (e.g. eigenes/render_gaussians_with_envmap.py) "
                             "can re-load the illumination. Off by default because the "
                             ".pt files consume significant disk space.")
    
    # -- Training-progress visualization -------------------------------------
    # When --render is set, a full-scene RGB frame is saved every
    # --render_interval iterations (frame 000000 = the GT supervision image) into
    # <model_path>/render_progress/frame_*.png and, at the very end of training,
    # assembled into a video (see --render_format / --render_fps). This lets you
    # watch the reconstruction evolve from iteration 0 to the end without needing
    # TensorBoard. Frames are small (--render_max_width) to keep the video fast to
    # encode and cheap on disk; the *.png frames are kept so you can re-encode at
    # any fps/codec afterwards without re-training.
    parser.add_argument("--render", action="store_true", default=False,
                        help="Record a training-progress visualization (GT frame + "
                             "full-scene render every --render_interval iters) and "
                             "assemble it into a video at the end of training.")
    parser.add_argument("--render_interval", type=int, default=200,
                        help="Iterations between recorded training-progress frames "
                             "(only used when --render). Default 200 -> a ~30k run "
                             "produces ~150 frames.")
    parser.add_argument("--render_format", type=str, default="mp4",
                        choices=["mp4", "gif", "png"],
                        help="Output format for the --render visualization. 'mp4' "
                             "(default) via the local ffmpeg binary; 'gif' via imageio; "
                             "'png' only writes the frames and skips the video assembly.")
    parser.add_argument("--render_fps", type=int, default=20,
                        help="Playback frame rate for the assembled --render video.")
    parser.add_argument("--render_max_width", type=int, default=512,
                        help="Maximum width (px) of each recorded frame; height follows "
                             "aspect ratio. Keeps the video small and encoding fast.")

    args = parser.parse_args(sys.argv[1:])
    
    
    path = args.model_path
    

    
    args.test_iterations = [1000*i for i in range(1, 31)]

    print("Optimizing " + args.model_path)

    # Seed all RNGs (Python `random`, NumPy, torch CPU + CUDA) so pose-noise
    # (`--pose_noise_rot_deg` / `--pose_noise_trans_cm`) and any other stochastic
    # init in `training()` is reproducible across runs sharing the same `--seed`.
    # Default 0 preserves prior behaviour. Pass `--seed -1` for nondeterministic runs.
    safe_state(args.quiet, seed=args.seed)
    if args.seed is not None and args.seed >= 0:
        print(f"[Seeding] RNGs seeded with --seed={args.seed} (reproducible run)")

    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint)

    print("\nTraining complete.")
