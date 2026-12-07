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
import torch.nn.functional as F
from torch.autograd import Variable
from math import exp

import numpy as np


def l1_loss(network_output, gt):
    
    return torch.abs((network_output - gt)).mean()


def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()

def instance_mask_consistency_loss(inst_opacity, rend_alpha, gt_visib_masks=None,
                                   eps=1e-8):
    """Per-instance BCE: each instance's rendered opacity must be = its own visible
    mask -- 1 inside the instance's own GT silhouette and 0 everywhere outside.

    ``inst_opacity`` is the per-instance accumulated opacity map ``[K, H, W]``
    (K = number of foreground instances; the background/canonical channel, if
    present at index 0, must be removed upstream). ``gt_visib_masks`` is the
    per-instance GT *visible* (occlusion-corrected) mask ``[K, H, W]`` in [0,1].

    Unlike a one-hot "owner" loss, THIS form supervises EVERY instance at EVERY
    pixel independently:
      * inside instance i's own mask  (gt[i]=1) -> its opacity is pushed to 1;
      * everywhere else              (gt[i]=0) -> its opacity is pushed to 0,
    for all i. The "0 outside its mask" term is what enforces compact instance
    silhouettes and prevents any instance (in particular the low-index one) from
    bleeding into background / other instances' regions.

    The loss is a plain mean over all pixels and all instances -- it does NOT
    depend on any alpha threshold, overlap upweight, or ignore mask. Every pixel
    is weighted equally.

    Args:
        inst_opacity   : [K, H, W] float per-instance rendered opacity.
        rend_alpha     : [H, W] (or [1, H, W]) global accumulated alpha (unused by
                         this per-instance form; kept for API compatibility).
        gt_visib_masks : [K, H, W] GT per-instance *visible* masks in [0, 1].
                         MUST be provided and aligned (channel i <-> instance i).
    Returns:
        Scalar BCE loss (0 if GT is missing / mis-aligned).
    """
    inst_opacity = inst_opacity.float()
    # Normalise to a canonical [K, H, W] layout: strip leading singleton batch
    # dims (e.g. [1, K, H, W]) and promote 2D [H, W] to [1, H, W].
    while inst_opacity.dim() >= 4 and inst_opacity.shape[0] == 1:
        inst_opacity = inst_opacity.squeeze(0)
    if inst_opacity.dim() == 2:
        inst_opacity = inst_opacity.unsqueeze(0)
    K = inst_opacity.shape[0]
    if K == 0:
        return torch.tensor(0.0, device=inst_opacity.device)

    if gt_visib_masks is None:
        # No real target -> refuse to return a degenerate self-supervised signal.
        return torch.tensor(0.0, device=inst_opacity.device)

    gt = gt_visib_masks.float()
    # Realign gt onto inst_opacity's [K, H, W] layout (masks assembled from per-view
    # [1, H, W] maps become [N, 1, H, W] or [1, N, H, W]).
    if gt.numel() == inst_opacity.numel() and gt.shape != inst_opacity.shape:
        gt = gt.reshape(inst_opacity.shape)
    else:
        while gt.dim() >= 4 and gt.shape[0] == 1:
            gt = gt.squeeze(0)
        if gt.dim() == 2:
            gt = gt.unsqueeze(0)

    # Per-instance BCE over ALL pixels: target = that instance's own visible mask.
    # `gt[i]` is the "1 inside my mask" indicator; everywhere else it is 0, so the
    # loss pushes instance i's opacity to 0 everywhere outside its silhouette.
    o = inst_opacity.clamp(eps, 1.0 - eps)
    bce = -(gt * o.log() + (1.0 - gt) * (1.0 - o).log())  # [K, H, W]

    # Plain mean over all pixels and all instances -- no alpha threshold, no
    # overlap upweight, no ignore mask.
    return bce.mean()

def get_normal_loss(normal_pred, normal_gt):
        normal_gt = torch.nn.functional.normalize(normal_gt, p=2, dim=-1)
        normal_pred = torch.nn.functional.normalize(normal_pred, p=2, dim=-1)
        l1 = F.smooth_l1_loss(input=normal_pred, target=normal_gt) * 3
        cos = (1. - torch.sum(normal_pred * normal_gt, dim = -1)).mean()
        return (l1 + cos) * 0.05


def compute_normal_angular_error_deg(normal_pred, normal_gt, mask=None):
    """Mean / median / std of the per-pixel angular error (degrees) between a predicted
    and a GT normal map, optionally masked to the foreground.

    Args:
        normal_pred : float tensor in [-1, 1], [3, H, W] (camera space predicted normal).
        normal_gt   : float tensor in [-1, 1], [3, H, W] (GT normal, already flip-aligned).
        mask        : bool tensor [H, W] (True = foreground) or None to use all pixels.

    Returns:
        (mean, median, std) in degrees, or (nan, nan, nan) if there are < 3 valid pixels.
    """
    if normal_pred is None or normal_gt is None:
        return float("nan"), float("nan"), float("nan")
    pred = normal_pred.detach().float()
    gt = normal_gt.detach().float()
    if pred.shape != gt.shape:
        return float("nan"), float("nan"), float("nan")

    pred = pred.permute(1, 2, 0).reshape(-1, 3)   # [HW, 3]
    gt = gt.permute(1, 2, 0).reshape(-1, 3)
    if mask is not None:
        m = mask.reshape(-1)
        if m.dtype == torch.bool:
            keep = m
        else:
            keep = m > 0.5
        pred = pred[keep]
        gt = gt[keep]

    if pred.shape[0] < 3:
        return float("nan"), float("nan"), float("nan")

    pred_n = F.normalize(pred, dim=-1)
    gt_n = F.normalize(gt, dim=-1)
    dot = (pred_n * gt_n).sum(-1).clamp(-1.0, 1.0)
    err_rad = torch.acos(dot)                # [N]
    err_deg = torch.rad2deg(err_rad)         # [N]

    return (float(err_deg.mean()), float(err_deg.median()), float(err_deg.std()))

def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window

def ssim(img1, img2, window_size=11, size_average=True):
    channel = img1.size(-3)
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, size_average)

def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)
