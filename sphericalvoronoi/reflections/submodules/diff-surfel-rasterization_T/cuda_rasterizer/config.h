/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#ifndef CUDA_RASTERIZER_CONFIG_H_INCLUDED
#define CUDA_RASTERIZER_CONFIG_H_INCLUDED

#define NUM_CHANNELS 3 // Default 3, RGB
#define NUM_CHANNELS_language_feature 4 // CLIP_feature
// Maximum number of instances supported by the fused per-instance opacity
// accumulation in the forward kernel (shared-memory bound). The actual
// per-pixel output is still sized dynamically from max(instance_id)+1; this
// only caps the kernel's on-chip accumulator.
#define NUM_INSTANCES 256
#define BLOCK_X 16
#define BLOCK_Y 16

#endif