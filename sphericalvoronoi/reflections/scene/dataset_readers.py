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
import cv2
from tqdm import tqdm
import os
import sys
from PIL import Image
from typing import NamedTuple
from scene.colmap_loader import  read_points3D_binary
from utils.graphics_utils import getWorld2View2, focal2fov
import numpy as np
import json
from pathlib import Path
from plyfile import PlyData, PlyElement
from utils.sh_utils import SH2RGB
from scene.gaussian_geom_model import BasicPointCloud
import torch.nn.functional as F
import torch

class CameraInfo(NamedTuple):
    uid: int
    R: np.array
    T: np.array
    FovY: np.array
    FovX: np.array
    fl_x: np.array
    fl_y: np.array
    image: np.array
    image_path: str
    image_name: str
    width: int
    height: int
    mask_visib:np.array
    mask: np.array
    cx:np.array
    cy:np.array
    pretrain_normal:np.array


class SceneInfo(NamedTuple):
    point_cloud: BasicPointCloud
    train_cameras: list
    test_cameras: list
    nerf_normalization: dict
    ply_path: str


def _load_shared_image(path, rel_path):
    """Load an RGB image (normal / albedo map) that is shared by all frames.

    Returns a float32 array in [0, 1] (RGB order), or None if not present.
    camera_utils.loadCam() later decodes normal maps via `*2.0 - 1.0` into [-1, 1];
    albedo maps are used as-is (they are already a colour image in [0, 1]).
    """
    if rel_path is None:
        return None
    full_path = os.path.join(path, rel_path)
    if not os.path.exists(full_path):
        print("[DEBUG] No shared image found at ", full_path)
        return None
    img = cv2.imread(full_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        print("[DEBUG] Could not decode shared image at ", full_path)
        return None
    if img.ndim == 3:
        # cv2 loads as BGR(A); drop alpha if present and convert to RGB order to match
        # the convention used when the map was written (imageio/PIL).
        img = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2RGB)
    # Normalize to [0, 1] regardless of bit depth (8-bit -> /255, 16-bit -> /65535).
    max_val = np.iinfo(img.dtype).max if np.issubdtype(img.dtype, np.integer) else 1.0
    return img.astype(np.float32) / float(max_val)



def getNerfppNorm(cam_info,pcd=None):
    def get_center_and_diag(cam_centers):
        cam_centers = np.hstack(cam_centers)
        avg_cam_center = np.mean(cam_centers, axis=1, keepdims=True)
        center = avg_cam_center
        dist = np.linalg.norm(cam_centers - center, axis=0, keepdims=True)
        diagonal = np.max(dist)

        return center.flatten(), diagonal

    cam_centers = []
    cam_centers_inv = []
    for cam in cam_info:
        W2C = getWorld2View2(cam.R, cam.T)
        C2W = np.linalg.inv(W2C)
        cam_centers.append(C2W[:3, 3:4])
        cam_centers_inv.append(W2C[:3, 3:4])

    center, diagonal = get_center_and_diag(cam_centers)
    radius = diagonal * 1.1

    translate = -center

    return {"translate": translate, "radius": radius}



def fetchPly(path):
    plydata = PlyData.read(path)
    vertices = plydata['vertex']
    # Column names (may be missing some depending on the format the ply was saved with)
    names = {prop.name for prop in vertices.properties}
    positions = np.vstack([vertices['x'], vertices['y'], vertices['z']]).T

    # COLMAP-style ply: rgb + normals are stored directly as red/green/blue and nx/ny/nz.
    if 'red' in names:
        colors = np.vstack([vertices['red'], vertices['green'], vertices['blue']]).T / 255.0
        if 'nx' in names:
            normals = np.vstack([vertices['nx'], vertices['ny'], vertices['nz']]).T
        else:
            normals = np.zeros_like(positions)
    # 3D Gaussian Splat ply: color is stored as SH DC coefficients (f_dc_0 .. f_dc_2),
    # there are no normals. Only the means and colors are needed for initialization;
    # scales and rotations are still initialized as usual.
    elif 'f_dc_0' in names:
        f_dc = np.vstack([vertices['f_dc_0'], vertices['f_dc_1'], vertices['f_dc_2']]).T
        colors = SH2RGB(f_dc.astype(np.float32)).astype(np.float32)
        normals = np.zeros_like(positions)
    else:
        raise KeyError("PLY file has no recognizable color fields "
                       "(neither 'red'/'green'/'blue' nor 'f_dc_0'..'f_dc_2'). "
                       "Names present: {}".format(sorted(names)))
    
    print(f"Loaded {len(positions)} points from PLY file: {path}")
    print (f"Positions shape: {positions.shape}, Colors shape: {colors.shape}, Normals shape: {normals.shape}")
    # make the point cloud bigger if not enough points are present:
    return BasicPointCloud(points=positions, colors=colors, normals=normals)

def storePly(path, xyz, rgb):
    # Define the dtype for the structured array
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
            ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
            ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
    
    normals = np.zeros_like(xyz)

    elements = np.empty(xyz.shape[0], dtype=dtype)
    attributes = np.concatenate((xyz, normals, rgb), axis=1)
    elements[:] = list(map(tuple, attributes))

    # Create the PlyData object and write to file
    vertex_element = PlyElement.describe(elements, 'vertex')
    ply_data = PlyData([vertex_element])
    # create the directory if it does not exist
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ply_data.write(path)

def readCamerasFromTransforms(path, transformsfile, white_background,gt_masks):
    cam_infos = []

    with open(os.path.join(path, transformsfile)) as json_file:
        contents = json.load(json_file)
        fl_x= contents['fl_x']
        fl_y=contents['fl_y']
        FovY = focal2fov(fl_y, contents['h'])
        FovX = focal2fov(fl_x, contents['w'])
        frames = contents["frames"]
        try:
            cx=contents['cx']
            cy=contents['cy']
        except:
            print("No cx,cy found, using the center of the image")
            cx=None
            cy=None

        pretrain_normal_path = (contents['pretrain_normal_path'] if 'pretrain_normal_path' in contents
                                else (contents['normal_path'] if 'normal_path' in contents else None))
        pretrain_normal = _load_shared_image(path, pretrain_normal_path)

        for idx, frame in tqdm(enumerate(frames)):



            cam_name = os.path.join(path, frame["file_path"])

            # NeRF 'transform_matrix' is a camera-to-world transform
            c2w = np.array(frame["transform_matrix"])
            # change from OpenGL/Blender camera axes (Y up, Z back) to COLMAP (Y down, Z forward)
            c2w[:3, 1:3] *= -1

            # get the world-to-camera transform and set R, T
            w2c = np.linalg.inv(c2w)                                # i do not understand why w2c is separated to R and t when it is constructed again later...
            R = np.transpose(w2c[:3,:3])  # R is stored transposed due to 'glm' in CUDA code
            T = w2c[:3, 3]
  
            image_path = os.path.join(path, cam_name)

            image = Image.open(image_path)

            im_data = np.array(image.convert("RGBA"))

            bg = np.array([1,1,1]) if white_background else np.array([0, 0, 0])

            norm_data = im_data / 255.0
            arr = norm_data[:,:,:3] * norm_data[:, :, 3:4] + bg * (1 - norm_data[:, :, 3:4]) #for masking out alpha bg
            image = Image.fromarray(np.array(arr*255.0, dtype=np.uint8), "RGB")

            #reading the mask from the tranforms file
            if gt_masks:
                mask_path=os.path.join(path,frame['mask_gt_path'])
                mask_visib_path=os.path.join(path,frame['mask_visib_gt_path'])
            else:
                mask_path=os.path.join(path,frame['mask_path'])    
                mask_visib_path=os.path.join(path,frame['mask_visib_path'])
            image_name = Path(mask_path).stem   #this is changed to the name of the mask, as i only need the image once, but the mask i have as many times as instances


            if os.path.exists(mask_visib_path) :
                mask_visib=Image.open(mask_visib_path).convert("L")
            else:
                print("[DEBUG] No mask_visib found at ", mask_visib_path)
                if os.path.exists(mask_path) :
                    mask_visib = Image.open(mask_path).convert("L")
                    print("[DEBUG] Using mask as mask_visib for ", mask_path)
            if os.path.exists(mask_path) :
                mask=Image.open(mask_path).convert("L")
            else:
                print("[DEBUG] No mask found at ", mask_path)
            if cx is None:
                cx=image.size[0]//2
            if cy is None:
                cy=image.size[1]//2
            else:
                NotImplementedError("cx,cy is not None, be careful. for 2dgs principal point probably needs to be handeled differently to 3dgs as per this issue:https://github.com/hbb1/diff-surfel-rasterization/blob/main/cuda_rasterizer/forward.cu#L208")

            frame_normal = pretrain_normal

            cam_infos.append(CameraInfo(uid=idx, R=R, T=T, FovY=FovY, FovX=FovX,fl_x=fl_x,fl_y=fl_y,
                            image_path=image_path, image_name=image_name, width=image.size[0], height=image.size[1],image=image,mask_visib=mask_visib,mask=mask,cx=cx,cy=cy,pretrain_normal=frame_normal))
            
    return cam_infos


def simple_fibonacci_sphere_sampling(sample_num):
    phi = (np.sqrt(5)-1) * np.pi

    # fibonacci sphere sample around z axis
    idx = np.arange(sample_num) + 1
    print(idx.shape)
    z = (2*idx - 1) / sample_num - 1
    rad = np.sqrt(1 - z ** 2)
    theta = phi * idx 
    y = np.cos(theta) * rad
    x = np.sin(theta) * rad
    z_samples = np.stack([x, y, z], axis=-1)
    return z_samples


def readNerfSyntheticInfo(path, white_background, eval,gt_masks,colmap_transforms,sparse_name):
    if colmap_transforms:
        train="transforms_train_colmap.json"
        test="transforms_test_colmap.json"
    else:
        train="transforms_train.json"
        test="transforms_test.json"

    print("Reading Training Transforms")
    train_cam_infos = readCamerasFromTransforms(path, train, white_background,gt_masks)
    print("Reading Test Transforms")
    test_cam_infos = readCamerasFromTransforms(path, test, white_background,gt_masks)
    
    if not eval:
        train_cam_infos.extend(test_cam_infos)
        test_cam_infos = []

    if colmap_transforms:

        #load the colmap point cloud as initial point cloud
        # Prefer the upsampled 10k.ply (mesh-reconstructed, denser) when it is
        # available; otherwise fall back to the requested sparse_name (default
        # points3D.ply). This lets the same dataset folder serve both a dense
        # initialization (10k.ply) and the original sparse cloud without needing
        # to pass --sparse_name explicitly.
        sparse_dir = os.path.join(path, "sparse", "0")
        ply_path = os.path.join(sparse_dir, "10k.ply")
        if not os.path.exists(ply_path):
            ply_path = os.path.join(sparse_dir, sparse_name)
        bin_path = os.path.join(sparse_dir, "points3D.bin")
        txt_path = os.path.join(sparse_dir, "points3D.txt")
        if not os.path.exists(ply_path):
            print("Converting point3d.bin to .ply, will happen only the first time you open the scene.")
            try:
                xyz, rgb, _ = read_points3D_binary(bin_path)
                storePly(ply_path, xyz, rgb)
            except Exception as e:
                print(f"Warning: Could not read colmap points. Falling back to spherical initialization. {e}")
                NotImplementedError("Colmap points not found, fallback to spherical initialization not implemented. spherical init needs to be converted to colmap coord sys")
        try:
            pcd = fetchPly(ply_path)
            print(f"Loaded {pcd.points.shape[0]} points from PLY file: {ply_path}")
        except:
            print(f"Warning: Could not read colmap points. Falling back to spherical initialization.")

            pcd = None
    else:
        ply_path = os.path.join(path, "points3D.ply")
        print("DEBUG: no --use_colmap passed")
        print("DEBUG: ply_path is ", ply_path)
        if not os.path.exists(ply_path):    
            num_pts = 10_000
            print(f"Generating random point cloud ({num_pts})...")

            xyz = np.random.random((num_pts, 3)) * 0.026- 0.013
            shs = np.random.random((num_pts, 3)) / 255.0
            pcd = BasicPointCloud(
                points=xyz, colors=SH2RGB(shs), normals=np.zeros((num_pts, 3))
            )

            storePly(ply_path, xyz, SH2RGB(shs) * 255)
            print(f"[scene] Saved initial point cloud ({len(pcd.points)} pts) to {ply_path}")
            
        try:
            pcd = fetchPly(ply_path)
            print(f"Successfully loaded point cloud from {ply_path} with {pcd.points.shape[0]} points")

        except:
            pcd = None

    nerf_normalization = getNerfppNorm(train_cam_infos, pcd=pcd)

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info

sceneLoadTypeCallbacks = {"Blender" : readNerfSyntheticInfo}