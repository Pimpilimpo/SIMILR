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
import random
import json
from utils.system_utils import searchForMaxIteration
from scene.dataset_readers import sceneLoadTypeCallbacks
from scene.gaussian_geom_model import GaussianModel
from arguments import ModelParams
from utils.camera_utils import cameraList_from_camInfos, camera_to_JSON
from utils.mesh_utils import GaussianExtractor
import open3d as o3d
from utils.multi_instance_utils import multi_instance_visibility_filter
import numpy as np
from utils.evo_eval import run_evo
class Scene:

    gaussians : GaussianModel
    def save_transforms_json(self, camera_list, output_path):
        """
        Save camera transforms in the same format as transforms_train.json/transforms_test.json
        Uses optimized poses (R_opt/T_opt) if available, otherwise falls back to GT poses.
        
        Args:
            camera_list: List of Camera objects
            output_path: Full path to output JSON file
        """
        if len(camera_list) == 0:
            return
        
        # Get intrinsics from first camera (assuming all cameras share intrinsics)
        first_cam = camera_list[0]
        
        transforms_dict = {
            "fl_x": float(first_cam.fl_x),
            "fl_y": float(first_cam.fl_y),
            "cx": float(first_cam.cx),
            "cy": float(first_cam.cy),
            "w": int(first_cam.image_width),
            "h": int(first_cam.image_height),
            "frames": []
        }
        
        for cam in camera_list:
            # Use optimized pose if available, otherwise use GT
            if hasattr(cam, 'R_opt') and hasattr(cam, 'T_opt'):
                R = cam.R_opt.detach().cpu().numpy()
                T = cam.T_opt.detach().cpu().numpy()
            else:
                R = cam.R
                T = cam.T
            
            # Construct camera-to-world matrix (inverse of world-to-camera)
            # World-to-camera: [R | T]
            w2c = np.eye(4)
            w2c[:3, :3] = R.T  # R is stored transposed
            w2c[:3, 3] = T
            
            # Camera-to-world
            c2w = np.linalg.inv(w2c)
            
            # Convert back to OpenGL/Blender convention (Y up, Z back)
            c2w[:3, 1:3] *= -1
            
            frame_dict = {
                "file_path": cam.image_name,
                "transform_matrix": c2w.tolist()
            }
            
            transforms_dict["frames"].append(frame_dict)
        
        # Write to file
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(transforms_dict, f, indent=2)
    def __init__(self, args : ModelParams, gaussians : GaussianModel,multi_instance, load_iteration=None, shuffle=True, resolution_scales=[1.0]):
        """b
        :param path: Path to colmap scene main folder.
        """
        self.model_path = args.model_path
        self.loaded_iter = None
        self.gaussians = gaussians

        if load_iteration:
            if load_iteration == -1:
                self.loaded_iter = searchForMaxIteration(os.path.join(self.model_path, "point_cloud"))
            else:
                self.loaded_iter = load_iteration
            print("Loading trained model at iteration {}".format(self.loaded_iter))

        self.train_cameras = {}
        self.test_cameras = {}

        if os.path.exists(os.path.join(args.source_path, "transforms_train.json")) or os.path.exists(os.path.join(args.source_path, "transforms_train_colmap.json")) or os.path.exists(os.path.join(args.source_path, "transforms.json")):
            print("Found transforms file, assuming Blender data set!")
            scene_info = sceneLoadTypeCallbacks["Blender"](args.source_path, args.white_background, args.eval,args.use_gt_masks,args.use_colmap,args.sparse_name)
        else:
            assert False, "Could not recognize scene type!"

        if not self.loaded_iter:
            with open(scene_info.ply_path, 'rb') as src_file, open(os.path.join(self.model_path, "input.ply") , 'wb') as dest_file:
                dest_file.write(src_file.read())
            json_cams = []
            camlist = []
            if scene_info.test_cameras:
                camlist.extend(scene_info.test_cameras)
            if scene_info.train_cameras:
                camlist.extend(scene_info.train_cameras)
            for id, cam in enumerate(camlist):
                json_cams.append(camera_to_JSON(id, cam))
            with open(os.path.join(self.model_path, "cameras.json"), 'w') as file:
                json.dump(json_cams, file)

        if shuffle:
            random.shuffle(scene_info.train_cameras)  # Multi-res consistent random shuffling
            random.shuffle(scene_info.test_cameras)   # Multi-res consistent random shuffling

        self.cameras_extent = scene_info.nerf_normalization["radius"]

        print('resolution_scales', resolution_scales)
        
        for resolution_scale in resolution_scales:
            print("Loading Training Cameras")
            self.train_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.train_cameras, resolution_scale, args)
            print("Loading Test Cameras")
            self.test_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.test_cameras, resolution_scale, args)
        
        if self.loaded_iter:
            self.gaussians.load_ply(os.path.join(
                self.model_path,
               "point_cloud",
               "iteration_" + str(self.loaded_iter),
               "point_cloud.ply"
            ))
        
        else:
            if multi_instance:    #added this so that probes are initialized for multi instance scenes if multi instance training is used
                init_probes_multi=True
            # here, specify wether to initialize from a point cloud or from a trained gaussian model with probes and envmap.
            if args.load_path !=None:  #in load_path the 
                self.gaussians.load_ply(os.path.join(args.load_path, "point_cloud.ply"))
            else:
                self.gaussians.create_from_pcd(scene_info.point_cloud, self.cameras_extent,self.getTrainCameras(scale=1.0).copy(),init_probes_multi)
    def save(self, iteration,args:ModelParams, render_fun=None, pipe=None, viewpoint_stack=None,copied_gaussians=None,visibility_filter_multi_instance=None):
        point_cloud_path = os.path.join(self.model_path, "point_cloud/iteration_{}".format(iteration))
        save_verbose = bool(getattr(args, "save_verbose", False))
        if visibility_filter_multi_instance is not None and copied_gaussians is not None:
            n_orig_gaussians = self.gaussians.get_xyz.shape[0]
            percent_vis=multi_instance_visibility_filter(visibility_filter_multi_instance, n_orig_gaussians,mode="percentage")
            self.gaussians.save_ply(os.path.join(point_cloud_path, "point_cloud.ply"),percent_vis=percent_vis.float().cpu().numpy(), save_verbose=save_verbose)
            if copied_gaussians is not None:
                copied_gaussians.save_ply(os.path.join(point_cloud_path, "copied_gaussians.ply"), save_verbose=save_verbose)
        else:
            self.gaussians.save_ply(os.path.join(point_cloud_path, "point_cloud.ply"), save_verbose=save_verbose)
            print(f"DEBUG: render_fun: {bool(render_fun)}, pipe: {bool(pipe)}, viewpoint_stack: {bool(viewpoint_stack)}")
        
        train_cams = self.getTrainCameras(scale=1.0)
        test_cams = self.getTestCameras(scale=1.0)
        
        if len(train_cams) > 0:
            self.save_transforms_json(
                train_cams, 
                os.path.join(point_cloud_path, "transforms_train.json")
            )
        
        if len(test_cams) > 0:
            self.save_transforms_json(
                test_cams,
                os.path.join(point_cloud_path, "transforms_test.json")
            )

        has_gt = False
        transforms_path = os.path.join(args.source_path, "transforms.json")
        if os.path.exists(transforms_path):
            with open(transforms_path, 'r') as f:
                data = json.load(f)
                if 'frames' in data and len(data['frames']) > 0:
                    has_gt = True
                    
        if has_gt:
            ape_trans, ape_rot, rpe_trans, rpe_rot, alignment, transform_matrix = run_evo(transforms_path, os.path.join(point_cloud_path, "transforms_train.json"), point_cloud_path)
            
            with open(os.path.join(point_cloud_path, "evo_ape.txt"), 'w') as f:
                f.write(f"APE Translation: {ape_trans}\n")
                f.write(f"APE Rotation: {ape_rot}\n")
            with open(os.path.join(point_cloud_path, "evo_rpe.txt"), 'w') as f:
                f.write(f"RPE Translation: {rpe_trans}\n")
                f.write(f"RPE Rotation: {rpe_rot}\n")


        else:
            print("Skipping evo eval: no GT poses found in transforms.json")
                
    def getTrainCameras(self, scale=1.0):
        return self.train_cameras[scale]

    def getTestCameras(self, scale=1.0):
        return self.test_cameras[scale]