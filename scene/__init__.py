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
import torch
from utils.system_utils import searchForMaxIteration
from scene.dataset_readers import sceneLoadTypeCallbacks, storePly
from utils.camera_utils import cameraList_from_camInfos, camera_to_JSON
from utils.graphics_utils import BasicPointCloud
import numpy as np


class Scene:

    def __init__(self, args, gaussians, load_iteration=None, shuffle=True, resolution_scales=[1.0], ply_path=None, logger=None):
        """
        :param path: Path to colmap scene main folder.
        """
        self.model_path = args.model_path
        self.loaded_iter = None
        self.gaussians = gaussians
        self.resolution_scales = resolution_scales

        if getattr(args, "random_background", False):
            self.background = torch.rand(3, dtype=torch.float32, device="cuda")
        elif getattr(args, "white_background", False):
            self.background = torch.ones(3, dtype=torch.float32, device="cuda")
        else:
            self.background = torch.zeros(3, dtype=torch.float32, device="cuda")

        if load_iteration:
            if load_iteration == -1:
                self.loaded_iter = searchForMaxIteration(os.path.join(self.model_path, "splat"))
            else:
                self.loaded_iter = load_iteration

            print("Loading trained model at iteration {}".format(self.loaded_iter))

        self.train_cameras = {}
        self.test_cameras = {}

        ds = getattr(args, "ds", 1)
        image_extension = getattr(args, "extension", getattr(args, "images_extension", ".png"))
        undistorted = getattr(args, "undistorted", False)

        point_cloud_path = getattr(args, "point_cloud_path", "")
        scene_ply_path = ply_path or (point_cloud_path if point_cloud_path else None)

        if os.path.exists(os.path.join(args.source_path, "sparse")):
            scene_info = sceneLoadTypeCallbacks["Colmap"](
                args.source_path,
                getattr(args, "images", "images"),
                getattr(args, "eval", False),
                ds=ds,
                warmup_ply_path=scene_ply_path,
            )
        elif os.path.exists(os.path.join(args.source_path, "transforms_train.json")):
            scene_info = sceneLoadTypeCallbacks["Blender"](
                args.source_path,
                getattr(args, "eval", False),
                extension=image_extension,
                warmup_ply_path=scene_ply_path,
            )
        elif any(name.endswith(".json") for name in os.listdir(args.source_path)):
            scene_info = sceneLoadTypeCallbacks["City"](
                args.source_path,
                getattr(args, "eval", False),
                ds=ds,
                extension=image_extension,
                warmup_ply_path=scene_ply_path,
                undistorted=undistorted,
                dynamic_mask_folder=getattr(args, "dynamic_mask_folder", ""),
            )
        else:
            assert False, "Could not recognize scene type!"

        self.ply_path = scene_info.ply_path
        self.gaussians.set_appearance(len(scene_info.train_cameras))

        if not self.loaded_iter:
            pcd = self.save_ply(scene_info.point_cloud, getattr(args, "ratio", 1), os.path.join(self.model_path, "input.ply"))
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
            random.shuffle(scene_info.test_cameras)  # Multi-res consistent random shuffling

        self.cameras_extent = scene_info.nerf_normalization["radius"]
        init_ply = getattr(args, "init_ply", "")

        for resolution_scale in self.resolution_scales:
            print("Loading Training Cameras")
            self.train_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.train_cameras, resolution_scale, args, self.background)
            print("Loading Test Cameras")
            self.test_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.test_cameras, resolution_scale, args, self.background)

        if self.loaded_iter:
            self.gaussians.load_ply(os.path.join(self.model_path,
                                                           "splat",
                                                           "iteration_" + str(self.loaded_iter),
                                                           "splat.ply"))
            self.gaussians.load_mlp_checkpoints(os.path.join(self.model_path,
                                                           "splat",
                                                           "iteration_" + str(self.loaded_iter)))
        elif init_ply:
            if logger:
                logger.info(f"Loading initial Gaussian PLY: {init_ply}")
            self.gaussians.load_ply(init_ply)
            self.gaussians.spatial_lr_scale = self.cameras_extent
        else:
            self.gaussians.create_from_pcd(pcd, self.cameras_extent, logger, self.train_cameras, self.resolution_scales)

    def save_ply(self, pcd, ratio, path):
        new_points = pcd.points[::ratio]
        new_colors = pcd.colors[::ratio]
        new_normals = pcd.normals[::ratio]
        new_pcd = BasicPointCloud(points=new_points, colors=new_colors, normals=new_normals)
        storePly(path, new_points, new_colors)
        return new_pcd

    def save(self, iteration):
        splat_dir = os.path.join(self.model_path, "splat/iteration_{}".format(iteration))
        self.gaussians.save_ply(os.path.join(splat_dir, "splat.ply"), iteration)
        self.gaussians.save_mlp_checkpoints(splat_dir)

    def getTrainCameras(self):
        all_cams = []
        for scale in self.resolution_scales:
            all_cams.extend(self.train_cameras[scale])
        return all_cams

    def getTestCameras(self):
        all_cams = []
        for scale in self.resolution_scales:
            all_cams.extend(self.test_cameras[scale])
        return all_cams
