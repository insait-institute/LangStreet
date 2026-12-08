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
import numpy as np
from utils.graphics_utils import getWorld2View2, getProjectionMatrix

class Camera(nn.Module):
    def __init__(self, colmap_id, R, T, FoVx, FoVy, image, image_name,
                 resolution_scale, uid, trans=np.array([0.0, 0.0, 0.0]),
                 scale=1.0, data_device = "cuda", sky_mask=None, dynamic_mask=None, image_path="",
                 depth=None, depth_mask=None, depth_path="", depth_scale=1.0, depth_offset=0.0,
                 inv_depth_scale=1.0, inv_depth_offset=0.0, depth_reliable=True
                 ):
        super(Camera, self).__init__()

        self.uid = uid
        self.colmap_id = colmap_id
        self.R = R
        self.T = T
        self.FoVx = FoVx
        self.FoVy = FoVy
        self.image_name = image_name
        self.image_path = image_path
        self.depth_path = depth_path
        self.depth_scale = float(depth_scale)
        self.depth_offset = float(depth_offset)
        self.inv_depth_scale = float(inv_depth_scale)
        self.inv_depth_offset = float(inv_depth_offset)
        self.depth_reliable = bool(depth_reliable)
        self.resolution_scale = resolution_scale

        try:
            self.data_device = torch.device(data_device)
        except Exception as e:
            print(e)
            print(f"[Warning] Custom device {data_device} failed, fallback to default cuda device" )
            self.data_device = torch.device("cuda")

        self.original_image = image.clamp(0.0, 1.0).to(self.data_device)
        self.image_width = self.original_image.shape[2]
        self.image_height = self.original_image.shape[1]
        if sky_mask is None:
            self.sky_mask = torch.zeros((1, self.image_height, self.image_width), dtype=torch.float32, device=self.data_device)
        else:
            if sky_mask.dim() == 2:
                sky_mask = sky_mask.unsqueeze(0)
            self.sky_mask = sky_mask.float().clamp(0.0, 1.0).to(self.data_device)
        self.non_sky_mask = (1.0 - self.sky_mask).clamp(0.0, 1.0)
        if dynamic_mask is None:
            self.dynamic_mask = torch.zeros((1, self.image_height, self.image_width), dtype=torch.float32, device=self.data_device)
        else:
            if dynamic_mask.dim() == 2:
                dynamic_mask = dynamic_mask.unsqueeze(0)
            self.dynamic_mask = dynamic_mask.float().clamp(0.0, 1.0).to(self.data_device)
        self.depth_image = None if depth is None else depth.float().to(self.data_device)
        self.depth_mask = None if depth_mask is None else depth_mask.float().to(self.data_device)

        self.zfar = 100.0
        self.znear = 0.01

        self.trans = trans
        self.scale = scale

        self.world_view_transform = torch.tensor(getWorld2View2(R, T, trans, scale)).transpose(0, 1).cuda()
        self.projection_matrix = getProjectionMatrix(znear=self.znear, zfar=self.zfar, fovX=self.FoVx, fovY=self.FoVy).transpose(0,1).cuda()
        self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]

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
