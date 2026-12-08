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
from scene.cameras import Camera
import numpy as np
from utils.general_utils import PILtoTorch
from utils.graphics_utils import fov2focal
import concurrent.futures
from tqdm import tqdm
from colorama import Fore, init, Style
from PIL import Image

WARNED = False

def maskPILToTorch(pil_mask, resolution):
    if pil_mask is None:
        return None
    nearest = getattr(getattr(Image, "Resampling", Image), "NEAREST")
    resized_mask = pil_mask.resize(resolution, nearest)
    mask = torch.from_numpy(np.array(resized_mask.convert("L"))) > 127
    return mask.float().unsqueeze(0)

def depthNpyToTorch(depth_path, resolution):
    if not depth_path:
        return None, None
    depth = np.load(depth_path).astype(np.float32)
    valid = np.isfinite(depth) & (depth > 0.0)
    depth = np.where(valid, depth, 0.0).astype(np.float32)
    depth_tensor = torch.from_numpy(depth).unsqueeze(0).unsqueeze(0)
    valid_tensor = torch.from_numpy(valid.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    target_size = (resolution[1], resolution[0])
    if tuple(depth_tensor.shape[-2:]) != target_size:
        depth_tensor = F.interpolate(depth_tensor, size=target_size, mode="bilinear", align_corners=False)
        valid_tensor = F.interpolate(valid_tensor, size=target_size, mode="nearest")
    return depth_tensor.squeeze(0), (valid_tensor.squeeze(0) > 0.5).float()

def loadCam(args, id, cam_info, resolution_scale, background):
    orig_w, orig_h = cam_info.width, cam_info.height

    if args.resolution in [1, 2, 4, 8]:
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

    gt_image = PILtoTorch(cam_info.image, resolution, background)
    sky_mask = maskPILToTorch(getattr(cam_info, "sky_mask", None), resolution)
    dynamic_mask = maskPILToTorch(getattr(cam_info, "dynamic_mask", None), resolution)
    depth, depth_mask = depthNpyToTorch(getattr(cam_info, "depth_path", ""), resolution)

    return Camera(colmap_id=cam_info.uid, R=cam_info.R, T=cam_info.T,
                  FoVx=cam_info.FovX, FoVy=cam_info.FovY,
                  image=gt_image, image_name=cam_info.image_name,
                  resolution_scale=resolution_scale,
                  uid=id, data_device=args.data_device,
                  sky_mask=sky_mask,
                  dynamic_mask=dynamic_mask,
                  image_path=cam_info.image_path,
                  depth=depth,
                  depth_mask=depth_mask,
                  depth_path=getattr(cam_info, "depth_path", ""),
                  depth_scale=getattr(cam_info, "depth_scale", 1.0),
                  depth_offset=getattr(cam_info, "depth_offset", 0.0),
                  inv_depth_scale=getattr(cam_info, "inv_depth_scale", 1.0),
                  inv_depth_offset=getattr(cam_info, "inv_depth_offset", 0.0),
                  depth_reliable=getattr(cam_info, "depth_reliable", True))

def cameraList_from_camInfos(cam_infos, resolution_scale, args, background):
    camera_list = []

    init = torch.inverse(torch.ones((1, 1), device="cuda"))
    ct = 0
    progress_bar = tqdm(cam_infos, desc="Processing image")
    with concurrent.futures.ThreadPoolExecutor() as executor:
        futures = [executor.submit(loadCam, args, cam_id, c, resolution_scale, background) for cam_id, c in enumerate(cam_infos)]

        for future in concurrent.futures.as_completed(futures):
            camera = future.result()
            camera_list.append(camera)

            ct+=1
            if ct % 10 == 0 or ct == len(cam_infos):
                progress_bar.set_postfix({"num": Fore.YELLOW+f"{ct}/{len(cam_infos)}"+Style.RESET_ALL})
                progress_bar.update(10)

        progress_bar.close()

    camera_list = sorted(camera_list, key=lambda x: (x.image_name, x.image_path))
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
