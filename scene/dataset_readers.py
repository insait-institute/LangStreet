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
import glob
import re
import sys
import cv2
from PIL import Image
from tqdm import tqdm
from typing import NamedTuple
from colorama import Fore, init, Style
from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text, qvec2rotmat, \
    read_extrinsics_binary, read_intrinsics_binary, read_points3D_binary, read_points3D_text
from utils.graphics_utils import getWorld2View2, focal2fov, fov2focal
import numpy as np
import json
from pathlib import Path
from plyfile import PlyData, PlyElement
try:
    import laspy
except:
    print("No laspy")
from utils.graphics_utils import BasicPointCloud
import concurrent.futures

class CameraInfo(NamedTuple):
    uid: int
    R: np.array
    T: np.array
    FovY: np.array
    FovX: np.array
    image: np.array
    image_path: str
    image_name: str
    width: int
    height: int
    sky_mask: object = None
    sky_mask_path: str = ""
    dynamic_mask: object = None
    dynamic_mask_path: str = ""
    depth_path: str = ""
    depth_scale: float = 1.0
    depth_offset: float = 0.0
    inv_depth_scale: float = 1.0
    inv_depth_offset: float = 0.0
    depth_reliable: bool = True
    is_test: bool = False

class SceneInfo(NamedTuple):
    point_cloud: BasicPointCloud
    train_cameras: list
    test_cameras: list
    nerf_normalization: dict
    ply_path: str

def getNerfppNorm(cam_info):
    def get_center_and_diag(cam_centers):
        cam_centers = np.hstack(cam_centers)
        avg_cam_center = np.mean(cam_centers, axis=1, keepdims=True)
        center = avg_cam_center
        dist = np.linalg.norm(cam_centers - center, axis=0, keepdims=True)
        diagonal = np.max(dist)
        return center.flatten(), diagonal

    cam_centers = []

    for cam in cam_info:
        W2C = getWorld2View2(cam.R, cam.T)
        C2W = np.linalg.inv(W2C)
        cam_centers.append(C2W[:3, 3:4])

    center, diagonal = get_center_and_diag(cam_centers)
    radius = diagonal * 1.1

    translate = -center

    return {"translate": translate, "radius": radius}

def fetchPly(path):
    plydata = PlyData.read(path)
    vertices = plydata['vertex']
    positions = np.vstack([vertices['x'], vertices['y'], vertices['z']]).T
    try:
        colors = np.vstack([vertices['red'], vertices['green'], vertices['blue']]).T / 255.0
    except:
        colors = np.random.rand(positions.shape[0], positions.shape[1])
    try:
        normals = np.vstack([vertices['nx'], vertices['ny'], vertices['nz']]).T
    except:
        normals = np.random.rand(positions.shape[0], positions.shape[1])
    return BasicPointCloud(points=positions, colors=colors, normals=normals)

def fetchLas(path):
    las = laspy.read(path)
    positions = np.vstack((las.x, las.y, las.z)).transpose()
    try:
        colors = np.vstack((las.red, las.green, las.blue)).transpose()
    except:
        colors = np.random.rand(positions.shape[0], positions.shape[1])
    normals = np.random.rand(positions.shape[0], positions.shape[1])

    return BasicPointCloud(points=positions, colors=colors, normals=normals)


def loadDepthParams(path):
    candidates = [
        os.path.join(path, "depth_params.json"),
        os.path.join(path, "sparse", "0", "depth_params.json"),
    ]
    for params_path in candidates:
        if not os.path.exists(params_path):
            continue
        with open(params_path) as f:
            data = json.load(f)
        params = data.get("frames", data)
        if isinstance(params, dict):
            print(f"Loaded depth params: {params_path}")
            return params
    return {}


def lookupDepthParams(depth_params, frame, cam_name, depth_path):
    if not depth_params:
        return {}
    keys = [
        frame.get("file_path", ""),
        cam_name,
        depth_path,
        os.path.splitext(frame.get("file_path", ""))[0],
        os.path.splitext(os.path.basename(frame.get("file_path", "")))[0],
    ]
    for key in keys:
        if key and key in depth_params:
            return depth_params[key]
    return {}

def read_las_file(path):
    las = laspy.read(path)
    positions = np.vstack((las.x, las.y, las.z)).transpose()
    try:
        colors = np.vstack((las.red, las.green, las.blue)).transpose()
    except:
        colors = np.random.rand(positions.shape[0], positions.shape[1])
    normals = np.random.rand(positions.shape[0], positions.shape[1])

    return positions, colors, normals

def read_multiple_las_files(paths, ply_path):
    all_positions = []
    all_colors = []
    all_normals = []

    for path in paths:
        positions, colors, normals = read_las_file(path)
        all_positions.append(positions)
        all_colors.append(colors)
        all_normals.append(normals)

    all_positions = np.vstack(all_positions)
    all_colors = np.vstack(all_colors)
    all_normals = np.vstack(all_normals)

    print("Saving point cloud to .ply file...")
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
            ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
            ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]

    elements = np.empty(all_positions.shape[0], dtype=dtype)
    attributes = np.concatenate((all_positions, all_normals, all_colors), axis=1)
    elements[:] = list(map(tuple, attributes))

    vertex_element = PlyElement.describe(elements, 'vertex')
    ply_data = PlyData([vertex_element])
    ply_data.write(ply_path)

    return BasicPointCloud(points=all_positions, colors=all_colors, normals=all_normals)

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
    ply_data.write(path)

def readColmapCameras(cam_extrinsics, cam_intrinsics, images_folder):
    cam_infos = []

    def process_frame(idx, key):
        extr = cam_extrinsics[key]
        intr = cam_intrinsics[extr.camera_id]
        height = intr.height
        width = intr.width

        uid = intr.id
        R = np.transpose(qvec2rotmat(extr.qvec))
        T = np.array(extr.tvec)

        # if intr.model=="SIMPLE_PINHOLE":
        if intr.model=="SIMPLE_PINHOLE" or intr.model == "SIMPLE_RADIAL":
            focal_length_x = intr.params[0]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
        elif intr.model=="PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
        else:
            assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"

        image_path = os.path.join(images_folder, os.path.basename(extr.name))
        image_name = os.path.basename(image_path).split(".")[0]
        image = Image.open(image_path)

        return CameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, image=image,
                              image_path=image_path, image_name=image_name, width=width, height=height)

    ct = 0
    progress_bar = tqdm(cam_extrinsics, desc="Loading dataset")

    with concurrent.futures.ThreadPoolExecutor() as executor:
        # 提交每个帧到执行器进行处理
        futures = [executor.submit(process_frame, idx, key) for idx, key in enumerate(cam_extrinsics)]

        # 使用as_completed()获取已完成的任务
        for future in concurrent.futures.as_completed(futures):
            cam_info = future.result()
            cam_infos.append(cam_info)

            ct+=1
            if ct % 10 == 0:
                progress_bar.set_postfix({"num": Fore.YELLOW+f"{ct}/{len(cam_extrinsics)}"+Style.RESET_ALL})
                progress_bar.update(10)

        progress_bar.close()

    cam_infos = sorted(cam_infos, key=lambda x: (x.image_name, x.image_path))
    return cam_infos

def readCamerasFromTransforms(path, transformsfile, extension=".png", undistorted=False, is_debug=False, dynamic_mask_folder=""):
    cam_infos = []
    if undistorted:
        print("Undistortion the images!!!")
    with open(os.path.join(path, transformsfile)) as json_file:
        contents = json.load(json_file)
        try:
            fovx = contents["camera_angle_x"]
        except:
            fovx = None

        frames = contents["frames"]
        depth_params = loadDepthParams(path)
        # check if filename already contain postfix
        image_exts = ['jpg', 'jpeg', 'JPG', 'JPEG', 'png', 'PNG', 'tif', 'tiff', 'TIF', 'TIFF']
        if frames[0]["file_path"].split('.')[-1] in image_exts:
            extension = ""
        frames_to_load = frames[:51] if is_debug else frames

        def process_frame(idx, frame):
            # Process each frame and append cam_info to cam_infos list
            cam_name = frame["file_path"] + extension
            image_path = os.path.join(path, cam_name)
            if not os.path.exists(image_path):
                raise ValueError(f"Image {image_path} does not exist!")
            # NeRF 'transform_matrix' is a camera-to-world transform
            c2w = np.array(frame["transform_matrix"])

            # change from OpenGL/Blender camera axes (Y up, Z back) to COLMAP (Y down, Z forward)
            c2w[:3, 1:3] *= -1

            # get the world-to-camera transform and set R, T
            w2c = np.linalg.inv(c2w)

            R = np.transpose(
                w2c[:3, :3]
            )  # R is stored transposed due to 'glm' in CUDA code
            T = w2c[:3, 3]

            image_name = Path(cam_name).stem
            image = Image.open(image_path)
            sky_mask_path = frame.get("sky_mask_path")
            if sky_mask_path is None and frame.get("sky_mask", False):
                sky_mask_path = frame.get("mask_path")
            sky_mask = None
            if sky_mask_path:
                full_sky_mask_path = os.path.join(path, sky_mask_path)
                if os.path.exists(full_sky_mask_path):
                    sky_mask = Image.open(full_sky_mask_path).convert("L")

            dynamic_mask = None
            dynamic_mask_path = ""
            if dynamic_mask_folder:
                # mirrors generate_sam3_*_masks_for_chunk.py's concept_mask_rel:
                # <chunk_dir>/<folder>/<cam>/<image name>.png. Prefer the 2-digit
                # camera parent dir so absolute file_paths (whole-scene
                # images_tonemapped datasets) resolve too; fall back to stripping
                # a leading "images/" for chunk-local layouts.
                _rel_parts = Path(frame["file_path"]).parts
                if len(_rel_parts) >= 2 and re.fullmatch(r"\d{2}", _rel_parts[-2]):
                    _rel_parts = _rel_parts[-2:]
                elif _rel_parts and _rel_parts[0] == "images":
                    _rel_parts = _rel_parts[1:]
                dynamic_mask_path = str(Path(dynamic_mask_folder, *_rel_parts).with_suffix(".png"))
                full_dynamic_mask_path = os.path.join(path, dynamic_mask_path)
                if os.path.exists(full_dynamic_mask_path):
                    dynamic_mask = Image.open(full_dynamic_mask_path).convert("L")
                else:
                    dynamic_mask_path = ""
            depth_path = frame.get("depth_file_path") or frame.get("depth_path") or ""
            if depth_path:
                full_depth_path = os.path.join(path, depth_path)
                if not os.path.exists(full_depth_path):
                    raise ValueError(f"Depth map {full_depth_path} does not exist!")
            else:
                full_depth_path = ""
            depth_meta = lookupDepthParams(depth_params, frame, cam_name, depth_path)
            split = str(frame.get("split", "")).lower()
            is_test = bool(frame.get("is_test", False)) or split in {"test", "val", "eval"}

            if undistorted:
                mtx = np.array(
                    [
                        [frame["fl_x"], 0, frame["cx"]],
                        [0, frame["fl_y"], frame["cy"]],
                        [0, 0, 1.0],
                    ],
                    dtype=np.float32,
                )
                dist = np.array([frame["k1"], frame["k2"], frame["p1"], frame["p2"], frame["k3"]], dtype=np.float32)
                im_data = np.array(image.convert("RGB"))
                arr = cv2.undistort(im_data / 255.0, mtx, dist, None, mtx)
                image = Image.fromarray(np.array(arr * 255.0, dtype=np.byte), "RGB")
                if sky_mask is not None:
                    mask_data = np.array(sky_mask)
                    map1, map2 = cv2.initUndistortRectifyMap(
                        mtx, dist, None, mtx, (mask_data.shape[1], mask_data.shape[0]), cv2.CV_32FC1
                    )
                    mask_arr = cv2.remap(
                        mask_data,
                        map1,
                        map2,
                        interpolation=cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=0,
                    )
                    sky_mask = Image.fromarray(np.where(mask_arr > 127, 255, 0).astype(np.uint8), "L")

            if fovx is not None:
                fovy = focal2fov(fov2focal(fovx, image.size[0]), image.size[1])
                FovY = fovy
                FovX = fovx
            else:
                # given focal in pixel unit
                FovY = focal2fov(frame["fl_y"], image.size[1])
                FovX = focal2fov(frame["fl_x"], image.size[0])

            return CameraInfo(
                uid=idx,
                R=R,
                T=T,
                FovY=FovY,
                FovX=FovX,
                image=image,
                image_path=image_path,
                image_name=image_name,
                width=image.size[0],
                height=image.size[1],
                sky_mask=sky_mask,
                sky_mask_path=sky_mask_path or "",
                dynamic_mask=dynamic_mask,
                dynamic_mask_path=dynamic_mask_path,
                depth_path=full_depth_path,
                depth_scale=float(depth_meta.get("scale", 1.0)),
                depth_offset=float(depth_meta.get("offset", 0.0)),
                inv_depth_scale=float(depth_meta.get("inv_scale", 1.0)),
                inv_depth_offset=float(depth_meta.get("inv_offset", 0.0)),
                depth_reliable=bool(depth_meta.get("reliable", True)),
                is_test=is_test,
            )
        ct = 0
        progress_bar = tqdm(frames_to_load, desc="Loading dataset")

        with concurrent.futures.ThreadPoolExecutor() as executor:
            # 提交每个帧到执行器进行处理
            futures = [executor.submit(process_frame, idx, frame) for idx, frame in enumerate(frames_to_load)]

            # 使用as_completed()获取已完成的任务
            for future in concurrent.futures.as_completed(futures):
                cam_info = future.result()
                cam_infos.append(cam_info)

                ct+=1
                if ct % 10 == 0:
                    progress_bar.set_postfix({"num": Fore.YELLOW+f"{ct}/{len(frames_to_load)}"+Style.RESET_ALL})
                    progress_bar.update(10)

            progress_bar.close()

    cam_infos = sorted(cam_infos, key=lambda x: (x.image_name, x.image_path))
    return cam_infos

def readColmapSceneInfo(path, images, eval, ds=1, llffhold=8, warmup_ply_path=None):
    try:
        cameras_extrinsic_file = os.path.join(path, "sparse/0", "images.bin")
        cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.bin")
        cam_extrinsics = read_extrinsics_binary(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_binary(cameras_intrinsic_file)
    except:
        cameras_extrinsic_file = os.path.join(path, "sparse/0", "images.txt")
        cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.txt")
        cam_extrinsics = read_extrinsics_text(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_text(cameras_intrinsic_file)

    reading_dir = images if ds == 1 else f"{images}_{ds}"
    cam_infos = readColmapCameras(cam_extrinsics, cam_intrinsics, os.path.join(path, reading_dir))

    if eval:
        train_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold != 0]
        test_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold == 0]
    else:
        train_cam_infos = cam_infos
        test_cam_infos = []

    nerf_normalization = getNerfppNorm(train_cam_infos)

    if warmup_ply_path is not None:
        print(warmup_ply_path)
        print(f'fetching data from warmup ply file')
        ply_path = warmup_ply_path
        pcd = fetchPly(warmup_ply_path)
    else:
        ply_path = os.path.join(path, "sparse/0/points3D.ply")
        bin_path = os.path.join(path, "sparse/0/points3D.bin")
        txt_path = os.path.join(path, "sparse/0/points3D.txt")
        if not os.path.exists(ply_path):
            print("Converting point3d.bin to .ply, will happen only the first time you open the scene.")
            try:
                xyz, rgb, _ = read_points3D_binary(bin_path)
            except:
                xyz, rgb, _ = read_points3D_text(txt_path)
            storePly(ply_path, xyz, rgb)
        # try:
        print(f'start fetching data from ply file')
        pcd = fetchPly(ply_path)

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info

def readNerfSyntheticInfo(path, eval, extension=".png", warmup_ply_path=None):
    print("Reading Training Transforms")
    train_cam_infos = readCamerasFromTransforms(path, "transforms_train.json", extension)
    print("Reading Test Transforms")
    test_cam_infos = readCamerasFromTransforms(path, "transforms_test.json", extension)

    if not eval:
        train_cam_infos.extend(test_cam_infos)
        test_cam_infos = []

    nerf_normalization = getNerfppNorm(train_cam_infos)
    if warmup_ply_path is not None:
        print(f'fetching data from warmup ply file')
        ply_path = warmup_ply_path
        pcd = fetchPly(warmup_ply_path)
    else:
        ply_paths = glob.glob(os.path.join(path, "*.ply"))
        if len(ply_paths)==0:
            ply_path = os.path.join(path, "points3d.ply")
            # Since this data set has no colmap data, we start with random points
            num_pts = 10_000
            print(f"Generating random point cloud ({num_pts})...")
            # We create random points inside the bounds of the synthetic Blender scenes
            xyz = np.random.random((num_pts, 3)) * 2.6 - 1.3
            colors = np.random.random((num_pts, 3))
            normals=np.zeros((num_pts, 3))
            pcd = BasicPointCloud(points=xyz, colors=colors, normals=normals)

            storePly(ply_path, xyz, colors*255)
        else:
            ply_path = ply_paths[0]
            pcd = fetchPly(ply_path)

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info

def readCityInfo(path, eval, ds=1, llffhold=8, extension=".png", warmup_ply_path=None, undistorted=False, dynamic_mask_folder=""):

    if ds > 1 and glob.glob(os.path.join(path, f"*_{ds}.json")):
        json_path = glob.glob(os.path.join(path, f"*_{ds}.json"))[0].split('/')[-1]
    elif glob.glob(os.path.join(path, "transforms.json")):
        json_path = "transforms.json"
    else:
        json_path = glob.glob(os.path.join(path, "*.json"))[0].split('/')[-1]
    print("Reading Training Transforms from {}".format(json_path))

    # load ply
    ply_paths = glob.glob(os.path.join(path, "*.ply"))
    if warmup_ply_path is not None:
        ply_path = warmup_ply_path
        print(f'fetching data from warmup ply file')
        pcd = fetchPly(warmup_ply_path)
    elif ply_paths:
        ply_path = ply_paths[0]
        try:
            pcd = fetchPly(ply_path)
        except:
            raise ValueError("must have tiepoints!")
    else:
        las_paths = glob.glob(os.path.join(path, "LAS/*.las"))
        if len(las_paths) == 0:
            raise ValueError("must have tiepoints!")
        ply_path = os.path.join(path, "points3D.ply")
        las_path = las_paths[0]
        print(f'las_path: {las_path}')
        try:
            pcd = read_multiple_las_files(las_paths, ply_path)
        except:
            raise ValueError("Load LAS failed!")

    # load camera
    cam_infos = readCamerasFromTransforms(path, json_path, extension, undistorted, dynamic_mask_folder=dynamic_mask_folder)

    print("Load Cameras: ", len(cam_infos))
    train_cam_infos = []
    test_cam_infos = []

    explicit_split = any(getattr(c, "is_test", False) for c in cam_infos)

    if not eval:
        train_cam_infos.extend(cam_infos)
        test_cam_infos = []
    elif explicit_split:
        train_cam_infos = [c for c in cam_infos if not getattr(c, "is_test", False)]
        test_cam_infos = [c for c in cam_infos if getattr(c, "is_test", False)]
    else:
        train_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold != 0]
        test_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold == 0]

    nerf_normalization = getNerfppNorm(train_cam_infos)

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info

sceneLoadTypeCallbacks = {
    "Colmap": readColmapSceneInfo,
    "Blender": readNerfSyntheticInfo,
    "City": readCityInfo
}
