#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Convert one EmerNeRF/NOTR-preprocessed Waymo Open Dataset segment into the
"City" (Nerfstudio-style transforms.json) scene format read by
`scene/dataset_readers.py::readCityInfo`.

Input layout (<waymo-root>/<segment>/, as produced by the EmerNeRF/NOTR
preprocessing):
    images/<frame:03d>_<cam>.jpg        5 cameras per frame (cam in 0..4)
    extrinsics/<cam>.txt                4x4 cam-to-vehicle, one file per camera
    intrinsics/<cam>.txt                9 lines: fx fy cx cy k1 k2 p1 p2 k3
    ego_pose/<frame:03d>.txt            4x4 vehicle-to-world, one file per frame
    lidar/<frame:03d>.bin               float32, reshape(-1, 14):
                                         [origin_xyz(3), point_xyz(3),
                                          flow_xyz(3), flow_valid(1),
                                          ground_label(1), intensity(1),
                                          elongation(1), laser_id(1)]

Output layout (<out-root>/<segment>/):
    transforms.json                     per-frame `transform_matrix` (OpenGL
                                         camera-to-world, +X right / +Y up /
                                         +Z back), fl_x/fl_y/cx/cy/w/h and
                                         OpenCV distortion coefficients
    point_cloud.ply                     fused point cloud that seeds the
                                         reconstruction
    images/<cam>/<frame:03d>.jpg        symlinks into the original images/

Coordinate conventions
----------------------
The loader expects `transform_matrix` to be a camera-to-world matrix whose
rotation columns are the camera's local (+X right, +Y up, +Z back) axes in
world coordinates (camera looks down -Z).

Waymo's `extrinsics/<cam>.txt` is a cam-to-vehicle 4x4 in Waymo's own
camera-sensor convention: +X forward (out of the lens), +Y left, +Z up.
`ego_pose/<frame>.txt` is a vehicle-to-world 4x4 in the same vehicle-frame
basis, and the LiDAR point xyz (columns 3:5) are in the vehicle frame.

Camera rotations are converted from (+X fwd, +Y left, +Z up) to
(+X right, +Y up, +Z back) by the fixed right-handed relabeling
    right = -Y_waymo,  up = +Z_waymo,  back = -X_waymo
i.e. R_opengl = R_waymo @ P with
    P = [[0, 0, -1],
         [-1, 0, 0],
         [0, 1, 0]]          (det(P) = +1)
and per frame  cam2world_opengl = ego_pose @ cam2vehicle_opengl.
Points only need the rigid transform  world_xyz = R_ego @ vehicle_xyz + t_ego.
Finally camera centres and points are recentred by subtracting the mean camera
centre of the segment, to keep coordinate magnitudes small.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

NUM_CAMERAS = 5
CAM_NAMES = ["FRONT", "FRONT_LEFT", "FRONT_RIGHT", "SIDE_LEFT", "SIDE_RIGHT"]

# Waymo camera-sensor axes (+X fwd, +Y left, +Z up) -> Nerfstudio/OpenGL
# camera axes (+X right, +Y up, +Z back). See module docstring section 3.
WAYMO_CAM_TO_OPENGL_CAM = np.array(
    [
        [0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)
assert abs(np.linalg.det(WAYMO_CAM_TO_OPENGL_CAM) - 1.0) < 1e-9


def load_extrinsics(seg_dir: Path, cam: int) -> np.ndarray:
    return np.loadtxt(seg_dir / "extrinsics" / f"{cam}.txt", dtype=np.float64).reshape(4, 4)


def load_intrinsics(seg_dir: Path, cam: int) -> dict:
    vals = np.loadtxt(seg_dir / "intrinsics" / f"{cam}.txt", dtype=np.float64).reshape(-1)
    fx, fy, cx, cy, k1, k2, p1, p2, k3 = vals[:9]
    return dict(fl_x=fx, fl_y=fy, cx=cx, cy=cy, k1=k1, k2=k2, p1=p1, p2=p2, k3=k3)


def load_ego_pose(seg_dir: Path, frame_idx: int) -> np.ndarray:
    return np.loadtxt(seg_dir / "ego_pose" / f"{frame_idx:03d}.txt", dtype=np.float64).reshape(4, 4)


def cam2vehicle_opengl(extr_waymo: np.ndarray) -> np.ndarray:
    """extr_waymo: 4x4 cam->vehicle in Waymo's camera-sensor convention.
    Returns 4x4 cam->vehicle with rotation re-expressed in OpenGL camera axes."""
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = extr_waymo[:3, :3] @ WAYMO_CAM_TO_OPENGL_CAM
    out[:3, 3] = extr_waymo[:3, 3]
    return out


def discover_num_frames(seg_dir: Path) -> int:
    ego_files = sorted((seg_dir / "ego_pose").glob("*.txt"))
    lidar_files = sorted((seg_dir / "lidar").glob("*.bin"))
    n = len(ego_files)
    if len(lidar_files) != n:
        print(
            f"[WARN] ego_pose has {n} files but lidar has {len(lidar_files)}; using min",
            file=sys.stderr,
        )
        n = min(n, len(lidar_files))
    # sanity: filenames should be 0..n-1 contiguous zero-padded ints
    idxs = sorted(int(p.stem) for p in ego_files)
    assert idxs == list(range(len(idxs))), "ego_pose frame indices are not contiguous from 0"
    return n


def fuse_lidar_points(
    seg_dir: Path,
    num_frames: int,
    laser_id: int,
    stride: int,
    max_points: int,
    origin: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform selected frames' LiDAR returns (for one laser) into the
    recentered world frame, fuse, and subsample to <= max_points.
    Returns (xyz[N,3] float32, rgb[N,3] uint8)."""
    all_xyz = []
    all_intensity = []
    frame_indices = list(range(0, num_frames, stride))
    for fi in frame_indices:
        bin_path = seg_dir / "lidar" / f"{fi:03d}.bin"
        arr = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 14).astype(np.float64)
        sel = arr[:, 13] == laser_id
        if not np.any(sel):
            continue
        pts_vehicle = arr[sel, 3:6]
        finite = np.isfinite(pts_vehicle).all(axis=1)
        pts_vehicle = pts_vehicle[finite]
        intensity = arr[sel, 11][finite]
        if pts_vehicle.shape[0] == 0:
            continue
        ego = load_ego_pose(seg_dir, fi)
        R, t = ego[:3, :3], ego[:3, 3]
        pts_world = pts_vehicle @ R.T + t
        pts_world = pts_world - origin
        all_xyz.append(pts_world)
        all_intensity.append(intensity)

    xyz = np.concatenate(all_xyz, axis=0)
    intensity = np.concatenate(all_intensity, axis=0)

    if xyz.shape[0] > max_points:
        keep = rng.choice(xyz.shape[0], size=max_points, replace=False)
        xyz = xyz[keep]
        intensity = intensity[keep]

    # No real RGB available from LiDAR alone; encode intensity as greyscale
    # (clip to a robust percentile range so a few very hot returns don't wash
    # everything else out to black/white).
    lo, hi = np.percentile(intensity, [1.0, 99.0])
    hi = max(hi, lo + 1e-6)
    grey = np.clip((intensity - lo) / (hi - lo), 0.0, 1.0)
    grey_u8 = (grey * 255.0).astype(np.uint8)
    rgb = np.stack([grey_u8, grey_u8, grey_u8], axis=1)

    return xyz.astype(np.float32), rgb.astype(np.uint8)


def write_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    dtype = [
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ]
    normals = np.zeros_like(xyz)
    elements = np.empty(xyz.shape[0], dtype=dtype)
    attrs = np.concatenate([xyz, normals, rgb.astype(np.float32)], axis=1)
    elements[:] = list(map(tuple, attrs))
    PlyData([PlyElement.describe(elements, "vertex")]).write(str(path))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--segment", default="000", help="Segment id under waymo-root (e.g. '000').")
    ap.add_argument(
        "--waymo-root",
        type=Path,
        required=True,
        help="Root of EmerNeRF/NOTR-preprocessed Waymo segments.",
    )
    ap.add_argument(
        "--out-root",
        type=Path,
        required=True,
        help="Output root; scene written to <out-root>/<segment>/.",
    )
    ap.add_argument("--max-points", type=int, default=2_000_000, help="Cap on fused point-cloud size.")
    ap.add_argument("--lidar-laser-id", type=int, default=0, help="0=TOP (360deg long-range), see docstring.")
    ap.add_argument("--lidar-stride", type=int, default=1, help="Use every Nth frame's LiDAR for fusion.")
    ap.add_argument("--cam-subdir-width", type=int, default=0, help="Zero-pad width for images/<cam> dirs (0=none).")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    seg_dir = args.waymo_root / args.segment
    if not seg_dir.is_dir():
        raise FileNotFoundError(f"Segment dir not found: {seg_dir}")

    out_dir = args.out_root / args.segment
    if out_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"{out_dir} exists; pass --overwrite to replace it.")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    images_root = out_dir / "images"
    images_root.mkdir(parents=True, exist_ok=True)

    num_frames = discover_num_frames(seg_dir)
    print(f"[INFO] segment {args.segment}: {num_frames} frames x {NUM_CAMERAS} cameras")

    frame_info = {}
    fi_path = seg_dir / "frame_info.json"
    if fi_path.exists():
        frame_info = json.loads(fi_path.read_text())

    # --- per-camera static calibration ---
    extr_waymo = [load_extrinsics(seg_dir, c) for c in range(NUM_CAMERAS)]
    extr_opengl = [cam2vehicle_opengl(e) for e in extr_waymo]
    intr = [load_intrinsics(seg_dir, c) for c in range(NUM_CAMERAS)]

    # image size per camera, read once from frame 0's image
    from PIL import Image
    cam_wh = []
    for c in range(NUM_CAMERAS):
        img_path = seg_dir / "images" / f"000_{c}.jpg"
        with Image.open(img_path) as im:
            cam_wh.append(im.size)  # (w, h)

    # --- pass 1: compute all camera-to-world (OpenGL) matrices + mean center ---
    all_c2w = np.zeros((num_frames, NUM_CAMERAS, 4, 4), dtype=np.float64)
    ego_poses = [load_ego_pose(seg_dir, fi) for fi in range(num_frames)]
    for fi in range(num_frames):
        ego = ego_poses[fi]
        for c in range(NUM_CAMERAS):
            all_c2w[fi, c] = ego @ extr_opengl[c]

    centers = all_c2w[:, :, :3, 3].reshape(-1, 3)
    origin = centers.mean(axis=0)
    print(f"[INFO] recentering by mean camera center (segment world frame): {origin}")

    all_c2w[:, :, :3, 3] -= origin

    # --- build transforms.json frames ---
    frames = []
    for fi in range(num_frames):
        for c in range(NUM_CAMERAS):
            w, h = cam_wh[c]
            rel_cam_dir = f"{c:0{args.cam_subdir_width}d}" if args.cam_subdir_width else f"{c}"
            file_path = f"images/{rel_cam_dir}/{fi:03d}.jpg"
            frame = {
                "file_path": file_path,
                "transform_matrix": all_c2w[fi, c].tolist(),
                "fl_x": float(intr[c]["fl_x"]),
                "fl_y": float(intr[c]["fl_y"]),
                "cx": float(intr[c]["cx"]),
                "cy": float(intr[c]["cy"]),
                "w": w,
                "h": h,
                "k1": float(intr[c]["k1"]),
                "k2": float(intr[c]["k2"]),
                "k3": float(intr[c]["k3"]),
                "p1": float(intr[c]["p1"]),
                "p2": float(intr[c]["p2"]),
                "camera_id": c,
                "camera_name": CAM_NAMES[c],
                "frame_id": fi,
            }
            frames.append(frame)

            # symlink image
            src = (seg_dir / "images" / f"{fi:03d}_{c}.jpg").resolve()
            dst_dir = images_root / rel_cam_dir
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / f"{fi:03d}.jpg"
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            dst.symlink_to(src)

    # --- fuse LiDAR into an initial point cloud ---
    rng = np.random.default_rng(args.seed)
    print(
        f"[INFO] fusing LiDAR (laser_id={args.lidar_laser_id}, stride={args.lidar_stride}) "
        f"across {len(range(0, num_frames, args.lidar_stride))} frames, cap={args.max_points}"
    )
    xyz, rgb = fuse_lidar_points(
        seg_dir,
        num_frames,
        laser_id=args.lidar_laser_id,
        stride=args.lidar_stride,
        max_points=args.max_points,
        origin=origin,
        rng=rng,
    )
    ply_path = out_dir / "point_cloud.ply"
    write_ply(ply_path, xyz, rgb)
    print(f"[INFO] wrote point cloud: {ply_path} ({xyz.shape[0]} points)")

    transforms = {
        "camera_model": "OPENCV",
        "source_format": "EmerNeRF/NOTR-preprocessed Waymo Open Dataset (perception, with_camera_labels)",
        "source_segment": args.segment,
        "source_segment_dir": str(seg_dir),
        "frame_info": frame_info,
        "coordinate_system": {
            "saved_world_axes": (
                "Waymo per-segment vehicle-pose ('world'/global) frame, as produced by "
                "ego_pose/<frame>.txt (vehicle-to-world), recentered by subtracting the "
                "segment's mean camera center; NOT geodetic, arbitrary per-log origin, "
                "approximately flat/locally-ENU-like with +Z up."
            ),
            "camera_convention": "Nerfstudio/OpenGL: +X right, +Y up, +Z back; -Z is view direction",
            "source_camera_convention_assumed": (
                "Waymo native camera-sensor frame: +X forward (out of lens), +Y left, +Z up "
                "(verified against extrinsics/*.txt rotation columns vs. FRONT/FRONT_LEFT/"
                "FRONT_RIGHT/SIDE_LEFT/SIDE_RIGHT camera names)"
            ),
            "camera_axis_conversion": (
                "R_opengl = R_waymo_cam2vehicle[:3,:3] @ P, P = [[0,0,-1],[-1,0,0],[0,1,0]] "
                "(right=-Y_waymo, up=+Z_waymo, back=-X_waymo); translation unchanged; "
                "then cam2world = ego_pose(vehicle->world) @ cam2vehicle_opengl"
            ),
            "lidar_frame": (
                "lidar/<frame>.bin columns 3:5 (point xyz) are already in vehicle frame, same "
                "basis as ego_pose; world_xyz = R_ego @ vehicle_xyz + t_ego, no axis relabeling "
                "needed (points are coordinates, not a camera sub-frame basis)"
            ),
            "translation_units": "meters",
            "local_origin_source_coordinates": {
                "mode": "mean_camera_center_over_segment",
                "x": float(origin[0]), "y": float(origin[1]), "z": float(origin[2]),
            },
        },
        "cameras": {
            str(c): {
                "name": CAM_NAMES[c],
                "fl_x": float(intr[c]["fl_x"]), "fl_y": float(intr[c]["fl_y"]),
                "cx": float(intr[c]["cx"]), "cy": float(intr[c]["cy"]),
                "w": cam_wh[c][0], "h": cam_wh[c][1],
            }
            for c in range(NUM_CAMERAS)
        },
        "ply_file_path": "point_cloud.ply",
        "num_frames": num_frames,
        "num_cameras": NUM_CAMERAS,
        "frames": frames,
    }

    transforms_path = out_dir / "transforms.json"
    with open(transforms_path, "w") as f:
        json.dump(transforms, f, indent=2)
    print(f"[INFO] wrote {transforms_path} ({len(frames)} frames)")
    print(f"[DONE] City-format scene written to {out_dir}")


if __name__ == "__main__":
    main()
