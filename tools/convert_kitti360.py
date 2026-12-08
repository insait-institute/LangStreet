#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Convert a KITTI-360 drive segment (rectified perspective stereo pair
image_00/image_01) into the "City" (Nerfstudio-style transforms.json) scene
format read by `scene/dataset_readers.py::readCityInfo`: per-frame
`transform_matrix` is camera-to-world with OpenGL camera axes (+X right, +Y up,
+Z back; -Z view direction).

KITTI-360 input (--kitti-root):
    data_2d_raw/<seq>/image_0{0,1}/data_rect/<frame:010d>.png
        Rectified perspective stereo pair, 1408x376. Both cameras are
        rectified onto a COMMON image plane (verified: P_rect_00 and
        P_rect_01 share identical fx=fy/cx/cy; P_rect_01 has an extra
        -fx*baseline term in [0,3]) => zero distortion, pure horizontal
        baseline, FoundationStereo can run on the raw pairs directly.
    <seq>/cam0_to_world.txt
        frame_idx + 16 floats: 4x4 rectified-cam0 -> world. Camera axes are
        OpenCV/COLMAP convention (+X right, +Y down, +Z forward); world is
        approximately z-up metric (verified numerically below at runtime).
    <seq>/poses.txt
        frame_idx + 12 floats: 3x4 IMU/GNSS pose -> world. Used only to
        cross-check camera poses via calib_cam_to_pose.txt + R_rect.
    calibration/perspective.txt
        P_rect_0{0,1} (3x4), R_rect_0{0,1} (3x3), S_rect_0{0,1} (w h).
    calibration/calib_cam_to_pose.txt
        image_0{0..3}: 3x4 UNRECTIFIED cam -> IMU frame.

Rectified cam1 pose: after stereo rectification both cameras share the same
rotation and image plane; cam1's optical center sits at (+baseline, 0, 0) in
rectified-cam0 coordinates (sign verified from P_rect_01[0,3] =
-fx*baseline < 0 meaning x_cam1 = x_cam0 - b). So
    cam1_to_world = cam0_to_world @ [[I, (b,0,0)], [0,1]].
This is exactly consistent with FoundationStereo's depth = fx*b/disp and is
cross-checked at runtime against the KITTI-360 devkit formula
    cam_rect_to_world = imu_to_world @ camToPose_01 @ inv(R_rect_01).

Train/test split: within the selected [start,end] frame window we take every
posed frame and alternate train/test by segment-local index (even -> train,
odd -> test), i.e. the 50% drop-rate pattern of the official KITTI-360 novel
view synthesis benchmark, applied per-frame (both stereo cameras of a test
frame are held out). The split is baked into transforms.json via per-frame
"split"/"is_test" fields, which readCityInfo honors when eval=true.

PRINCIPAL-POINT CROP (default ON): the render path builds K with cx=W/2,
cy=H/2 (gaussian_renderer/render.py), i.e. it assumes a centered principal
point, and scene/cameras.py::Camera carries only FoVx/FoVy. KITTI-360's rectified principal point (682.05, 238.77) is
~22 px / ~51 px off the 1408x376 image center, which would introduce a large
systematic reprojection error if ignored. We therefore crop every image to
the maximal window that centers the principal point (same crop for both
stereo views, so the common rectified plane and disparity relation are
untouched): 1408x376 -> 1364x274 (x in [0,1364), y in [102,376); residual
pp offset < 0.25 px). Cropped PNGs are written (no symlinks in this mode).

Output layout:
    <out>/transforms.json
    <out>/images/00/<frame:010d>.png   cropped copies (or symlinks with --no-crop)
    <out>/images/01/<frame:010d>.png
    (the initial point_cloud.ply is produced separately, see the README)
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

# OpenCV/COLMAP camera axes (+X right, +Y down, +Z fwd) -> OpenGL/Nerfstudio
# (+X right, +Y up, +Z back): negate Y and Z columns.
CV_TO_GL = np.diag([1.0, -1.0, -1.0, 1.0])


def parse_perspective(path: Path) -> dict:
    vals = {}
    for line in path.read_text().splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        try:
            vals[key.strip()] = np.array([float(x) for x in rest.split()])
        except ValueError:
            continue
    out = {}
    for cam in (0, 1):
        out[cam] = {
            "P_rect": vals[f"P_rect_{cam:02d}"].reshape(3, 4),
            "R_rect": vals[f"R_rect_{cam:02d}"].reshape(3, 3),
            "S_rect": vals[f"S_rect_{cam:02d}"].astype(int),
        }
    return out


def parse_cam_to_pose(path: Path) -> dict:
    out = {}
    for line in path.read_text().splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        m = np.array([float(x) for x in rest.split()]).reshape(3, 4)
        M = np.eye(4)
        M[:3, :4] = m
        out[key.strip()] = M
    return out


def load_cam0_to_world(path: Path) -> dict[int, np.ndarray]:
    d = np.loadtxt(path)
    return {int(r[0]): r[1:].reshape(4, 4) for r in d}


def load_imu_poses(path: Path) -> dict[int, np.ndarray]:
    d = np.loadtxt(path)
    out = {}
    for r in d:
        M = np.eye(4)
        M[:3, :4] = r[1:].reshape(3, 4)
        out[int(r[0])] = M
    return out


def rot_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kitti-root", type=Path, required=True, help="KITTI-360 root")
    ap.add_argument("--sequence", default="2013_05_28_drive_0000_sync")
    ap.add_argument("--start-frame", type=int, default=3713)
    ap.add_argument("--end-frame", type=int, default=4088, help="inclusive")
    ap.add_argument("--out-root", type=Path, required=True,
                    help="output root; the scene is written to <out-root>/seqXXXX_<start>_<end>")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-crop", dest="crop_center_pp", action="store_false", default=True,
                    help="skip the centered-principal-point crop (symlink originals; NOT "
                         "geometrically correct with the current renderer, see docstring)")
    ap.add_argument("--jobs", type=int, default=8, help="parallel workers for image cropping")
    args = ap.parse_args()

    root = args.kitti_root
    seq = args.sequence
    seq_short = "seq" + seq.split("_drive_")[1].split("_")[0]
    out_dir = args.out_root / f"{seq_short}_{args.start_frame}_{args.end_frame}"
    if out_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"{out_dir} exists; pass --overwrite")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    persp = parse_perspective(root / "calibration" / "perspective.txt")
    cam2pose = parse_cam_to_pose(root / "calibration" / "calib_cam_to_pose.txt")
    # Poses live under data_poses/<seq>/ in the official bundle layout; older
    # local copies had them directly under <root>/<seq>/. Accept both.
    pose_dir = root / "data_poses" / seq
    if not (pose_dir / "cam0_to_world.txt").exists():
        pose_dir = root / seq
    c0w = load_cam0_to_world(pose_dir / "cam0_to_world.txt")
    imu = load_imu_poses(pose_dir / "poses.txt")

    P0, P1 = persp[0]["P_rect"], persp[1]["P_rect"]
    assert np.allclose(P0[:, :3], P1[:, :3], atol=1e-6), "stereo pair not on a common rectified plane!"
    fx, fy = float(P0[0, 0]), float(P0[1, 1])
    cx, cy = float(P0[0, 2]), float(P0[1, 2])
    W, H = int(persp[0]["S_rect"][0]), int(persp[0]["S_rect"][1])
    baseline = float(-P1[0, 3] / P1[0, 0])
    print(f"[INFO] rectified intrinsics fx={fx:.3f} fy={fy:.3f} cx={cx:.3f} cy={cy:.3f} {W}x{H}, baseline={baseline:.4f} m")

    # centered-principal-point crop (see docstring)
    if args.crop_center_pp:
        Wc = 2 * int(np.floor(min(cx, W - cx)))
        Hc = 2 * int(np.floor(min(cy, H - cy)))
        x0 = int(round(cx - Wc / 2.0))
        y0 = int(round(cy - Hc / 2.0))
        cx_new, cy_new = cx - x0, cy - y0
        print(f"[INFO] centered-pp crop: x0={x0} y0={y0} -> {Wc}x{Hc}, residual pp offset "
              f"({cx_new - Wc/2.0:+.3f}, {cy_new - Hc/2.0:+.3f}) px")
    else:
        Wc, Hc, x0, y0, cx_new, cy_new = W, H, 0, 0, cx, cy

    frames_sel = sorted(f for f in c0w if args.start_frame <= f <= args.end_frame)
    if not frames_sel:
        raise ValueError("no posed frames in the selected window")
    print(f"[INFO] {len(frames_sel)} posed frames in [{args.start_frame}, {args.end_frame}]")

    # ---- runtime convention checks -------------------------------------
    # (a) devkit formula reproduces cam0_to_world
    checks = []
    for f in frames_sel[:: max(1, len(frames_sel) // 8)]:
        if f not in imu:
            continue
        A = c0w[f]
        R4 = np.eye(4)
        R4[:3, :3] = persp[0]["R_rect"]
        B = imu[f] @ cam2pose["image_00"] @ np.linalg.inv(R4)
        checks.append((rot_angle_deg(A[:3, :3], B[:3, :3]), float(np.linalg.norm(A[:3, 3] - B[:3, 3]))))
    checks = np.array(checks)
    print(f"[CHECK] cam0_to_world vs imu@camToPose00@inv(R_rect00): rot {checks[:,0].max():.4f} deg, trans {checks[:,1].max():.4f} m (max)")
    if checks[:, 0].max() > 0.5 or checks[:, 1].max() > 0.05:
        print("[WARN] devkit-formula mismatch larger than expected -- inspect conventions!", file=sys.stderr)

    # (b) world up: cam0 local +Y (down) should be ~ -Z_world on average
    ydirs = np.array([c0w[f][:3, 1] for f in frames_sel])
    print(f"[CHECK] mean cam0 +Y axis in world (expect ~(0,0,-1)): {ydirs.mean(axis=0).round(3)}")

    # (c) rectified-baseline cam1 pose vs devkit formula
    shift = np.eye(4)
    shift[0, 3] = baseline
    diffs = []
    for f in frames_sel[:: max(1, len(frames_sel) // 8)]:
        if f not in imu:
            continue
        A = c0w[f] @ shift
        R4 = np.eye(4)
        R4[:3, :3] = persp[1]["R_rect"]
        B = imu[f] @ cam2pose["image_01"] @ np.linalg.inv(R4)
        diffs.append((rot_angle_deg(A[:3, :3], B[:3, :3]), float(np.linalg.norm(A[:3, 3] - B[:3, 3]))))
    diffs = np.array(diffs)
    print(f"[CHECK] cam1 baseline-shift vs devkit formula: rot {diffs[:,0].max():.4f} deg, trans {diffs[:,1].max():.4f} m (max)")

    # ---- build poses (OpenGL c2w), recentered ---------------------------
    img_dirs = {
        0: root / "data_2d_raw" / seq / "image_00" / "data_rect",
        1: root / "data_2d_raw" / seq / "image_01" / "data_rect",
    }
    for f in frames_sel:
        for c in (0, 1):
            p = img_dirs[c] / f"{f:010d}.png"
            if not p.exists():
                raise FileNotFoundError(p)

    c2w_cv = {}  # (frame, cam) -> 4x4 OpenCV-convention cam-to-world
    for f in frames_sel:
        c2w_cv[(f, 0)] = c0w[f]
        c2w_cv[(f, 1)] = c0w[f] @ shift

    centers = np.array([c2w_cv[k][:3, 3] for k in c2w_cv])
    origin = centers.mean(axis=0)
    print(f"[INFO] recentering by mean camera center: {origin}")

    images_root = out_dir / "images"
    crop_tasks = []
    frames_json = []
    n_train = n_test = 0
    for idx, f in enumerate(frames_sel):
        is_test = (idx % 2) == 1  # 50% drop: even segment-local index -> train
        split = "test" if is_test else "train"
        n_test += is_test
        n_train += not is_test
        for c in (0, 1):
            M = c2w_cv[(f, c)].copy()
            M[:3, 3] -= origin
            c2w_gl = M @ CV_TO_GL
            name = f"{f:010d}.png"
            rel = f"images/{c:02d}/{name}"
            dst_dir = images_root / f"{c:02d}"
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / name
            if dst.is_symlink() or dst.exists():
                dst.unlink()
            src = (img_dirs[c] / name).resolve()
            if args.crop_center_pp:
                crop_tasks.append((str(src), str(dst)))
            else:
                dst.symlink_to(src)
            frames_json.append(
                {
                    "file_path": rel,
                    "transform_matrix": c2w_gl.tolist(),
                    "fl_x": fx, "fl_y": fy, "cx": float(cx_new), "cy": float(cy_new),
                    "w": Wc, "h": Hc,
                    "k1": 0.0, "k2": 0.0, "k3": 0.0, "p1": 0.0, "p2": 0.0,
                    "camera_id": c,
                    "camera_name": f"image_{c:02d}",
                    "frame_id": int(f),
                    "split": split,
                    "is_test": bool(is_test),
                }
            )

    if crop_tasks:
        import cv2
        from multiprocessing.pool import ThreadPool  # closures not picklable for Pool; cv2 releases the GIL

        def _crop_one(task: tuple) -> None:
            src, dst = task
            img = cv2.imread(src, cv2.IMREAD_UNCHANGED)
            assert img.shape[0] == H and img.shape[1] == W, (src, img.shape)
            cv2.imwrite(dst, img[y0:y0 + Hc, x0:x0 + Wc], [cv2.IMWRITE_PNG_COMPRESSION, 3])

        print(f"[INFO] cropping {len(crop_tasks)} images with {args.jobs} workers ...")
        with ThreadPool(args.jobs) as pool:
            for i, _ in enumerate(pool.imap_unordered(_crop_one, crop_tasks, chunksize=8)):
                if (i + 1) % 200 == 0:
                    print(f"  cropped {i + 1}/{len(crop_tasks)}", flush=True)

    seg_len = float(np.linalg.norm(np.diff(np.array([c0w[f][:3, 3] for f in frames_sel]), axis=0), axis=1).sum())
    transforms = {
        "camera_model": "OPENCV",
        "source_format": "KITTI-360 data_2d_raw rectified perspective stereo (image_00/image_01)",
        "source_sequence": seq,
        "frame_window": [args.start_frame, args.end_frame],
        "segment_length_m": seg_len,
        "stereo_baseline_m": baseline,
        "principal_point_crop": {
            "applied": bool(args.crop_center_pp),
            "reason": "the render path assumes cx=W/2, cy=H/2",
            "original_size": [W, H],
            "crop_x0_y0": [x0, y0],
            "cropped_size": [Wc, Hc],
            "original_cx_cy": [cx, cy],
            "cropped_cx_cy": [float(cx_new), float(cy_new)],
        },
        "coordinate_system": {
            "saved_world_axes": (
                "KITTI-360 world frame from cam0_to_world.txt (metric, approx z-up), "
                "recentered by subtracting the segment's mean camera center."
            ),
            "camera_convention": "Nerfstudio/OpenGL: +X right, +Y up, +Z back; -Z is view direction",
            "source_camera_convention": (
                "KITTI-360 rectified cam0: OpenCV/COLMAP +X right, +Y down, +Z forward; "
                "converted via right-multiplying diag(1,-1,-1,1)"
            ),
            "cam1_pose_derivation": (
                "cam1_to_world = cam0_to_world @ Trans(+baseline,0,0); exactly consistent with "
                "P_rect_01 and FoundationStereo depth = fx*baseline/disparity"
            ),
            "translation_units": "meters",
            "local_origin_source_coordinates": {
                "mode": "mean_camera_center_over_segment",
                "x": float(origin[0]), "y": float(origin[1]), "z": float(origin[2]),
            },
        },
        "split_protocol": (
            "50% frame drop within the segment (KITTI-360 NVS benchmark style): posed frames "
            "sorted, segment-local even index -> train, odd -> test; both stereo cameras of a "
            "frame share its split"
        ),
        "num_frames": len(frames_sel),
        "num_train_frames": n_train,
        "num_test_frames": n_test,
        "num_cameras": 2,
        "train_frames": [int(f) for i, f in enumerate(frames_sel) if i % 2 == 0],
        "test_frames": [int(f) for i, f in enumerate(frames_sel) if i % 2 == 1],
        "ply_file_path": "point_cloud.ply",
        "frames": frames_json,
    }
    (out_dir / "transforms.json").write_text(json.dumps(transforms, indent=2))
    print(f"[INFO] wrote {out_dir/'transforms.json'}: {len(frames_json)} cameras "
          f"({n_train} train + {n_test} test frames x 2 cams), segment length {seg_len:.0f} m")
    print(f"[DONE] {out_dir}")


if __name__ == "__main__":
    main()
