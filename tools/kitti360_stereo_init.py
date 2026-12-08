#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Run FoundationStereo on a converted KITTI-360 window and fuse the point
cloud that initialises the reconstruction (no LiDAR is used).

KITTI-360's image_00/image_01 are already rectified onto a common plane
(P_rect_00/P_rect_01 share fx/fy/cx/cy; pure horizontal baseline), so the raw
pairs feed FoundationStereo directly and depth = fx * baseline / disparity in
the rectified cam0 frame.

Set FOUNDATION_STEREO_REPO to a checkout of
https://github.com/NVlabs/FoundationStereo and pass its weights with --ckpt.

Reads <scene-dir>/transforms.json (written by tools/convert_kitti360.py),
runs FoundationStereo on every TRAIN frame only (test frames are never touched so the
init cloud cannot leak held-out views), unprojects with pixel stride
--stride, caps depth at --fuse-max-depth, transforms to the recentered world
frame via the cam0 c2w already stored in transforms.json (OpenGL -> OpenCV
column flip), voxel-downsamples at --voxel, and writes
<scene-dir>/point_cloud.ply.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

if "FOUNDATION_STEREO_REPO" not in os.environ:
    raise SystemExit("set FOUNDATION_STEREO_REPO to a FoundationStereo checkout")
sys.path.insert(0, os.environ["FOUNDATION_STEREO_REPO"])
from omegaconf import OmegaConf  # noqa: E402
from core.utils.utils import InputPadder  # noqa: E402
from core.foundation_stereo import FoundationStereo  # noqa: E402


def normalize_depth_vis(depth_m: np.ndarray) -> np.ndarray:
    valid = np.isfinite(depth_m) & (depth_m > 0)
    if int(valid.sum()) < 10:
        return np.zeros((*depth_m.shape, 3), dtype=np.uint8)
    lo, hi = np.percentile(depth_m[valid], [2.0, 98.0])
    hi = max(hi, lo + 1e-6)
    norm = (np.clip((depth_m - lo) / (hi - lo), 0.0, 1.0) * 255.0).astype(np.uint8)
    norm[~valid] = 0
    return cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)


def write_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    from plyfile import PlyData, PlyElement

    vertex = np.empty(
        points.shape[0],
        dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"),
               ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
               ("red", "u1"), ("green", "u1"), ("blue", "u1")],
    )
    vertex["x"], vertex["y"], vertex["z"] = points[:, 0], points[:, 1], points[:, 2]
    vertex["nx"] = vertex["ny"] = vertex["nz"] = 0.0
    vertex["red"], vertex["green"], vertex["blue"] = colors[:, 0], colors[:, 1], colors[:, 2]
    path.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(vertex, "vertex")], text=False).write(str(path))


def voxel_downsample(xyz: np.ndarray, rgb: np.ndarray, voxel: float) -> tuple[np.ndarray, np.ndarray]:
    keys = np.floor(xyz / voxel).astype(np.int64)
    # pack 3 int21 into one int64 (coords are recentered, |coord/voxel| << 2^20)
    packed = (keys[:, 0] + (1 << 20)) | ((keys[:, 1] + (1 << 20)) << 21) | ((keys[:, 2] + (1 << 20)) << 42)
    _, first = np.unique(packed, return_index=True)
    return xyz[first], rgb[first]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scene-dir", type=Path, required=True,
                    help="City-format dir containing transforms.json (output of the converter)")
    ap.add_argument("--ckpt", type=Path, required=True, help="FoundationStereo weights (.pth)")
    ap.add_argument("--valid-iters", type=int, default=32)
    ap.add_argument("--min-depth", type=float, default=1.0)
    ap.add_argument("--fuse-max-depth", type=float, default=80.0)
    ap.add_argument("--min-disp", type=float, default=0.5)
    ap.add_argument("--stride", type=int, default=4, help="pixel stride for fusion")
    ap.add_argument("--voxel", type=float, default=0.12, help="voxel size (m) for downsampling")
    ap.add_argument("--max-points", type=int, default=8_000_000, help="hard cap after voxelization")
    ap.add_argument("--all-frames", action="store_true", help="fuse test frames too (default: train only)")
    ap.add_argument("--vis-every", type=int, default=25)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    scene = args.scene_dir
    meta = json.loads((scene / "transforms.json").read_text())
    baseline = float(meta["stereo_baseline_m"])

    # collect stereo pairs: frame_id -> {cam: frame_dict}
    by_frame: dict[int, dict[int, dict]] = {}
    for fr in meta["frames"]:
        by_frame.setdefault(int(fr["frame_id"]), {})[int(fr["camera_id"])] = fr
    frame_ids = sorted(
        f for f, cams in by_frame.items()
        if 0 in cams and 1 in cams and (args.all_frames or not cams[0].get("is_test", False))
    )
    if args.limit:
        frame_ids = frame_ids[: args.limit]
    print(f"[INFO] {len(frame_ids)} stereo pairs (train_only={not args.all_frames}), baseline={baseline:.4f} m", flush=True)

    cfg = OmegaConf.load(args.ckpt.parent / "cfg.yaml")
    if "vit_size" not in cfg:
        cfg["vit_size"] = "vitl"
    cfg["valid_iters"] = args.valid_iters
    model = FoundationStereo(OmegaConf.create(cfg))
    ckpt = torch.load(str(args.ckpt), map_location="cpu")
    print(f"[INFO] ckpt global_step={ckpt['global_step']} epoch={ckpt['epoch']}", flush=True)
    model.load_state_dict(ckpt["model"])
    model.cuda().eval()
    torch.autograd.set_grad_enabled(False)

    fused_pts, fused_rgb = [], []
    manifest_rows = []
    t0 = time.time()
    for n, fid in enumerate(frame_ids):
        fr0, fr1 = by_frame[fid][0], by_frame[fid][1]
        fx, fy, cx, cy = fr0["fl_x"], fr0["fl_y"], fr0["cx"], fr0["cy"]
        w, h = int(fr0["w"]), int(fr0["h"])

        img_l = cv2.cvtColor(cv2.imread(str(scene / fr0["file_path"])), cv2.COLOR_BGR2RGB)
        img_r = cv2.cvtColor(cv2.imread(str(scene / fr1["file_path"])), cv2.COLOR_BGR2RGB)
        assert img_l.shape[:2] == (h, w), f"{img_l.shape} vs {(h, w)}"

        t_l = torch.as_tensor(img_l).cuda().float()[None].permute(0, 3, 1, 2)
        t_r = torch.as_tensor(img_r).cuda().float()[None].permute(0, 3, 1, 2)
        padder = InputPadder(t_l.shape, divis_by=32, force_square=False)
        t_l, t_r = padder.pad(t_l, t_r)
        with torch.cuda.amp.autocast(True):
            disp = model.forward(t_l, t_r, iters=args.valid_iters, test_mode=True)
        disp = padder.unpad(disp.float()).cpu().numpy().reshape(h, w)

        xx = np.arange(w)[None].repeat(h, 0)
        invalid = (xx - disp < 0) | (disp < args.min_disp)
        depth = fx * baseline / np.where(disp > 1e-6, disp, np.nan)
        depth[invalid] = np.nan
        depth[(depth < args.min_depth) | (depth > args.fuse_max_depth)] = np.nan
        valid_frac = float(np.isfinite(depth).mean())

        vv, uu = np.nonzero(np.isfinite(depth) & ((np.arange(h)[:, None] % args.stride == 0) & (xx % args.stride == 0)))
        z = depth[vv, uu].astype(np.float64)
        pts_cam = np.column_stack([(uu - cx) / fx * z, (vv - cy) / fy * z, z])

        # OpenGL c2w from transforms.json -> OpenCV c2w (negate cols 1,2)
        c2w = np.array(fr0["transform_matrix"], dtype=np.float64)
        c2w[:3, 1:3] *= -1
        pw = pts_cam @ c2w[:3, :3].T + c2w[:3, 3]
        fused_pts.append(pw.astype(np.float32))
        fused_rgb.append(img_l[vv, uu])

        if args.vis_every and n % args.vis_every == 0:
            vis_dir = scene / "fs_vis"
            vis_dir.mkdir(exist_ok=True)
            panel = np.concatenate([cv2.cvtColor(img_l, cv2.COLOR_RGB2BGR), normalize_depth_vis(depth)], axis=0)
            cv2.imwrite(str(vis_dir / f"{fid:010d}.jpg"), panel, [cv2.IMWRITE_JPEG_QUALITY, 85])

        manifest_rows.append({
            "frame_id": fid, "valid_frac": round(valid_frac, 4),
            "median_depth_m": round(float(np.nanmedian(depth)), 3) if valid_frac > 0 else None,
            "points": int(z.shape[0]),
        })
        if (n + 1) % 10 == 0 or n == len(frame_ids) - 1:
            rate = (n + 1) / (time.time() - t0)
            print(f"[{n+1}/{len(frame_ids)}] frame {fid} valid={valid_frac:.2f} rate={rate:.2f} pair/s", flush=True)

    pts = np.concatenate(fused_pts)
    rgb = np.concatenate(fused_rgb)
    print(f"[INFO] raw fused points: {pts.shape[0]:,}", flush=True)
    pts, rgb = voxel_downsample(pts, rgb, args.voxel)
    print(f"[INFO] after voxel {args.voxel} m: {pts.shape[0]:,}", flush=True)
    if pts.shape[0] > args.max_points:
        keep = np.random.default_rng(args.seed).choice(pts.shape[0], size=args.max_points, replace=False)
        pts, rgb = pts[keep], rgb[keep]
        print(f"[INFO] random-capped to {args.max_points:,}", flush=True)

    out_ply = scene / "point_cloud.ply"
    write_ply(out_ply, pts, rgb)
    (scene / "fs_manifest.json").write_text(json.dumps({
        "model": "foundation_stereo_23-51-11",
        "ckpt": str(args.ckpt),
        "valid_iters": args.valid_iters,
        "pairs": len(frame_ids),
        "train_only": not args.all_frames,
        "stride": args.stride, "voxel_m": args.voxel,
        "min_depth": args.min_depth, "fuse_max_depth": args.fuse_max_depth,
        "fused_points": int(pts.shape[0]),
        "rows": manifest_rows,
    }, indent=2))
    print(f"[DONE] {len(frame_ids)} pairs -> {out_ply} ({pts.shape[0]:,} points)", flush=True)


if __name__ == "__main__":
    main()
