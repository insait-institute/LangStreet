#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Virtual KITTI 2 -> City (Nerfstudio-style transforms.json) scene format.

vKITTI2 gives, per scene and variant, stereo RGB at 1242x375 with per-frame
intrinsics, world-to-camera extrinsics in the computer-vision convention
(x right, y down, z forward), ground-truth depth (uint16, centimetres,
65535 = sky/far) and class segmentation as palette PNGs.

The converter writes:
    <out>/images/<cam>/<frame:05d>.jpg          symlinks to the RGB frames
    <out>/transforms.json                       c2w in OpenGL convention,
                                                per-frame intrinsics, every
                                                8th frame marked is_test
    <out>/point_cloud.ply                       GT-depth backprojection,
                                                subsampled and capped
    <out>/seg_gt_2d/<cam>/<frame:05d>.png       Cityscapes trainIds (uint8),
                                                255 = ignore
    <out>/seg_gt_meta.json                      the class mapping used

The vKITTI2 categories map onto the Cityscapes-19 protocol as:
    Terrain->terrain, Sky->sky, Tree/Vegetation->vegetation,
    Building->building, Road->road, GuardRail->ignore (Cityscapes ignores
    guard rail), TrafficSign->traffic sign, TrafficLight->traffic light,
    Pole->pole, Misc/Undefined->ignore, Truck->truck, Car->car, Van->car.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

CLASS2TRAIN = {
    "Terrain": 9, "Sky": 10, "Tree": 8, "Vegetation": 8, "Building": 2,
    "Road": 0, "GuardRail": 255, "TrafficSign": 7, "TrafficLight": 6,
    "Pole": 5, "Misc": 255, "Truck": 14, "Car": 13, "Van": 13,
    "Undefined": 255,
}
CV2GL = np.diag([1.0, -1.0, -1.0, 1.0])  # flip y,z: OpenCV cam -> OpenGL cam


def read_table(path):
    rows = {}
    for ln in Path(path).read_text().splitlines()[1:]:
        v = ln.split()
        if len(v) < 3:
            continue
        rows[(int(v[0]), int(v[1]))] = [float(x) for x in v[2:]]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, help="e.g. Scene01")
    ap.add_argument("--variant", default="clone")
    ap.add_argument("--vkitti-root", type=Path, required=True,
                    help="Virtual KITTI 2 root containing SceneXX/")
    ap.add_argument("--out-root", type=Path, default=None,
                    help="default: <vkitti-root>/city_format")
    ap.add_argument("--max-points", type=int, default=2_000_000)
    ap.add_argument("--llffhold", type=int, default=8)
    args = ap.parse_args()

    src = args.vkitti_root / args.scene / args.variant
    out = (args.out_root or args.vkitti_root / "city_format") / f"{args.scene.lower()}_{args.variant}"
    (out / "seg_gt_2d").mkdir(parents=True, exist_ok=True)

    extr = read_table(src / "extrinsic.txt")
    intr = read_table(src / "intrinsic.txt")
    colors = {}
    for ln in (src / "colors.txt").read_text().splitlines()[1:]:
        v = ln.split()
        colors[tuple(int(x) for x in v[1:4])] = v[0]

    frames_json, pts, cols = [], [], []
    frame_ids = sorted({f for f, c in extr})
    for fi, f in enumerate(frame_ids):
        test = (fi % args.llffhold) == 0
        for cam in (0, 1):
            if (f, cam) not in extr:
                continue
            w2c = np.array(extr[(f, cam)]).reshape(4, 4)
            c2w = np.linalg.inv(w2c) @ CV2GL          # OpenGL c2w
            fx, fy, cx, cy = intr[(f, cam)]
            rgb_src = src / "frames/rgb" / f"Camera_{cam}" / f"rgb_{f:05d}.jpg"
            rel = f"images/{cam}/{f:05d}.jpg"
            dst = out / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                dst.symlink_to(rgb_src)
            im = Image.open(rgb_src)
            frames_json.append({
                "file_path": rel, "transform_matrix": c2w.tolist(),
                "fl_x": fx, "fl_y": fy, "cx": cx, "cy": cy,
                "w": im.width, "h": im.height, "is_test": bool(test),
            })
            # GT segmentation -> trainIds
            seg_rgb = np.asarray(Image.open(
                src / "frames/classSegmentation" / f"Camera_{cam}" / f"classgt_{f:05d}.png"))
            seg = np.full(seg_rgb.shape[:2], 255, np.uint8)
            for rgbk, name in colors.items():
                tid = CLASS2TRAIN.get(name, 255)
                m = (seg_rgb == np.array(rgbk, np.uint8)).all(-1)
                seg[m] = tid
            d = out / "seg_gt_2d" / str(cam)
            d.mkdir(parents=True, exist_ok=True)
            Image.fromarray(seg).save(d / f"{f:05d}.png")
            # depth backprojection for the seed cloud (train frames, cam 0)
            if cam == 0 and not test and fi % 4 == 0:
                dep = np.asarray(Image.open(
                    src / "frames/depth" / f"Camera_{cam}" / f"depth_{f:05d}.png")).astype(np.float32)
                z = dep / 100.0
                valid = (dep < 65535) & (z < 120.0)
                ys, xs = np.nonzero(valid)
                sel = np.random.RandomState(f).choice(len(ys), min(6000, len(ys)), replace=False)
                ys, xs = ys[sel], xs[sel]
                zc = z[ys, xs]
                pc = np.stack([(xs - cx) / fx * zc, (ys - cy) / fy * zc, zc, np.ones_like(zc)])
                pw = (np.linalg.inv(w2c) @ pc)[:3].T
                pts.append(pw)
                cols.append(np.asarray(im)[ys, xs])

    P = np.concatenate(pts)[: args.max_points]
    C = np.concatenate(cols)[: args.max_points]
    with open(out / "point_cloud.ply", "wb") as fh:
        fh.write(b"ply\nformat binary_little_endian 1.0\n")
        fh.write(f"element vertex {len(P)}\n".encode())
        fh.write(b"property float x\nproperty float y\nproperty float z\n")
        fh.write(b"property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        rec = np.zeros(len(P), dtype=[("xyz", "f4", 3), ("rgb", "u1", 3)])
        rec["xyz"], rec["rgb"] = P.astype(np.float32), C
        rec.tofile(fh)

    (out / "transforms.json").write_text(json.dumps(
        {"camera_model": "OPENCV", "frames": frames_json}, indent=1))
    (out / "seg_gt_meta.json").write_text(json.dumps(
        {"mapping": CLASS2TRAIN, "protocol": "Cityscapes trainIds, 255 ignore"}, indent=1))
    n_test = sum(1 for fr in frames_json if fr["is_test"])
    print(f"[vkitti2] {out.name}: {len(frames_json)} frames "
          f"({n_test} test), cloud {len(P):,} pts, GT {len(frame_ids)*2} pngs")


if __name__ == "__main__":
    main()
