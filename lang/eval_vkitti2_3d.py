#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""3D semantic evaluation on Virtual KITTI 2.

The ground-truth depth and labels of the held-out frames are back-projected
into labelled world points, and each point is answered by the field through a
3D readout (see ``readout3d.py``). Points that no address answers count as
errors.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from common import field_dir, load_field, load_scene, load_text_embeddings, text_bank_path
from readout3d import build_predictor
from scoring import summarize_cityscapes, write_results
from vocab import CLASS_NAMES, CLASS_QUERIES


def load_heldout_points(scene_dir: Path, vkitti2_root: Path, px_stride, depth_cap):
    """Back-project held-out depth + labels: (xyz [P, 3] float32, trainId [P])."""
    frames = [f for f in json.loads((scene_dir / "transforms.json").read_text())["frames"]
              if f.get("is_test")]
    scene_name = scene_dir.name.replace("_clone", "").capitalize()     # scene01_clone -> Scene01
    points, labels = [], []
    for f in frames:
        cam, stem = Path(f["file_path"]).parts[-2], Path(f["file_path"]).stem
        depth_png = (vkitti2_root / scene_name / "clone" / "frames" / "depth" / f"Camera_{cam}"
                     / f"depth_{stem}.png")
        label_png = scene_dir / "seg_gt_2d" / cam / f"{stem}.png"
        if not (depth_png.exists() and label_png.exists()):
            continue
        depth = np.asarray(Image.open(depth_png)).astype(np.float32) / 100.0   # cm -> m
        label = np.asarray(Image.open(label_png))
        H, W = depth.shape
        ys, xs = np.mgrid[0:H:px_stride, 0:W:px_stride]
        z, lab = depth[ys, xs], label[ys, xs]
        ok = (z > 0.1) & (z < depth_cap) & (lab != 255) & (lab < 19)
        if not ok.any():
            continue
        x = (xs[ok] - f["cx"]) / f["fl_x"] * z[ok]
        y = (ys[ok] - f["cy"]) / f["fl_y"] * z[ok]
        cam_pts = np.stack([x, y, z[ok], np.ones_like(z[ok])], 1)
        c2w = np.array(f["transform_matrix"]) @ np.diag([1.0, -1.0, -1.0, 1.0])   # OpenGL -> OpenCV
        points.append((c2w @ cam_pts.T).T[:, :3].astype(np.float32))
        labels.append(lab[ok].astype(np.int64))
    if not points:
        raise SystemExit("[eval3d] no labelled held-out point found")
    return np.concatenate(points), np.concatenate(labels), len(points)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-m", "--model_path", required=True)
    ap.add_argument("--field", default="base.pth", help="pack name or path")
    ap.add_argument("--vkitti2-root", type=Path, default=None,
                    help="raw Virtual KITTI 2 root with SceneXX/clone/frames/depth "
                         "(default: two levels above the converted scene)")
    ap.add_argument("--text-embeds", type=Path, default=None)
    ap.add_argument("--slot-level", action="store_true",
                    help="read canonical slots instead of anchors")
    ap.add_argument("--fallback", default=None,
                    help="anchor pack answering points without a supported slot "
                         "(hierarchical readout)")
    ap.add_argument("--max-dist", type=float, default=0.5, help="readout gate in metres")
    ap.add_argument("--px-stride", type=int, default=4)
    ap.add_argument("--depth-cap", type=float, default=80.0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    lp, op, pp, gaussians, scene, iteration = load_scene(args.model_path)
    device = "cuda"
    out_dir = field_dir(args.model_path, iteration)
    scene_dir = Path(lp.source_path)
    xyz, gt, n_frames = load_heldout_points(scene_dir, args.vkitti2_root or scene_dir.parent.parent,
                                            args.px_stride, args.depth_cap)
    print(f"[eval3d] {len(xyz):,} labelled points from {n_frames} held-out frames")

    field_path = Path(args.field) if Path(args.field).is_absolute() else out_dir / args.field
    pack = load_field(field_path)
    text_path = text_bank_path(args.model_path, lp, args.text_embeds)
    embeds = load_text_embeddings(text_path, CLASS_QUERIES)
    fallback = load_field(out_dir / args.fallback) if args.fallback else None
    C = len(CLASS_NAMES)
    predict = build_predictor(pack, gaussians, embeds, C, args.max_dist, args.slot_level,
                              fallback, device)

    conf = np.zeros((C, C + 1), dtype=np.int64)
    block = 2_000_000
    for s in range(0, len(xyz), block):
        np.add.at(conf, (gt[s:s + block], predict(xyz[s:s + block])), 1)
    results = {"dataset": "vkitti2", "field": str(field_path),
               "readout": {"slot_level": bool(args.slot_level and pack["level"] == "slot"),
                           "fallback": args.fallback, "max_dist_m": args.max_dist,
                           "px_stride": args.px_stride, "depth_cap_m": args.depth_cap},
               "points": summarize_cityscapes(conf, CLASS_NAMES)}
    out = args.out or out_dir / f"eval3d_{field_path.stem}.json"
    write_results(results, out, {"mIoU": results["points"]["mIoU"],
                                 "assigned_fraction": results["points"]["assigned_fraction"]})


if __name__ == "__main__":
    main()
