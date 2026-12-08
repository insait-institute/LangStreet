#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""3D semantic evaluation on KITTI-360 accumulated semantic points.

Every labelled point of the official ``data_3d_semantics`` clouds that projects
into at least one posed camera of the window (depth below ``--max-depth``) is
answered by the field through a 3D readout (see ``readout3d.py``) and scored
with the same class mapping as the 2D protocol. The evaluated point set depends
on the poses only, so it is identical for every field. Points that no address
answers count as errors.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from common import field_dir, load_field, load_scene, load_text_embeddings, text_bank_path
from readout3d import build_predictor
from scoring import summarize_cityscapes, write_results
from vocab import CLASS_NAMES, CLASS_QUERIES, KITTI360_LABELID2TRAIN

PLY_DTYPE = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                      ("red", "u1"), ("green", "u1"), ("blue", "u1"),
                      ("semantic", "<i4"), ("instance", "<i4"),
                      ("visible", "u1"), ("confidence", "<f4")])


def read_semantic_ply(path: Path):
    """KITTI-360 ``data_3d_semantics`` binary ply -> (xyz [P, 3], semantic id [P])."""
    with open(path, "rb") as f:
        header = b""
        while b"end_header" not in header:
            line = f.readline()
            if not line:
                raise SystemExit(f"malformed ply header: {path}")
            header += line
        text = header.decode("ascii", "replace")
        if "binary_little_endian" not in text:
            raise SystemExit(f"unsupported ply format: {path}")
        count = int(re.search(r"element vertex (\d+)", text).group(1))
        names = [p[1] for p in re.findall(r"property (\S+) (\S+)", text)]
        if names != list(PLY_DTYPE.names):
            raise SystemExit(f"unexpected ply properties {names}: {path}")
        arr = np.frombuffer(f.read(count * PLY_DTYPE.itemsize), dtype=PLY_DTYPE, count=count)
    xyz = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float64)
    return xyz, arr["semantic"].astype(np.int64)


def load_window_points(semantics_root: Path, meta, views, max_depth, device):
    """Labelled points of the window in the reconstruction frame: (xyz [P, 3], trainId [P])."""
    lo, hi = meta["frame_window"]
    origin = meta["coordinate_system"]["local_origin_source_coordinates"]
    offset = np.array([origin["x"], origin["y"], origin["z"]], dtype=np.float64)
    chunks = []
    for ply in sorted((semantics_root / meta["source_sequence"] / "static").glob("*.ply")):
        match = re.match(r"(\d+)_(\d+)$", ply.stem)
        if match and int(match.group(1)) <= hi and int(match.group(2)) >= lo:
            chunks.append(ply)
    if not chunks:
        raise SystemExit(f"no data_3d_semantics chunk overlaps frames [{lo}, {hi}]")
    parts = [read_semantic_ply(p) for p in chunks]
    xyz = np.concatenate([p[0] for p in parts]) - offset
    sem = np.concatenate([p[1] for p in parts])

    # consecutive chunks overlap, so points repeat
    _, unique = np.unique(np.round(xyz / 1e-3).astype(np.int64), axis=0, return_index=True)
    unique.sort()
    xyz, sem = xyz[unique], sem[unique]

    id2train = np.full(max(KITTI360_LABELID2TRAIN) + 1, 255, dtype=np.uint8)
    for label_id, train_id in KITTI360_LABELID2TRAIN.items():
        id2train[label_id] = train_id
    gt = np.where((sem >= 0) & (sem < len(id2train)),
                  id2train[np.clip(sem, 0, len(id2train) - 1)], 255)
    keep = gt != 255
    xyz, gt = xyz[keep], gt[keep].astype(np.int64)

    # region gate: the point projects into >= 1 posed camera with 0.1 < z <= max_depth
    pts = torch.from_numpy(xyz).float().to(device)
    inside = torch.zeros(pts.shape[0], dtype=torch.bool, device=device)
    for v in views:
        W, H = int(v.image_width), int(v.image_height)
        fx = W / (2 * np.tan(float(v.FoVx) * 0.5))
        fy = H / (2 * np.tan(float(v.FoVy) * 0.5))
        Rt = v.world_view_transform.transpose(0, 1).to(device)
        cam = pts @ Rt[:3, :3].T + Rt[:3, 3]
        z = cam[:, 2]
        ok = (z > 0.1) & (z <= max_depth)
        u = fx * cam[:, 0] / z.clamp(min=1e-6) + W / 2.0
        w = fy * cam[:, 1] / z.clamp(min=1e-6) + H / 2.0
        inside |= ok & (u >= 0) & (u < W) & (w >= 0) & (w < H)
    keep = inside.cpu().numpy()
    return xyz[keep], gt[keep]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-m", "--model_path", required=True)
    ap.add_argument("--field", default="base.pth", help="pack name or path")
    ap.add_argument("--kitti360-root", type=Path, required=True,
                    help="KITTI-360 root containing data_3d_semantics/")
    ap.add_argument("--text-embeds", type=Path, default=None)
    ap.add_argument("--slot-level", action="store_true",
                    help="read canonical slots instead of anchors")
    ap.add_argument("--fallback", default=None,
                    help="anchor pack answering points without a supported slot "
                         "(hierarchical readout)")
    ap.add_argument("--max-dist", type=float, default=1.0, help="readout gate in metres")
    ap.add_argument("--max-depth", type=float, default=80.0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    lp, op, pp, gaussians, scene, iteration = load_scene(args.model_path)
    device = "cuda"
    out_dir = field_dir(args.model_path, iteration)
    meta = json.loads((Path(lp.source_path) / "transforms.json").read_text())
    views = list(scene.getTrainCameras()) + list(scene.getTestCameras())
    xyz, gt = load_window_points(args.kitti360_root / "data_3d_semantics" / "train", meta,
                                 views, args.max_depth, device)
    print(f"[eval3d] {len(xyz):,} labelled points inside the posed-camera region")
    if len(xyz) == 0:
        raise SystemExit("[eval3d] no labelled point inside the window")

    field_path = Path(args.field) if Path(args.field).is_absolute() else out_dir / args.field
    pack = load_field(field_path)
    text_path = text_bank_path(args.model_path, lp, args.text_embeds)
    embeds = load_text_embeddings(text_path, CLASS_QUERIES)
    fallback = load_field(out_dir / args.fallback) if args.fallback else None
    C = len(CLASS_NAMES)
    predict = build_predictor(pack, gaussians, embeds, C, args.max_dist, args.slot_level,
                              fallback, device)

    conf = np.zeros((C, C + 1), dtype=np.int64)
    np.add.at(conf, (gt, predict(xyz)), 1)
    results = {"dataset": "kitti360", "sequence": meta["source_sequence"],
               "frame_window": meta["frame_window"], "field": str(field_path),
               "readout": {"slot_level": bool(args.slot_level and pack["level"] == "slot"),
                           "fallback": args.fallback, "max_dist_m": args.max_dist,
                           "max_depth_m": args.max_depth},
               "points": summarize_cityscapes(conf, CLASS_NAMES)}
    out = args.out or out_dir / f"eval3d_{field_path.stem}.json"
    write_results(results, out, {"mIoU": results["points"]["mIoU"],
                                 "assigned_fraction": results["points"]["assigned_fraction"]})


if __name__ == "__main__":
    main()
