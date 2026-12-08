#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""2D semantic evaluation on KITTI-360.

Class scores are rendered from the field with the reconstruction's own
responsibilities (Eq. 14), arg-maxed over the Cityscapes class queries and
compared with the official ``data_2d_semantics`` labels of camera 00, following
the conventions of kitti360scripts (labelId -> trainId with the garage / gate /
smallpole merges, ignore 255, 'bus' and 'train' not scored). Pixels the
reconstruction does not cover (alpha < ``--sky-alpha``) predict 'sky'.

Reported buckets: ``official_val`` (frames of the official validation list,
the number reported in the paper), ``all_labeled`` and ``held_out``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from common import (field_dir, frame_stem, load_field, load_scene, load_text_embeddings, text_bank_path,
                    render_class_scores, text_scores)
from scoring import summarize_cityscapes, write_results
from vocab import CLASS_NAMES, CLASS_QUERIES, KITTI360_LABELID2TRAIN, SKY_TRAIN_ID


def official_val_frames(list_path: Path, sequence: str):
    frames = set()
    for line in list_path.read_text().splitlines():
        if sequence in line:
            frames.add(line.split()[0].rsplit("/", 1)[-1].split(".")[0])
    return frames


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-m", "--model_path", required=True)
    ap.add_argument("--field", default="base.pth", help="pack name or path")
    ap.add_argument("--kitti360-root", type=Path, required=True,
                    help="KITTI-360 root containing data_2d_semantics/")
    ap.add_argument("--text-embeds", type=Path, default=None,
                    help="default: <model>/text_embeds.npz, else "
                         "<source_path>/language_features/text_embeds.npz")
    ap.add_argument("--sky-alpha", type=float, default=0.3)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    lp, op, pp, gaussians, scene, iteration = load_scene(args.model_path)
    device = "cuda"
    out_dir = field_dir(args.model_path, iteration)
    field_path = Path(args.field) if Path(args.field).is_absolute() else out_dir / args.field
    pack = load_field(field_path)
    level, n_offsets = pack["level"], int(pack["n_offsets"])
    text_path = text_bank_path(args.model_path, lp, args.text_embeds)
    sims = text_scores(pack, load_text_embeddings(text_path, CLASS_QUERIES, device), device)

    meta = json.loads((Path(lp.source_path) / "transforms.json").read_text())
    sequence = meta["source_sequence"]
    semantics = args.kitti360_root / "data_2d_semantics" / "train"
    gt_dir = semantics / sequence / "image_00" / "semantic"
    val_ids = official_val_frames(semantics / "2013_05_28_drive_val_frames.txt", sequence)
    crop = meta.get("principal_point_crop", {})
    if crop.get("applied"):
        (x0, y0), (cw, ch) = crop["crop_x0_y0"], crop["cropped_size"]
    else:
        x0, y0, cw, ch = 0, 0, meta["frames"][0]["w"], meta["frames"][0]["h"]

    held_out = {frame_stem(v.image_path) for v in scene.getTestCameras()}
    views = [v for v in list(scene.getTrainCameras()) + list(scene.getTestCameras())
             if frame_stem(v.image_path).startswith("00_")]
    buckets = {name: np.zeros((19, 19), dtype=np.int64)
               for name in ("official_val", "all_labeled", "held_out")}
    frames = {name: 0 for name in buckets}
    for view in views:
        stem = frame_stem(view.image_path)
        frame_id = stem.split("_", 1)[1]
        gt_path = gt_dir / f"{frame_id}.png"
        if not gt_path.exists():
            continue
        label = np.asarray(Image.open(gt_path))[y0:y0 + ch, x0:x0 + cw]
        gt = np.full(label.shape, 255, dtype=np.uint8)
        for label_id, train_id in KITTI360_LABELID2TRAIN.items():
            gt[label == label_id] = train_id

        rendered = render_class_scores(gaussians, view, pp, iteration, sims, level, n_offsets,
                                       cw, ch, device)
        if rendered is None:
            pred = np.full(gt.shape, SKY_TRAIN_ID, dtype=np.uint8)
        else:
            scores, alpha = rendered
            pred = scores.argmax(-1).cpu().numpy().astype(np.uint8)
            pred[(alpha < args.sky_alpha).cpu().numpy()] = SKY_TRAIN_ID

        valid = gt != 255
        pair = (gt[valid].astype(np.int64), pred[valid].astype(np.int64))
        member = {"official_val": frame_id in val_ids, "all_labeled": True,
                  "held_out": stem in held_out}
        for name, selected in member.items():
            if selected:
                np.add.at(buckets[name], pair, 1)
                frames[name] += 1
    if frames["all_labeled"] == 0:
        raise SystemExit("[eval] no labeled frame found for this window")

    results = {"dataset": "kitti360", "sequence": sequence, "field": str(field_path),
               "frames": frames}
    for name, conf in buckets.items():
        results[name] = summarize_cityscapes(conf, CLASS_NAMES)
    out = args.out or out_dir / f"eval2d_{field_path.stem}.json"
    write_results(results, out, {name: results[name]["mIoU"] for name in buckets})


if __name__ == "__main__":
    main()
