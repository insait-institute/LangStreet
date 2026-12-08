#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""2D semantic evaluation on Virtual KITTI 2.

The converter exports the ground truth as Cityscapes trainIds
(``<scene>/seg_gt_2d/<cam>/<frame>.png``, 255 = ignore). Scoring follows the
KITTI-360 evaluator: rendered class scores, arg-max over the Cityscapes class
queries, uncovered pixels predict 'sky'. Buckets: ``all_labeled`` (the number
reported in the paper) and ``held_out``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from common import (field_dir, frame_stem, load_field, load_scene, load_text_embeddings, text_bank_path,
                    render_class_scores, text_scores)
from scoring import summarize_cityscapes, write_results
from vocab import CLASS_NAMES, CLASS_QUERIES, SKY_TRAIN_ID


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-m", "--model_path", required=True)
    ap.add_argument("--field", default="base.pth", help="pack name or path")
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

    held_out = {frame_stem(v.image_path) for v in scene.getTestCameras()}
    views = {frame_stem(v.image_path): v
             for v in list(scene.getTrainCameras()) + list(scene.getTestCameras())}
    buckets = {name: np.zeros((19, 19), dtype=np.int64) for name in ("all_labeled", "held_out")}
    frames = {name: 0 for name in buckets}
    for gt_png in sorted((Path(lp.source_path) / "seg_gt_2d").glob("*/*.png")):
        stem = f"{gt_png.parent.name}_{gt_png.stem}"
        view = views.get(stem)
        if view is None:
            continue
        gt = np.asarray(Image.open(gt_png))
        H, W = gt.shape
        rendered = render_class_scores(gaussians, view, pp, iteration, sims, level, n_offsets,
                                       W, H, device)
        if rendered is None:
            pred = np.full(gt.shape, SKY_TRAIN_ID, dtype=np.uint8)
        else:
            scores, alpha = rendered
            pred = scores.argmax(-1).cpu().numpy().astype(np.uint8)
            pred[(alpha < args.sky_alpha).cpu().numpy()] = SKY_TRAIN_ID
        valid = gt != 255
        pair = (gt[valid].astype(np.int64), pred[valid].astype(np.int64))
        for name, selected in (("all_labeled", True), ("held_out", stem in held_out)):
            if selected:
                np.add.at(buckets[name], pair, 1)
                frames[name] += 1
    if frames["all_labeled"] == 0:
        raise SystemExit("[eval] no labeled frame matched the scene views")

    results = {"dataset": "vkitti2", "field": str(field_path), "frames": frames}
    for name, conf in buckets.items():
        results[name] = summarize_cityscapes(conf, CLASS_NAMES)
    out = args.out or out_dir / f"eval2d_{field_path.stem}.json"
    write_results(results, out, {name: results[name]["mIoU"] for name in buckets})


if __name__ == "__main__":
    main()
