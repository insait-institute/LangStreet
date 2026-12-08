#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""2D semantic evaluation on Waymo camera segmentation.

Uses the labels exported by ``tools/extract_waymo_seg_gt.py``
(``<scene>/seg_gt_2d/<cam>/<frame>.png``, raw Waymo semantic ids, all five
cameras). Class scores are rendered from the field and arg-maxed over the text
queries; uncovered pixels predict 'sky'.

Two class sets are reported: ``official_28``, every class except UNDEFINED,
averaged over classes with a non-empty union (the number reported in the
paper), and ``subset_17``, the classes with a crisp open-vocabulary phrasing.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from common import (field_dir, frame_stem, load_field, load_scene, load_text_embeddings, text_bank_path,
                    render_class_scores, text_scores)
from scoring import summarize_waymo, write_results
from vocab import (WAYMO_OFFICIAL_IDS, WAYMO_OFFICIAL_NAMES, WAYMO_OFFICIAL_QUERY,
                   WAYMO_SUBSET_QUERIES, WAYMO_SUBSET_QUERY)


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

    official_queries = [WAYMO_OFFICIAL_QUERY[i] for i in WAYMO_OFFICIAL_IDS]
    queries = list(dict.fromkeys(WAYMO_SUBSET_QUERIES + official_queries))
    text_path = text_bank_path(args.model_path, lp, args.text_embeds)
    sims = text_scores(pack, load_text_embeddings(text_path, queries, device), device)
    subset_cols = torch.tensor([queries.index(q) for q in WAYMO_SUBSET_QUERIES], device=device)
    official_cols = torch.tensor([queries.index(q) for q in official_queries], device=device)

    subset_map = np.full(256, 255, dtype=np.uint8)
    for waymo_id, query in WAYMO_SUBSET_QUERY.items():
        if query is not None:
            subset_map[waymo_id] = WAYMO_SUBSET_QUERIES.index(query)
    official_map = np.full(256, 255, dtype=np.uint8)
    for index, waymo_id in enumerate(WAYMO_OFFICIAL_IDS):
        official_map[waymo_id] = index
    sky_subset, sky_official = WAYMO_SUBSET_QUERIES.index("sky"), WAYMO_OFFICIAL_IDS.index(25)

    held_out = {frame_stem(v.image_path) for v in scene.getTestCameras()}
    views = {frame_stem(v.image_path): v
             for v in list(scene.getTrainCameras()) + list(scene.getTestCameras())}
    Q, QO = len(WAYMO_SUBSET_QUERIES), len(WAYMO_OFFICIAL_IDS)
    names = ("all_labeled", "held_out")
    subset_conf = {n: np.zeros((Q, Q), dtype=np.int64) for n in names}
    official_conf = {n: np.zeros((QO, QO), dtype=np.int64) for n in names}
    frames = {n: 0 for n in names}

    def update(conf, gt, pred):
        valid = gt != 255
        np.add.at(conf, (gt[valid].astype(np.int64), pred[valid].astype(np.int64)), 1)

    for gt_png in sorted((Path(lp.source_path) / "seg_gt_2d").glob("*/*.png")):
        stem = f"{gt_png.parent.name}_{gt_png.stem}"
        view = views.get(stem)
        if view is None:
            continue
        raw = np.asarray(Image.open(gt_png))
        H, W = raw.shape
        rendered = render_class_scores(gaussians, view, pp, iteration, sims, level, n_offsets,
                                       W, H, device)
        if rendered is None:
            pred = np.full(raw.shape, sky_subset, dtype=np.uint8)
            pred_official = np.full(raw.shape, sky_official, dtype=np.uint8)
        else:
            scores, alpha = rendered
            uncovered = (alpha < args.sky_alpha).cpu().numpy()
            pred = scores[..., subset_cols].argmax(-1).cpu().numpy().astype(np.uint8)
            pred[uncovered] = sky_subset
            pred_official = scores[..., official_cols].argmax(-1).cpu().numpy().astype(np.uint8)
            pred_official[uncovered] = sky_official
        for name, selected in (("all_labeled", True), ("held_out", stem in held_out)):
            if selected:
                update(subset_conf[name], subset_map[raw], pred)
                update(official_conf[name], official_map[raw], pred_official)
                frames[name] += 1
    if frames["all_labeled"] == 0:
        raise SystemExit("[eval] no labeled frame matched the scene views")

    results = {
        "dataset": "waymo", "field": str(field_path), "frames": frames,
        "subset_17": {n: summarize_waymo(subset_conf[n], WAYMO_SUBSET_QUERIES) for n in names},
        "official_28": {n: summarize_waymo(official_conf[n], WAYMO_OFFICIAL_NAMES, official=True)
                        for n in names},
    }
    out = args.out or out_dir / f"eval2d_{field_path.stem}.json"
    write_results(results, out, {
        "official_28": results["official_28"]["all_labeled"]["mIoU"],
        "subset_17": results["subset_17"]["all_labeled"]["mIoU"]})


if __name__ == "__main__":
    main()
