# SPDX-License-Identifier: MIT
"""Confusion-matrix summaries shared by the evaluators."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from vocab import CAT_NAMES, CLASS2CAT, OFFICIAL_EXCLUDED


def _nanmean(values, select):
    return float(np.nanmean(values[select])) if select.any() else None


def summarize_cityscapes(conf, names):
    """Cityscapes-protocol summary of a [C, C] (2D) or [C, C + 1] (3D) confusion.

    In the 3D case the extra column counts ``unassigned`` points, which are
    errors. ``mIoU`` averages the classes present in the ground truth except
    'bus' and 'train', as the official KITTI-360 script does.
    """
    C = len(names)
    conf = np.asarray(conf)
    unassigned = conf[:, C] if conf.shape[1] > C else np.zeros(C, dtype=conf.dtype)
    square = conf[:, :C]
    inter = np.diag(square).astype(np.float64)
    gt_total = conf.sum(1).astype(np.float64)
    union = gt_total + square.sum(0) - inter
    present = gt_total > 0
    iou = np.where(union > 0, inter / np.maximum(union, 1), np.nan)
    acc = np.where(present, inter / np.maximum(gt_total, 1), np.nan)
    scored = present.copy()
    for train_id in OFFICIAL_EXCLUDED:
        scored[train_id] = False

    cat = np.zeros((7, 8), dtype=np.int64)
    for gi in range(C):
        for pi in range(C):
            cat[CLASS2CAT[gi], CLASS2CAT[pi]] += square[gi, pi]
        cat[CLASS2CAT[gi], 7] += unassigned[gi]
    cat_inter = np.diag(cat[:, :7]).astype(np.float64)
    cat_gt = cat.sum(1).astype(np.float64)
    cat_union = cat_gt + cat[:, :7].sum(0) - cat_inter
    cat_present = cat_gt > 0
    cat_iou = np.where(cat_union > 0, cat_inter / np.maximum(cat_union, 1), np.nan)
    return {
        "mIoU": _nanmean(iou, scored),
        "mIoU_category": _nanmean(cat_iou, cat_present),
        "mIoU_all_present": _nanmean(iou, present),
        "mAcc": _nanmean(acc, present),
        "accuracy": float(inter.sum() / max(conf.sum(), 1)),
        "assigned_fraction": float(1.0 - unassigned.sum() / max(conf.sum(), 1)),
        "samples": int(conf.sum()),
        "per_class_IoU": {names[i]: (float(iou[i]) if present[i] else None) for i in range(C)},
        "per_category_IoU": {CAT_NAMES[i]: (float(cat_iou[i]) if cat_present[i] else None)
                             for i in range(7)},
    }


def summarize_waymo(conf, names, official=False):
    """``official`` averages IoU over classes with a non-empty union (the
    deeplab2 STQuality convention), otherwise over the classes present in GT."""
    inter = np.diag(conf).astype(np.float64)
    union = conf.sum(0) + conf.sum(1) - np.diag(conf)
    gt_total = conf.sum(1).astype(np.float64)
    select = (union > 0) if official else (gt_total > 0)
    iou = np.where(union > 0, inter / np.maximum(union, 1), np.nan)
    acc = np.where(gt_total > 0, inter / np.maximum(gt_total, 1), np.nan)
    return {
        "mIoU": _nanmean(iou, select),
        "mAcc": _nanmean(acc, gt_total > 0),
        "accuracy": float(inter.sum() / max(conf.sum(), 1)),
        "per_class_IoU": {names[i]: (float(iou[i]) if select[i] else None)
                          for i in range(len(names))},
    }


def write_results(results, path: Path, headline):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2) + "\n")
    brief = {key: round(100 * value, 2) for key, value in headline.items() if value is not None}
    print(json.dumps(brief, indent=2))
    print(f"[eval] saved {path}")
