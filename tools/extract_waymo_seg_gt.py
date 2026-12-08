#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Extract Waymo 2D camera-segmentation GT for one segment into city_format.

Needs the ``waymo-open-dataset`` protos, which conflict with the main
environment: run it in a separate environment (see the README).
Writes <city-root>/<segment>/seg_gt_2d/<cam>/<frame:03d>.png holding the raw
Waymo semantic id (panoptic // divisor), plus meta.json. Camera dirs 0..4 are
FRONT, FRONT_LEFT, FRONT_RIGHT, SIDE_LEFT, SIDE_RIGHT (enum value - 1); frame
index is record order, matching the converter's images/<cam>/<frame:03d>.jpg.
"""
import argparse, io, json, struct
from pathlib import Path

import numpy as np
from PIL import Image
from waymo_open_dataset import dataset_pb2
from waymo_open_dataset.protos import camera_segmentation_pb2 as cs

CLASS_NAMES = {v: n[len("TYPE_"):] for n, v in cs.CameraSegmentation.Type.items()}


def records(path):
    with open(path, "rb") as f:
        while True:
            head = f.read(8)
            if len(head) < 8:
                return
            (n,) = struct.unpack("<Q", head)
            f.read(4); payload = f.read(n); f.read(4)
            yield payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segment", required=True, help="scene index, e.g. 007")
    ap.add_argument("--raw-dir", type=Path, required=True,
                    help="directory with the raw v1.4.3 <segment_name>.tfrecord files")
    ap.add_argument("--city-root", type=Path, required=True,
                    help="output root of tools/convert_waymo.py")
    ap.add_argument("--manifest", type=Path, required=True,
                    help="CSV with scene_id,segment_name columns mapping the scene "
                         "index to the Waymo segment name")
    args = ap.parse_args()

    import csv
    seg_name = None
    with open(args.manifest) as f:
        for row in csv.DictReader(f):
            if row["scene_id"].zfill(3) == args.segment:
                seg_name = row["segment_name"]
                break
    if seg_name is None:
        raise SystemExit(f"segment {args.segment} not in manifest")
    tf = args.raw_dir / f"{seg_name}.tfrecord"
    if not tf.exists():
        raise SystemExit(f"missing tfrecord {tf} (download it first)")

    out_root = args.city_root / args.segment / "seg_gt_2d"
    labeled = {str(c): [] for c in range(5)}
    n_png = 0
    for idx, payload in enumerate(records(tf)):
        frame = dataset_pb2.Frame()
        frame.ParseFromString(payload)
        for im in frame.images:
            lab = im.camera_segmentation_label
            if not lab.panoptic_label:
                continue
            cam = str(im.name - 1)
            pano = np.array(Image.open(io.BytesIO(lab.panoptic_label)))
            sem = (pano // (lab.panoptic_label_divisor or 1000)).astype(np.uint8)
            d = out_root / cam
            d.mkdir(parents=True, exist_ok=True)
            Image.fromarray(sem).save(d / f"{idx:03d}.png")
            labeled[cam].append(f"{idx:03d}")
            n_png += 1
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "meta.json").write_text(json.dumps({
        "class_names": CLASS_NAMES, "labeled_frames": labeled,
        "source": str(tf), "segment_name": seg_name,
        "camera_dirs": {"0": "FRONT", "1": "FRONT_LEFT", "2": "FRONT_RIGHT",
                        "3": "SIDE_LEFT", "4": "SIDE_RIGHT"},
        "note": "semantic id = panoptic_label // divisor",
    }, indent=2))
    miss = sum(1 for c, ss in labeled.items() for s in ss
               if not (args.city_root / args.segment / "images" / c / f"{s}.jpg").exists())
    print(f"[{args.segment}] {seg_name}: {n_png} GT PNGs, "
          f"per-cam { {c: len(s) for c, s in labeled.items()} }, misaligned={miss}")


if __name__ == "__main__":
    main()
