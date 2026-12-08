#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Render text queries from a language field (Eq. 14).

For each selected view this writes the RGB render and, per query, the rendered
score map  S_{v,t}(p) = sum_{n,k} w_vnk(p) <z_nk, e_t>  as a heat-map overlay
(scores are min-max normalised per image for display) plus, with
``--save-scores``, the raw maps. Queries must be present in the text bank
written by ``encode_text.py``; encoding a new bank does not rebuild the field.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from common import (REPO_ROOT, field_dir, frame_stem, load_field, load_scene,  # noqa: F401
                    load_text_embeddings, text_bank_path, render_class_scores, text_scores)
from gaussian_renderer.render import render


def heat(x: np.ndarray) -> np.ndarray:
    """[H, W] in [0, 1] -> uint8 [H, W, 3] colour map."""
    x = np.clip(x, 0.0, 1.0)
    r = np.clip(1.61 * x - 0.31, 0, 1) ** 0.8
    g = np.clip(np.sin(np.pi * np.clip(x * 1.05, 0, 1)) * 1.05, 0, 1)
    b = np.clip(1.0 - 1.4 * x, 0, 1) * np.clip(0.4 + x, 0, 1)
    return (np.stack([r, g, b], -1) * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-m", "--model_path", required=True)
    ap.add_argument("--field", default="base.pth", help="pack name or path")
    ap.add_argument("--queries", nargs="+", required=True)
    ap.add_argument("--text-embeds", type=Path, default=None,
                    help="default: <model>/text_embeds.npz, else "
                         "<source_path>/language_features/text_embeds.npz")
    ap.add_argument("--set", choices=["train", "test"], default="test")
    ap.add_argument("--max-views", type=int, default=8)
    ap.add_argument("--min-alpha", type=float, default=0.2,
                    help="pixels with less coverage keep the RGB render")
    ap.add_argument("--save-scores", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    lp, op, pp, gaussians, scene, iteration = load_scene(args.model_path)
    device = "cuda"
    fdir = field_dir(args.model_path, iteration)
    field_path = Path(args.field) if Path(args.field).is_absolute() else fdir / args.field
    pack = load_field(field_path)
    level, n_offsets = pack["level"], int(pack["n_offsets"])
    text_path = text_bank_path(args.model_path, lp, args.text_embeds)
    sims = text_scores(pack, load_text_embeddings(text_path, args.queries, device), device)

    views = scene.getTrainCameras() if args.set == "train" else scene.getTestCameras()
    if args.max_views > 0 and len(views) > args.max_views:
        keep = np.linspace(0, len(views) - 1, args.max_views).round().astype(int)
        views = [views[i] for i in sorted(set(keep.tolist()))]
    out_dir = args.out_dir or fdir / f"query_{field_path.stem}"
    out_dir.mkdir(parents=True, exist_ok=True)

    for view in views:
        stem = frame_stem(view.image_path)
        with torch.no_grad():
            pkg = render(view, gaussians, pp, torch.zeros(3, device=device), iteration, "RGB")
        rgb = (pkg["render"].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        H, W = rgb.shape[:2]
        Image.fromarray(rgb).save(out_dir / f"{stem}_rgb.png")
        rendered = render_class_scores(gaussians, view, pp, iteration, sims, level, n_offsets,
                                       W, H, device)
        if rendered is None:
            continue
        scores, alpha = rendered
        covered = (alpha > args.min_alpha).cpu().numpy()
        for qi, query in enumerate(args.queries):
            s = scores[..., qi].cpu().numpy()
            lo, hi = (s[covered].min(), s[covered].max()) if covered.any() else (0.0, 1.0)
            overlay = heat((s - lo) / max(hi - lo, 1e-6))
            overlay[~covered] = rgb[~covered]
            Image.fromarray((0.6 * overlay + 0.4 * rgb).astype(np.uint8)).save(
                out_dir / f"{stem}_{query.replace(' ', '-')}.png")
        if args.save_scores:
            np.save(out_dir / f"{stem}_scores.npy", scores.permute(2, 0, 1).half().cpu().numpy())
    print(f"[query] wrote {out_dir} ({len(views)} views, {len(args.queries)} queries)")


if __name__ == "__main__":
    main()
