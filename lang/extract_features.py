#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""2D language observations: SAM 3 mask proposals + SigLIP 2 embeddings.

For every frame of a converted scene (``<scene>/transforms.json``) this writes

    <scene>/language_features/<stem>_s.npy   int32 [1, H, W]  segment id per pixel, -1 = unobserved
    <scene>/language_features/<stem>_f.npy   fp16  [M, D]     one unit SigLIP 2 embedding per segment

and a ``meta.json`` recording the models and settings. ``<stem>`` is the image
path relative to ``images/`` with '/' replaced by '_'.

Masks are proposed by prompting SAM 3 with a street vocabulary; overlaps are
resolved by painting masks in decreasing-area order so finer segments win. A
segment's embedding averages a background-zeroed crop and a context crop.

This script needs SAM 3 and ``transformers`` (see the README); the rest of
the pipeline does not.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from vocab import PROPOSAL_VOCAB


def frame_stem(file_path: str) -> str:
    parts = Path(file_path).parts
    cut = 0
    for i, part in enumerate(parts):
        if part.startswith("images"):
            cut = i + 1
    return "_".join(parts[cut:]).rsplit(".", 1)[0]


def propose_masks(processor, state, prompts, confidence):
    """Run every concept prompt; returns a list of boolean masks [H, W]."""
    masks_out = []
    processor.set_confidence_threshold(confidence)
    for prompt in prompts:
        processor.reset_all_prompts(state)
        masks = processor.set_text_prompt(prompt=prompt, state=state).get("masks")
        if masks is None or masks.numel() == 0:
            continue
        masks = masks.detach().squeeze(1).cpu().numpy().astype(bool)
        if masks.ndim == 2:
            masks = masks[None]
        masks_out.extend(m for m in masks if m.any())
    return masks_out


def paint_segments(masks, height, width, min_area_px):
    """Decreasing-area painting: later (smaller) masks overwrite earlier ones."""
    seg = np.full((height, width), -1, dtype=np.int32)
    kept = []
    for m in sorted(masks, key=lambda m: m.sum(), reverse=True):
        if m.sum() < min_area_px:
            continue
        seg[m] = len(kept)
        kept.append(m)
    # drop segments fully overwritten by later masks
    remap = np.full(len(kept), -1, dtype=np.int32)
    final = []
    for sid in np.unique(seg):
        if sid < 0:
            continue
        remap[sid] = len(final)
        final.append(kept[sid])
    if len(final) != len(kept):
        seg = np.where(seg >= 0, remap[np.clip(seg, 0, None)], -1)
    return seg, final


class SigLIP2Encoder:
    def __init__(self, model_name: str, device: str = "cuda", batch_size: int = 32):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.torch, self.device, self.batch_size = torch, device, batch_size
        self.model = AutoModel.from_pretrained(model_name, torch_dtype=torch.float16).eval().to(device)
        self.processor = AutoProcessor.from_pretrained(model_name)

    @property
    def dim(self) -> int:
        text = self.model.config.text_config
        return int(text.projection_size if hasattr(text, "projection_size")
                   else self.model.text_model.head.out_features)

    def encode_images(self, pil_images):
        torch = self.torch
        feats = []
        for i in range(0, len(pil_images), self.batch_size):
            inputs = self.processor(images=pil_images[i:i + self.batch_size],
                                    return_tensors="pt").to(self.device)
            with torch.no_grad():
                f = self.model.get_image_features(**inputs)
            if not torch.is_tensor(f):
                pooled = getattr(f, "pooler_output", None)
                f = pooled if pooled is not None else f[0]
            feats.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu())
        return torch.cat(feats).numpy().astype(np.float16)


def crops_for_segment(image_np, mask, pad_ratio=0.15):
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    h, w = image_np.shape[:2]
    py, px = int((y1 - y0) * pad_ratio), int((x1 - x0) * pad_ratio)
    context = image_np[max(0, y0 - py):min(h, y1 + py), max(0, x0 - px):min(w, x1 + px)]
    masked = image_np.copy()
    masked[~mask] = 0
    return Image.fromarray(masked[y0:y1, x0:x1]), Image.fromarray(context)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scene-dir", type=Path, required=True,
                    help="converted scene directory with transforms.json")
    ap.add_argument("--sam3-checkpoint", type=Path, required=True)
    ap.add_argument("--siglip-model", default="google/siglip2-so400m-patch16-512")
    ap.add_argument("--out-name", default="language_features")
    ap.add_argument("--sam3-resolution", type=int, default=1008)
    ap.add_argument("--confidence", type=float, default=0.3)
    ap.add_argument("--max-side", type=int, default=1364,
                    help="images are downscaled so that max(H, W) <= this")
    ap.add_argument("--min-area-frac", type=float, default=2e-5)
    ap.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import torch
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model
    from tqdm import tqdm

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    scene = args.scene_dir.resolve()
    out_dir = scene / args.out_name
    out_dir.mkdir(exist_ok=True)
    frames = list({f["file_path"]: f for f in
                   json.loads((scene / "transforms.json").read_text())["frames"]}.values())

    sam3 = build_sam3_image_model(device=args.device, checkpoint_path=str(args.sam3_checkpoint),
                                  load_from_HF=False, compile=False)
    processor = Sam3Processor(sam3, resolution=args.sam3_resolution, device=args.device,
                              confidence_threshold=args.confidence)
    encoder = SigLIP2Encoder(args.siglip_model, device=args.device)
    (out_dir / "meta.json").write_text(json.dumps({
        "vocab": PROPOSAL_VOCAB, "siglip_model": args.siglip_model,
        "sam3_resolution": args.sam3_resolution, "confidence": args.confidence,
        "max_side": args.max_side}, indent=2))

    for frame in tqdm(frames, desc=f"SAM 3 + SigLIP 2 {scene.name}"):
        stem = frame_stem(frame["file_path"])
        f_path, s_path = out_dir / f"{stem}_f.npy", out_dir / f"{stem}_s.npy"
        if args.skip_existing and f_path.exists() and s_path.exists():
            continue
        image = Image.open(scene / frame["file_path"]).convert("RGB")
        if max(image.size) > args.max_side:
            scale = args.max_side / max(image.size)
            image = image.resize((round(image.width * scale), round(image.height * scale)),
                                 Image.Resampling.LANCZOS)
        image_np = np.asarray(image)
        H, W = image_np.shape[:2]

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                            enabled=args.device.startswith("cuda")):
            state = processor.set_image(image)
            masks = propose_masks(processor, state, PROPOSAL_VOCAB, args.confidence)
        masks = [np.asarray(Image.fromarray(m).resize((W, H), Image.Resampling.NEAREST))
                 if m.shape != (H, W) else m for m in masks]
        seg, segments = paint_segments(masks, H, W, min_area_px=args.min_area_frac * H * W)
        if not segments:
            np.save(s_path, seg[None])
            np.save(f_path, np.zeros((0, encoder.dim), dtype=np.float16))
            continue

        crops = []
        for m in segments:
            crops.extend(crops_for_segment(image_np, m))
        emb = encoder.encode_images(crops).reshape(len(segments), 2, -1).astype(np.float32).mean(axis=1)
        emb /= np.linalg.norm(emb, axis=-1, keepdims=True) + 1e-8
        np.save(s_path, seg[None].astype(np.int32))
        np.save(f_path, emb.astype(np.float16))
    print(f"[extract] {scene.name}: {len(frames)} frames -> {out_dir}")


if __name__ == "__main__":
    main()
