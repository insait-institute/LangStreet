#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate SAM 3 sky and car masks for one converted scene.

Writes concept masks next to the images:
- sky_masks: white pixels are sky.
- car_masks: white pixels are cars.

With --update-transforms (default) transforms.json is updated so that the
reconstruction reads the sky masks (used by ``use_sky_mask_for_loss``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter


def concept_mask_rel(file_path: str, folder_name: str) -> Path:
    image_rel = Path(file_path)
    parts = image_rel.parts
    if parts and parts[0] == "images":
        image_rel = Path(*parts[1:])
    return Path(folder_name) / image_rel.with_suffix(".png")


def unique_frames(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out = []
    for frame in frames:
        file_path = frame["file_path"]
        if file_path in seen:
            continue
        seen.add(file_path)
        out.append(frame)
    return out


def dilate_mask(mask: np.ndarray, pixels: int) -> np.ndarray:
    if pixels <= 0 or not mask.any():
        return mask
    image = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
    image = image.filter(ImageFilter.MaxFilter(size=pixels * 2 + 1))
    return np.asarray(image) > 0


def save_mask(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(path)


def load_existing_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    if not path.exists():
        return np.zeros(shape, dtype=bool)
    image = Image.open(path).convert("L")
    expected_size = (shape[1], shape[0])
    if image.size != expected_size:
        image = image.resize(expected_size, Image.Resampling.NEAREST)
    return np.asarray(image) > 127


def update_transforms(args: argparse.Namespace, data: dict[str, Any]) -> None:
    transforms_path = args.scene_dir / "transforms.json"
    if args.backup_transforms:
        backup = args.scene_dir / "transforms_before_sam3_sky_car_masks.json"
        if not backup.exists():
            backup.write_text(json.dumps(data, indent=2))

    for frame in data["frames"]:
        sky_rel = concept_mask_rel(frame["file_path"], args.sky_folder_name)
        car_rel = concept_mask_rel(frame["file_path"], args.car_folder_name)
        frame["mask_path"] = sky_rel.as_posix()
        frame["sky_mask"] = True
        frame["sky_mask_path"] = sky_rel.as_posix()
        frame["car_mask_path"] = car_rel.as_posix()

    data["sky_mask"] = True
    data["sky_masking"] = {
        "model": "sam3",
        "checkpoint_path": str(args.checkpoint_path) if args.checkpoint_path else None,
        "prompts": args.sky_prompts,
        "folder": args.sky_folder_name,
        "mask_semantics": "white pixels are sky; dataparser inverts because sky_mask=true",
        "confidence_threshold": args.sky_confidence_threshold,
        "dilate_pixels": args.sky_dilate_pixels,
        "union_existing": args.union_existing_sky,
    }
    data["car_masking"] = {
        "model": "sam3",
        "checkpoint_path": str(args.checkpoint_path) if args.checkpoint_path else None,
        "prompts": args.car_prompts,
        "folder": args.car_folder_name,
        "mask_semantics": "white pixels are cars",
        "confidence_threshold": args.car_confidence_threshold,
        "dilate_pixels": args.car_dilate_pixels,
    }
    transforms_path.write_text(json.dumps(data, indent=2))
    print(f"[transforms] updated {transforms_path}")


def union_prompt_masks(
    processor: Any,
    state: dict[str, Any],
    prompts: list[str],
    confidence_threshold: float,
) -> tuple[np.ndarray, dict[str, list[float]]]:
    height = int(state["original_height"])
    width = int(state["original_width"])
    union = np.zeros((height, width), dtype=bool)
    prompt_scores: dict[str, list[float]] = {}

    processor.set_confidence_threshold(confidence_threshold)
    for prompt in prompts:
        processor.reset_all_prompts(state)
        output = processor.set_text_prompt(prompt=prompt, state=state)
        masks = output.get("masks")
        scores = output.get("scores")
        if masks is not None and masks.numel() > 0:
            mask_np = masks.detach().squeeze(1).cpu().numpy().astype(bool)
            if mask_np.ndim == 2:
                union |= mask_np
            else:
                union |= mask_np.any(axis=0)
        if scores is not None and scores.numel() > 0:
            prompt_scores[prompt] = [float(value) for value in scores.detach().cpu().tolist()]
        else:
            prompt_scores[prompt] = []

    return union, prompt_scores


def generate_masks(args: argparse.Namespace, data: dict[str, Any]) -> None:
    import torch
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model
    from tqdm import tqdm

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    checkpoint_path = str(args.checkpoint_path) if args.checkpoint_path else None
    model = build_sam3_image_model(
        device=args.device,
        checkpoint_path=checkpoint_path,
        load_from_HF=checkpoint_path is None,
        compile=False,
    )
    processor = Sam3Processor(
        model,
        resolution=args.resolution,
        device=args.device,
        confidence_threshold=args.confidence_threshold,
    )

    records = unique_frames(data["frames"])
    stats_path = args.scene_dir / "sam3_sky_car_mask_stats.jsonl"
    processed = 0
    skipped = 0
    with stats_path.open("a") as stats_file:
        for frame in tqdm(records, desc=f"sam3 masks {args.scene_dir.name}"):
            image_path = args.scene_dir / frame["file_path"]
            sky_path = args.scene_dir / concept_mask_rel(frame["file_path"], args.sky_folder_name)
            car_path = args.scene_dir / concept_mask_rel(frame["file_path"], args.car_folder_name)
            if args.skip_existing and sky_path.exists() and car_path.exists():
                skipped += 1
                continue

            image = Image.open(image_path).convert("RGB")
            autocast_enabled = args.device.startswith("cuda") and args.use_bfloat16
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=autocast_enabled):
                state = processor.set_image(image)
                sky_mask, sky_scores = union_prompt_masks(
                    processor, state, args.sky_prompts, args.sky_confidence_threshold
                )
                car_mask, car_scores = union_prompt_masks(
                    processor, state, args.car_prompts, args.car_confidence_threshold
                )

            sky_mask = dilate_mask(sky_mask, args.sky_dilate_pixels)
            car_mask = dilate_mask(car_mask, args.car_dilate_pixels)
            if args.union_existing_sky:
                sky_mask |= load_existing_mask(sky_path, sky_mask.shape)
            save_mask(sky_mask, sky_path)
            save_mask(car_mask, car_path)
            processed += 1

            stats_file.write(
                json.dumps(
                    {
                        "file_path": frame["file_path"],
                        "sky_mask_path": str(sky_path),
                        "car_mask_path": str(car_path),
                        "sky_fraction": float(sky_mask.mean()),
                        "car_fraction": float(car_mask.mean()),
                        "sky_scores": sky_scores,
                        "car_scores": car_scores,
                    }
                )
                + "\n"
            )
            stats_file.flush()

    print(f"[masks] processed={processed} skipped={skipped} stats={stats_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--sky-folder-name", default="sky_masks")
    parser.add_argument("--car-folder-name", default="car_masks")
    parser.add_argument("--sky-prompts", nargs="+", default=["sky"])
    parser.add_argument("--car-prompts", nargs="+", default=["car", "cars"])
    parser.add_argument("--confidence-threshold", type=float, default=0.35)
    parser.add_argument("--sky-confidence-threshold", type=float, default=None)
    parser.add_argument("--car-confidence-threshold", type=float, default=None)
    parser.add_argument("--sky-dilate-pixels", type=int, default=3)
    parser.add_argument("--car-dilate-pixels", type=int, default=2)
    parser.add_argument("--resolution", type=int, default=1008)
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--use-bfloat16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--union-existing-sky", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--update-transforms", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--backup-transforms", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.sky_confidence_threshold is None:
        args.sky_confidence_threshold = args.confidence_threshold
    if args.car_confidence_threshold is None:
        args.car_confidence_threshold = args.confidence_threshold
    args.scene_dir = args.scene_dir.resolve()
    transforms_path = args.scene_dir / "transforms.json"
    data = json.loads(transforms_path.read_text())
    generate_masks(args, data)
    if args.update_transforms:
        update_transforms(args, data)


if __name__ == "__main__":
    main()
