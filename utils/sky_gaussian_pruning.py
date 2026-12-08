from __future__ import annotations

import json
import math
import os
import re
import shutil
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


def _camera_id_from_path(image_path: str) -> str:
    parts = Path(image_path).parts
    # Camera-id folder is the immediate parent of the image file
    # (".../<cam>/image.<pose>.ext"); true for both the chunk-local
    # "images/<cam>/" convention and whole-scene datasets that rewrite
    # file_path to "images_tonemapped/<scene>/<cam>/" (where "images"-exact-
    # match would land on the scene id instead of the camera id).
    if len(parts) >= 2 and re.fullmatch(r"\d{2}", parts[-2]):
        return parts[-2]
    for idx, part in enumerate(parts):
        if part == "images" and idx + 1 < len(parts):
            return parts[idx + 1]
    return ""


def _frame_number(image_path: str) -> int:
    digits = "".join(ch for ch in Path(image_path).stem if ch.isdigit())
    return int(digits) if digits else 0


def select_pruning_cameras(
    train_cameras: list,
    test_cameras: list,
    split: str = "all",
    camera_ids: Iterable[str] | None = None,
    view_stride: int = 1,
    max_views: int = 0,
) -> list:
    if split == "train":
        views = list(train_cameras)
    elif split == "test":
        views = list(test_cameras)
    elif split == "all":
        views = list(test_cameras) + list(train_cameras)
    else:
        raise ValueError(f"Unsupported camera split: {split}")

    requested_ids = set(camera_ids) if camera_ids else None
    if requested_ids:
        views = [view for view in views if _camera_id_from_path(getattr(view, "image_path", "")) in requested_ids]

    views.sort(key=lambda view: (_frame_number(getattr(view, "image_path", "")), _camera_id_from_path(getattr(view, "image_path", "")), getattr(view, "image_path", "")))
    stride = max(1, int(view_stride))
    views = views[::stride]
    if max_views and max_views > 0 and len(views) > max_views:
        indices = np.linspace(0, len(views) - 1, max_views).round().astype(np.int64)
        views = [views[int(idx)] for idx in sorted(set(indices.tolist()))]
    return views


def generated_candidate_ids(gaussians, visible_mask: torch.Tensor, selection_mask: torch.Tensor | None) -> torch.Tensor:
    n_offsets = int(getattr(gaussians, "n_offsets", 1))
    visible_anchor_ids = torch.nonzero(visible_mask, as_tuple=False).squeeze(1).long()
    if n_offsets <= 1:
        candidate_ids = visible_anchor_ids
    else:
        offset_ids = torch.arange(n_offsets, device=visible_anchor_ids.device, dtype=torch.long)
        candidate_ids = (visible_anchor_ids[:, None] * n_offsets + offset_ids[None, :]).reshape(-1)
    if selection_mask is not None:
        candidate_ids = candidate_ids[selection_mask.reshape(-1).bool()]
    return candidate_ids


def sky_mask_for_view(view, device: torch.device, height: int, width: int, mask_attr: str = "sky_mask") -> torch.Tensor | None:
    sky_mask = getattr(view, mask_attr, None)
    if sky_mask is None:
        return None
    sky_mask = sky_mask.to(device=device, dtype=torch.float32)
    if sky_mask.ndim == 3:
        sky_mask = sky_mask[None]
    if tuple(sky_mask.shape[-2:]) != (height, width):
        sky_mask = F.interpolate(sky_mask, size=(height, width), mode="nearest")
    return sky_mask.squeeze().clamp(0.0, 1.0)


def footprint_sky_stats(
    means2d: torch.Tensor,
    radii: torch.Tensor,
    visible: torch.Tensor,
    sky_mask: torch.Tensor,
    radius_scale: float,
    min_radius_px: float,
    max_radius_px: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    height, width = sky_mask.shape
    means2d = means2d.reshape(-1, 2)
    radii = radii.reshape(-1).float()
    visible = visible.reshape(-1).bool()

    radius = radii * float(radius_scale)
    if max_radius_px > 0:
        radius = radius.clamp(max=float(max_radius_px))
    valid = (
        visible
        & torch.isfinite(means2d).all(dim=1)
        & torch.isfinite(radius)
        & (radius >= float(min_radius_px))
    )
    if not valid.any():
        empty_i = torch.empty(0, device=sky_mask.device, dtype=torch.long)
        empty_f = torch.empty(0, device=sky_mask.device, dtype=torch.float32)
        return empty_i, empty_f, empty_f

    idx = torch.nonzero(valid, as_tuple=False).squeeze(1)
    xy = means2d[idx]
    r = radius[idx]
    x0 = torch.floor(xy[:, 0] - r).long().clamp(0, width)
    y0 = torch.floor(xy[:, 1] - r).long().clamp(0, height)
    x1 = torch.ceil(xy[:, 0] + r + 1.0).long().clamp(0, width)
    y1 = torch.ceil(xy[:, 1] + r + 1.0).long().clamp(0, height)
    area = ((x1 - x0).clamp_min(0) * (y1 - y0).clamp_min(0)).float()
    valid_area = area > 0
    if not valid_area.any():
        empty_i = torch.empty(0, device=sky_mask.device, dtype=torch.long)
        empty_f = torch.empty(0, device=sky_mask.device, dtype=torch.float32)
        return empty_i, empty_f, empty_f

    idx = idx[valid_area]
    x0 = x0[valid_area]
    y0 = y0[valid_area]
    x1 = x1[valid_area]
    y1 = y1[valid_area]
    area = area[valid_area]

    integral = F.pad(sky_mask.cumsum(dim=0).cumsum(dim=1), (1, 0, 1, 0))
    sky_sum = integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]
    return idx, sky_sum.float(), area.float()


def _index_add(target: torch.Tensor, index: torch.Tensor, values: torch.Tensor) -> None:
    if index.numel() > 0:
        target.index_add_(0, index.long(), values.to(device=target.device, dtype=target.dtype))


def accumulate_sky_pruning_stats(
    views: list,
    gaussians,
    render_func,
    pipe,
    background: torch.Tensor,
    iteration: int,
    render_mode: str,
    *,
    radius_scale: float = 1.0,
    min_radius_px: float = 1.0,
    max_radius_px: float = 64.0,
    contribution_records_path: Path | None = None,
    max_contribution_records: int = 500000,
    mask_attr: str = "sky_mask",
    per_view_hit_threshold: float = 0.3,
) -> dict:
    device = gaussians.get_anchor.device
    n_anchors = int(gaussians.get_anchor.shape[0])
    n_offsets = int(getattr(gaussians, "n_offsets", 1))
    n_candidates = n_anchors * n_offsets
    candidate_sky_area = torch.zeros(n_candidates, device=device, dtype=torch.float32)
    candidate_footprint_area = torch.zeros(n_candidates, device=device, dtype=torch.float32)
    candidate_observations = torch.zeros(n_candidates, device=device, dtype=torch.float32)
    # Aggregate ratio (sky_area / footprint_area, summed over ALL observations)
    # is the right signal for a class that's coherent across most views (sky).
    # A transient/moving object only covers a given anchor's footprint in the
    # handful of frames it actually occupied that 3D location; diluted across
    # dozens of clean observations the aggregate ratio never clears a
    # meaningful threshold even for real hits. Track the max single-view
    # overlap fraction and how many views hit it instead.
    candidate_max_ratio = torch.zeros(n_candidates, device=device, dtype=torch.float32)
    candidate_hit_count = torch.zeros(n_candidates, device=device, dtype=torch.float32)

    record_f = None
    records_written = 0
    if contribution_records_path is not None:
        contribution_records_path.parent.mkdir(parents=True, exist_ok=True)
        record_f = contribution_records_path.open("w", encoding="utf8")

    view_records = []
    with torch.no_grad():
        for view in tqdm(views, desc="Accumulating sky Gaussian footprints"):
            render_pkg = render_func(view, gaussians, pipe, background, iteration, render_mode)
            sky_mask = sky_mask_for_view(
                view,
                device=device,
                height=int(view.image_height),
                width=int(view.image_width),
                mask_attr=mask_attr,
            )
            if sky_mask is None:
                continue

            candidate_ids = generated_candidate_ids(
                gaussians,
                render_pkg["visible_mask"].detach().bool(),
                render_pkg.get("selection_mask"),
            )
            visible = render_pkg["visibility_filter"].detach().bool()
            radii = render_pkg.get("radii")
            if radii is None:
                raise RuntimeError("render package does not include radii; update gaussian_renderer/render.py")
            means2d = render_pkg["viewspace_points"].detach().squeeze(0)
            local_idx, sky_sum, area = footprint_sky_stats(
                means2d,
                radii.detach(),
                visible,
                sky_mask,
                radius_scale=radius_scale,
                min_radius_px=min_radius_px,
                max_radius_px=max_radius_px,
            )
            if local_idx.numel() == 0:
                view_records.append(
                    {
                        "image_path": getattr(view, "image_path", ""),
                        "camera_id": _camera_id_from_path(getattr(view, "image_path", "")),
                        "footprints": 0,
                        "mean_sky_fraction": 0.0,
                    }
                )
                continue

            selected_candidate_ids = candidate_ids[local_idx]
            _index_add(candidate_sky_area, selected_candidate_ids, sky_sum)
            _index_add(candidate_footprint_area, selected_candidate_ids, area)
            _index_add(candidate_observations, selected_candidate_ids, torch.ones_like(area))

            sky_fraction = sky_sum / area.clamp_min(1.0)
            candidate_max_ratio.scatter_reduce_(
                0, selected_candidate_ids.long(),
                sky_fraction.to(device=candidate_max_ratio.device, dtype=candidate_max_ratio.dtype),
                reduce="amax", include_self=True,
            )
            hit = sky_fraction >= float(per_view_hit_threshold)
            if hit.any():
                _index_add(candidate_hit_count, selected_candidate_ids[hit], torch.ones_like(sky_fraction[hit]))
            view_records.append(
                {
                    "image_path": getattr(view, "image_path", ""),
                    "camera_id": _camera_id_from_path(getattr(view, "image_path", "")),
                    "footprints": int(local_idx.numel()),
                    "mean_sky_fraction": float(sky_fraction.mean().item()),
                }
            )

            if record_f is not None and records_written < max_contribution_records:
                xy = means2d[local_idx].detach().cpu().numpy()
                radii_np = radii[local_idx].detach().cpu().numpy()
                cand_np = selected_candidate_ids.detach().cpu().numpy()
                frac_np = sky_fraction.detach().cpu().numpy()
                remaining = max_contribution_records - records_written
                for candidate_id, center, radius, frac in zip(cand_np[:remaining], xy[:remaining], radii_np[:remaining], frac_np[:remaining]):
                    anchor_id = int(candidate_id) // n_offsets
                    offset_id = int(candidate_id) % n_offsets
                    record_f.write(
                        json.dumps(
                            {
                                "image_path": getattr(view, "image_path", ""),
                                "camera_id": _camera_id_from_path(getattr(view, "image_path", "")),
                                "candidate_id": int(candidate_id),
                                "anchor_id": anchor_id,
                                "offset_id": offset_id,
                                "x": float(center[0]),
                                "y": float(center[1]),
                                "radius_px": float(radius),
                                "sky_fraction": float(frac),
                            }
                        )
                        + "\n"
                    )
                    records_written += 1
                    if records_written >= max_contribution_records:
                        break

            for key in ("render", "viewspace_points", "visibility_filter", "radii", "visible_mask", "selection_mask"):
                if key in render_pkg:
                    del render_pkg[key]
            torch.cuda.empty_cache()

    if record_f is not None:
        record_f.close()

    candidate_ratio = candidate_sky_area / candidate_footprint_area.clamp_min(1.0)
    anchor_sky_area = candidate_sky_area.reshape(n_anchors, n_offsets).sum(dim=1)
    anchor_footprint_area = candidate_footprint_area.reshape(n_anchors, n_offsets).sum(dim=1)
    anchor_observations = candidate_observations.reshape(n_anchors, n_offsets).sum(dim=1)
    anchor_ratio = anchor_sky_area / anchor_footprint_area.clamp_min(1.0)
    anchor_max_ratio = candidate_max_ratio.reshape(n_anchors, n_offsets).amax(dim=1)
    anchor_hit_count = candidate_hit_count.reshape(n_anchors, n_offsets).sum(dim=1)

    return {
        "n_anchors": n_anchors,
        "n_offsets": n_offsets,
        "n_candidates": n_candidates,
        "candidate_sky_area": candidate_sky_area,
        "candidate_footprint_area": candidate_footprint_area,
        "candidate_observations": candidate_observations,
        "candidate_sky_ratio": candidate_ratio,
        "candidate_max_ratio": candidate_max_ratio,
        "candidate_hit_count": candidate_hit_count,
        "anchor_sky_area": anchor_sky_area,
        "anchor_footprint_area": anchor_footprint_area,
        "anchor_observations": anchor_observations,
        "anchor_sky_ratio": anchor_ratio,
        "anchor_max_ratio": anchor_max_ratio,
        "anchor_hit_count": anchor_hit_count,
        "views": view_records,
        "contribution_records": str(contribution_records_path) if contribution_records_path else "",
        "contribution_records_written": records_written,
    }


def sky_prune_mask(
    stats: dict,
    *,
    sky_ratio_threshold: float = 0.8,
    min_observations: int = 3,
    min_footprint_area: float = 32.0,
    max_prune_fraction: float = 0.25,
) -> torch.Tensor:
    ratio = stats["anchor_sky_ratio"]
    observations = stats["anchor_observations"]
    area = stats["anchor_footprint_area"]
    mask = (ratio >= float(sky_ratio_threshold)) & (observations >= int(min_observations)) & (area >= float(min_footprint_area))
    if max_prune_fraction > 0 and mask.any():
        max_prune = int(max(1, math.floor(mask.numel() * float(max_prune_fraction))))
        if int(mask.sum().item()) > max_prune:
            idx = torch.nonzero(mask, as_tuple=False).squeeze(1)
            selected = torch.topk(ratio[idx], k=max_prune, largest=True).indices
            capped = torch.zeros_like(mask)
            capped[idx[selected]] = True
            mask = capped
    return mask


def dynamic_prune_mask(
    stats: dict,
    *,
    max_ratio_threshold: float = 0.5,
    min_hits: int = 1,
    min_footprint_area: float = 16.0,
    max_prune_fraction: float = 0.05,
) -> torch.Tensor:
    max_ratio = stats["anchor_max_ratio"]
    hits = stats["anchor_hit_count"]
    area = stats["anchor_footprint_area"]
    mask = (max_ratio >= float(max_ratio_threshold)) & (hits >= int(min_hits)) & (area >= float(min_footprint_area))
    if max_prune_fraction > 0 and mask.any():
        max_prune = int(max(1, math.floor(mask.numel() * float(max_prune_fraction))))
        if int(mask.sum().item()) > max_prune:
            idx = torch.nonzero(mask, as_tuple=False).squeeze(1)
            selected = torch.topk(max_ratio[idx], k=max_prune, largest=True).indices
            capped = torch.zeros_like(mask)
            capped[idx[selected]] = True
            mask = capped
    return mask


def prune_gaussians_in_place(gaussians, prune_mask: torch.Tensor) -> int:
    prune_mask = prune_mask.to(device=gaussians.get_anchor.device, dtype=torch.bool)
    if not prune_mask.any():
        return 0
    keep = ~prune_mask
    old_n = int(keep.numel())
    n_offsets = int(getattr(gaussians, "n_offsets", 1))
    old_opacity_accum = getattr(gaussians, "opacity_accum", None)
    old_anchor_demon = getattr(gaussians, "anchor_demon", None)
    old_offset_gradient_accum = getattr(gaussians, "offset_gradient_accum", None)
    old_offset_denom = getattr(gaussians, "offset_denom", None)

    with torch.no_grad():
        gaussians.prune_anchor(prune_mask)

    if old_opacity_accum is not None and old_opacity_accum.shape[0] == old_n:
        gaussians.opacity_accum = old_opacity_accum[keep]
    if old_anchor_demon is not None and old_anchor_demon.shape[0] == old_n:
        gaussians.anchor_demon = old_anchor_demon[keep]
    if old_offset_gradient_accum is not None and old_offset_gradient_accum.shape[0] == old_n * n_offsets:
        gaussians.offset_gradient_accum = old_offset_gradient_accum.reshape(old_n, n_offsets, -1)[keep].reshape(-1, old_offset_gradient_accum.shape[-1])
    if old_offset_denom is not None and old_offset_denom.shape[0] == old_n * n_offsets:
        gaussians.offset_denom = old_offset_denom.reshape(old_n, n_offsets, -1)[keep].reshape(-1, old_offset_denom.shape[-1])
    return int(prune_mask.sum().item())


def save_pruned_gaussians(gaussians, out_dir: Path, iteration: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    gaussians.save_ply(str(out_dir / "splat.ply"), iteration)
    gaussians.save_mlp_checkpoints(str(out_dir))


def write_sky_pruning_report(
    stats: dict,
    prune_mask: torch.Tensor,
    out_path: Path,
    *,
    thresholds: dict,
    checkpoint_dir: Path | None = None,
    candidate_npz: Path | None = None,
    rank_by: str = "anchor_sky_ratio",
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    anchor_ratio = stats["anchor_sky_ratio"].detach().cpu().numpy()
    anchor_obs = stats["anchor_observations"].detach().cpu().numpy()
    anchor_area = stats["anchor_footprint_area"].detach().cpu().numpy()
    anchor_max_ratio = stats.get("anchor_max_ratio")
    anchor_max_ratio = anchor_max_ratio.detach().cpu().numpy() if anchor_max_ratio is not None else None
    anchor_hits = stats.get("anchor_hit_count")
    anchor_hits = anchor_hits.detach().cpu().numpy() if anchor_hits is not None else None
    prune_np = prune_mask.detach().cpu().numpy().astype(bool)
    rank_values = anchor_max_ratio if rank_by == "anchor_max_ratio" and anchor_max_ratio is not None else anchor_ratio

    if candidate_npz is not None:
        candidate_npz.parent.mkdir(parents=True, exist_ok=True)
        candidate_ids = np.arange(stats["n_candidates"], dtype=np.int64)
        np.savez_compressed(
            candidate_npz,
            candidate_id=candidate_ids,
            anchor_id=candidate_ids // stats["n_offsets"],
            offset_id=candidate_ids % stats["n_offsets"],
            observations=stats["candidate_observations"].detach().cpu().numpy(),
            footprint_area=stats["candidate_footprint_area"].detach().cpu().numpy(),
            sky_area=stats["candidate_sky_area"].detach().cpu().numpy(),
            sky_ratio=stats["candidate_sky_ratio"].detach().cpu().numpy(),
        )

    top_idx = np.argsort(-rank_values)[:50]
    report = {
        "thresholds": thresholds,
        "checkpoint_dir": str(checkpoint_dir) if checkpoint_dir is not None else "",
        "candidate_stats_npz": str(candidate_npz) if candidate_npz is not None else "",
        "contribution_records": stats.get("contribution_records", ""),
        "contribution_records_written": stats.get("contribution_records_written", 0),
        "summary": {
            "views": len(stats["views"]),
            "anchors": stats["n_anchors"],
            "offsets_per_anchor": stats["n_offsets"],
            "candidates": stats["n_candidates"],
            "observed_anchors": int((anchor_obs > 0).sum()),
            "pruned_anchors": int(prune_np.sum()),
            "mean_sky_ratio_observed": float(anchor_ratio[anchor_obs > 0].mean()) if (anchor_obs > 0).any() else 0.0,
            "mean_observations_observed": float(anchor_obs[anchor_obs > 0].mean()) if (anchor_obs > 0).any() else 0.0,
        },
        "top_sky_anchors": [
            {
                "anchor_id": int(idx),
                "sky_ratio": float(anchor_ratio[idx]),
                "max_ratio": float(anchor_max_ratio[idx]) if anchor_max_ratio is not None else None,
                "hits": float(anchor_hits[idx]) if anchor_hits is not None else None,
                "observations": float(anchor_obs[idx]),
                "footprint_area": float(anchor_area[idx]),
                "pruned": bool(prune_np[idx]),
            }
            for idx in top_idx
        ],
        "views": stats["views"],
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


def copy_checkpoint_sidecars(source_dir: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    for name in ("sky_model.pt", "sky_envmap.pt"):
        src = source_dir / name
        if src.exists():
            shutil.copy2(src, target_dir / name)
