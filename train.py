#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import re
import shutil
import math
import copy
import numpy as np

import subprocess
cmd = 'nvidia-smi -q -d Memory |grep -A4 GPU|grep Used'
result = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE).stdout.decode().split('\n')
os.environ['CUDA_VISIBLE_DEVICES']=str(np.argmin([int(x.split()[2]) for x in result[:-1]]))

os.system('echo $CUDA_VISIBLE_DEVICES')

import torch
import torch.nn.functional as F
import torchvision
import json
try:
    import wandb
except ImportError:  # optional dep — only needed with --use_wandb
    wandb = None
import time
from datetime import datetime
from os import makedirs
import shutil
from pathlib import Path
from PIL import Image
import torchvision.transforms.functional as tf
import lpips
from random import randint
from utils.loss_utils import l1_loss, ssim
from utils.taesd_perceptual import TAESDPerceptualLoss
import sys
from gaussian_renderer import network_gui
from scene import Scene
from scene.sky_model import create_sky_model, load_sky_model, save_sky_model
from scene.ppisp_model import setup_ppisp_state, save_ppisp_model, apply_ppisp
from utils.general_utils import safe_state, parse_cfg, get_render_func, get_expon_lr_func
from utils.sky_gaussian_pruning import (
    accumulate_sky_pruning_stats,
    copy_checkpoint_sidecars,
    prune_gaussians_in_place,
    save_pruned_gaussians,
    select_pruning_cameras,
    sky_prune_mask,
    write_sky_pruning_report,
)
import uuid
from tqdm import tqdm
from utils.image_utils import psnr, masked_psnr
from argparse import ArgumentParser, Namespace
import yaml
import warnings
from plyfile import PlyData
warnings.filterwarnings('ignore')

lpips_fn = lpips.LPIPS(net='vgg').to('cuda').eval()
for param in lpips_fn.parameters():
    param.requires_grad_(False)
taesd_perceptual_fn = None

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
    print("found tf board")
except ImportError:
    TENSORBOARD_FOUND = False
    print("not found tf board")

def saveRuntimeCode(dst: str) -> None:
    additionalIgnorePatterns = ['.git', '.gitignore']
    ignorePatterns = set()
    ROOT = '.'
    assert os.path.exists(os.path.join(ROOT, '.gitignore'))
    with open(os.path.join(ROOT, '.gitignore')) as gitIgnoreFile:
        for line in gitIgnoreFile:
            if not line.startswith('#'):
                if line.endswith('\n'):
                    line = line[:-1]
                if line.endswith('/'):
                    line = line[:-1]
                ignorePatterns.add(line)
    ignorePatterns = list(ignorePatterns)
    for additionalPattern in additionalIgnorePatterns:
        ignorePatterns.append(additionalPattern)

    log_dir = Path(__file__).resolve().parent

    shutil.copytree(log_dir, dst, ignore=shutil.ignore_patterns(*ignorePatterns))

    print('Backup Finished!')


def get_non_sky_mask(viewpoint_cam, device):
    mask = getattr(viewpoint_cam, "non_sky_mask", None)
    if mask is None:
        return None
    return mask.to(device=device, dtype=torch.float32)


def get_dynamic_mask(viewpoint_cam, device):
    # 1.0 = pixel belongs to a moving object (car/person/bicycle classified
    # as moving by scripts/dynamic_removal/classify_moving_objects.py).
    mask = getattr(viewpoint_cam, "dynamic_mask", None)
    if mask is None:
        return None
    return mask.to(device=device, dtype=torch.float32)


def get_loss_mask(opt, viewpoint_cam, device):
    mask = None
    if bool(getattr(opt, "use_sky_mask_for_loss", True)):
        mask = get_non_sky_mask(viewpoint_cam, device)
    if bool(getattr(opt, "use_dynamic_mask_for_loss", False)):
        dyn = get_dynamic_mask(viewpoint_cam, device)
        if dyn is not None:
            non_dynamic = (1.0 - dyn).clamp(0.0, 1.0)
            mask = non_dynamic if mask is None else mask * non_dynamic
    return mask


def masked_l1_loss(image, gt_image, mask):
    if mask is None:
        return l1_loss(image, gt_image)
    mask = mask.to(device=image.device, dtype=image.dtype)
    denom = (mask.sum() * image.shape[0]).clamp_min(1.0)
    return ((image - gt_image).abs() * mask).sum() / denom


def masked_ssim_loss(image, gt_image, mask):
    if mask is None:
        return 1.0 - ssim(image, gt_image)
    mask = mask.to(device=image.device, dtype=image.dtype)
    return 1.0 - ssim(image * mask, gt_image * mask)


def lpips_perceptual_loss(image, gt_image, mask=None, max_side=512):
    if mask is not None:
        mask = mask.to(device=image.device, dtype=image.dtype)
        image = image * mask
        gt_image = gt_image * mask

    image_batch = image.unsqueeze(0).clamp(0.0, 1.0)
    gt_batch = gt_image.unsqueeze(0).clamp(0.0, 1.0)
    if max_side and max(image_batch.shape[-2:]) > max_side:
        height, width = image_batch.shape[-2:]
        scale = float(max_side) / float(max(height, width))
        size = (max(1, int(round(height * scale))), max(1, int(round(width * scale))))
        image_batch = F.interpolate(image_batch, size=size, mode="bilinear", align_corners=False)
        gt_batch = F.interpolate(gt_batch, size=size, mode="bilinear", align_corners=False)

    return lpips_fn(image_batch * 2.0 - 1.0, gt_batch * 2.0 - 1.0).mean()


def get_taesd_perceptual_fn(opt, device, logger=None):
    global taesd_perceptual_fn
    if taesd_perceptual_fn is None:
        encoder_path = getattr(opt, "taesd_encoder_path", "")
        if not encoder_path:
            raise ValueError("lambda_taesd_perceptual > 0 requires optim_params.taesd_encoder_path")
        layers = int(getattr(opt, "taesd_perceptual_layers", 2))
        latent_channels = int(getattr(opt, "taesd_latent_channels", 4))
        max_side = int(getattr(opt, "taesd_perceptual_max_side", 512))
        taesd_perceptual_fn = TAESDPerceptualLoss(
            encoder_path=encoder_path,
            layers=layers,
            latent_channels=latent_channels,
            max_side=max_side,
        ).to(device)
        if logger:
            logger.info(
                "TAESD perceptual loss enabled: encoder=%s layers=%s max_side=%s",
                encoder_path,
                layers,
                max_side,
            )
    return taesd_perceptual_fn


def taesd_perceptual_loss(image, gt_image, opt, mask=None, logger=None):
    return get_taesd_perceptual_fn(opt, image.device, logger)(image, gt_image, mask)


def rendered_depth_to_normals(depth, viewpoint_cam):
    if depth is None:
        return None, None
    if depth.ndim == 3:
        depth = depth.squeeze(0)
    elif depth.ndim == 4:
        depth = depth.squeeze(0).squeeze(0)
    if depth.ndim != 2:
        raise ValueError(f"Expected rendered depth with shape [H, W] or [1, H, W], got {tuple(depth.shape)}")

    h, w = depth.shape
    device = depth.device
    dtype = depth.dtype
    fy = h / (2.0 * math.tan(viewpoint_cam.FoVy * 0.5))
    fx = w / (2.0 * math.tan(viewpoint_cam.FoVx * 0.5))

    ys, xs = torch.meshgrid(
        torch.arange(h, device=device, dtype=dtype),
        torch.arange(w, device=device, dtype=dtype),
        indexing="ij",
    )
    x = (xs - (w * 0.5)) * depth / fx
    y = (ys - (h * 0.5)) * depth / fy
    points = torch.stack((x, y, depth), dim=-1)

    vx = points[:-1, 1:, :] - points[:-1, :-1, :]
    vy = points[1:, :-1, :] - points[:-1, :-1, :]
    normals = F.normalize(torch.cross(vx, vy, dim=-1), dim=-1, eps=1e-6)

    valid = torch.isfinite(depth) & (depth > 1e-6)
    cell_valid = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    return normals, cell_valid


def depth_normal_smooth_loss(render_depth, viewpoint_cam, non_sky_mask=None, edge_weight=20.0):
    normals, valid = rendered_depth_to_normals(render_depth, viewpoint_cam)
    if normals is None or normals.shape[0] < 2 or normals.shape[1] < 2:
        device = render_depth.device if render_depth is not None else "cuda"
        return torch.tensor(0.0, device=device)

    depth = render_depth.squeeze()
    depth_cell = 0.25 * (depth[:-1, :-1] + depth[:-1, 1:] + depth[1:, :-1] + depth[1:, 1:])

    if non_sky_mask is not None:
        sky_mask = non_sky_mask.to(device=valid.device, dtype=torch.bool).squeeze()
        valid = valid & sky_mask[:-1, :-1] & sky_mask[:-1, 1:] & sky_mask[1:, :-1] & sky_mask[1:, 1:]

    def pair_loss(err, pair_valid, depth_a, depth_b):
        if err.numel() == 0:
            return err.sum()
        rel_depth_jump = (depth_a - depth_b).abs() / (depth_a.abs() + depth_b.abs()).clamp_min(1e-6)
        weights = torch.exp(-edge_weight * rel_depth_jump).detach() * pair_valid.to(err.dtype)
        denom = weights.sum().clamp_min(1.0)
        return (err * weights).sum() / denom

    err_x = (1.0 - (normals[:, 1:, :] * normals[:, :-1, :]).sum(dim=-1)).clamp_min(0.0)
    mask_x = valid[:, 1:] & valid[:, :-1]
    loss_x = pair_loss(err_x, mask_x, depth_cell[:, 1:], depth_cell[:, :-1])

    err_y = (1.0 - (normals[1:, :, :] * normals[:-1, :, :]).sum(dim=-1)).clamp_min(0.0)
    mask_y = valid[1:, :] & valid[:-1, :]
    loss_y = pair_loss(err_y, mask_y, depth_cell[1:, :], depth_cell[:-1, :])

    return loss_x + loss_y


def depth_supervision_loss(render_depth, viewpoint_cam, non_sky_mask=None, loss_type="smooth_l1",
                           min_depth_m=0.1, max_depth_m=250.0, smooth_l1_beta=1.0,
                           require_reliable=False):
    target = getattr(viewpoint_cam, "depth_image", None)
    target_mask = getattr(viewpoint_cam, "depth_mask", None)
    if target is None or target_mask is None:
        device = render_depth.device if render_depth is not None else "cuda"
        return torch.tensor(0.0, device=device), 0
    if render_depth is None:
        raise RuntimeError("lambda_depth requires render_mode RGB+ED so render_depth is available.")
    if require_reliable and not getattr(viewpoint_cam, "depth_reliable", True):
        return render_depth.sum() * 0.0, 0

    pred = render_depth.squeeze()
    target = target.to(device=pred.device, dtype=pred.dtype).squeeze()
    target_mask = target_mask.to(device=pred.device).squeeze().bool()
    if target.shape != pred.shape:
        target = F.interpolate(target[None, None], size=pred.shape, mode="bilinear", align_corners=False).squeeze()
        target_mask = F.interpolate(target_mask.float()[None, None], size=pred.shape, mode="nearest").squeeze().bool()

    base_loss_type = loss_type
    use_inverse_depth = False
    if base_loss_type.startswith("aligned_metric_"):
        base_loss_type = base_loss_type[len("aligned_metric_"):]
        target = target * getattr(viewpoint_cam, "depth_scale", 1.0) + getattr(viewpoint_cam, "depth_offset", 0.0)
    elif base_loss_type.startswith("aligned_inverse_"):
        base_loss_type = base_loss_type[len("aligned_inverse_"):]
        use_inverse_depth = True
    elif base_loss_type.startswith("inverse_"):
        base_loss_type = base_loss_type[len("inverse_"):]
        use_inverse_depth = True

    valid = (
        target_mask
        & torch.isfinite(pred)
        & torch.isfinite(target)
        & (pred > min_depth_m)
        & (target > min_depth_m)
        & (target < max_depth_m)
    )
    if non_sky_mask is not None:
        valid = valid & (non_sky_mask.to(device=pred.device).squeeze() > 0.5)
    if use_inverse_depth:
        inv_target = target.clamp_min(1e-6).reciprocal()
        if loss_type.startswith("aligned_inverse_"):
            inv_target = (
                inv_target * getattr(viewpoint_cam, "inv_depth_scale", 1.0)
                + getattr(viewpoint_cam, "inv_depth_offset", 0.0)
            )
        valid = valid & torch.isfinite(inv_target) & (inv_target > 0)
    valid_count = int(valid.sum().item())
    if valid_count == 0:
        return pred.sum() * 0.0, 0

    if use_inverse_depth:
        pred_valid = pred[valid].clamp_min(1e-6).reciprocal()
        target_valid = inv_target[valid]
    else:
        pred_valid = pred[valid]
        target_valid = target[valid]

    if base_loss_type == "l1":
        loss = (pred_valid - target_valid).abs().mean()
    elif base_loss_type == "l2":
        loss = (pred_valid - target_valid).pow(2).mean()
    elif base_loss_type == "relative_l1":
        loss = ((pred_valid - target_valid).abs() / target_valid.abs().clamp_min(1e-6)).mean()
    elif base_loss_type == "log_l1":
        loss = (torch.log(pred_valid.clamp_min(1e-6)) - torch.log(target_valid.clamp_min(1e-6))).abs().mean()
    elif base_loss_type == "smooth_l1":
        loss = F.smooth_l1_loss(pred_valid, target_valid, beta=smooth_l1_beta)
    else:
        raise ValueError(f"Unsupported depth_loss_type: {loss_type}")
    return loss, valid_count


def ply_xyz_bounds(path):
    plydata = PlyData.read(path)
    vertices = plydata["vertex"]
    xyz = np.stack(
        (
            np.asarray(vertices["x"], dtype=np.float32),
            np.asarray(vertices["y"], dtype=np.float32),
            np.asarray(vertices["z"], dtype=np.float32),
        ),
        axis=1,
    )
    finite = np.isfinite(xyz).all(axis=1)
    if not np.any(finite):
        raise ValueError(f"No finite XYZ vertices in {path}")
    xyz = xyz[finite]
    return xyz.min(axis=0), xyz.max(axis=0)


def setup_boundary_state(dataset, scene, opt, logger=None):
    lambda_boundary = getattr(opt, "lambda_boundary", 0.0)
    if lambda_boundary <= 0:
        return None
    boundary_path = (
        getattr(opt, "boundary_ply_path", "")
        or getattr(dataset, "boundary_ply_path", "")
        or getattr(dataset, "point_cloud_path", "")
        or getattr(scene, "ply_path", "")
    )
    if not boundary_path:
        raise RuntimeError("lambda_boundary requires boundary_ply_path or model_params.point_cloud_path.")
    bounds_min, bounds_max = ply_xyz_bounds(boundary_path)
    margin = float(getattr(opt, "boundary_margin_m", 0.0))
    bounds_min = torch.tensor(bounds_min - margin, dtype=torch.float32, device="cuda")
    bounds_max = torch.tensor(bounds_max + margin, dtype=torch.float32, device="cuda")
    if logger:
        logger.info(
            "Boundary loss AABB from %s min=%s max=%s margin=%s",
            boundary_path,
            bounds_min.detach().cpu().tolist(),
            bounds_max.detach().cpu().tolist(),
            margin,
        )
    return {
        "min": bounds_min,
        "max": bounds_max,
        "sample_max": int(getattr(opt, "boundary_sample_max_points", 200000)),
        "include_offsets": bool(getattr(opt, "boundary_include_offsets", True)),
        "loss_type": getattr(opt, "boundary_loss_type", "smooth_l1"),
        "smooth_l1_beta": float(getattr(opt, "boundary_smooth_l1_beta", 1.0)),
    }


def gaussian_boundary_loss(gaussians, boundary_state):
    points = gaussians.get_anchor
    if boundary_state["include_offsets"]:
        try:
            offsets = gaussians.get_offset
            if offsets is not None and offsets.numel() > 0:
                scales = gaussians.get_scaling[:, :3].unsqueeze(1)
                points = (gaussians.get_anchor.unsqueeze(1) + offsets * scales).reshape(-1, 3)
        except Exception:
            points = gaussians.get_anchor

    sample_max = boundary_state["sample_max"]
    if sample_max > 0 and points.shape[0] > sample_max:
        stride = int(math.ceil(points.shape[0] / sample_max))
        points = points[::stride]

    outside = torch.relu(boundary_state["min"] - points) + torch.relu(points - boundary_state["max"])
    distances = torch.linalg.norm(outside, dim=-1)
    if boundary_state["loss_type"] == "l1":
        return distances.mean()
    if boundary_state["loss_type"] == "l2":
        return distances.pow(2).mean()
    if boundary_state["loss_type"] == "smooth_l1":
        return F.smooth_l1_loss(distances, torch.zeros_like(distances), beta=boundary_state["smooth_l1_beta"])
    raise ValueError(f"Unsupported boundary_loss_type: {boundary_state['loss_type']}")


def copy_final_ply(model_path, iterations, logger=None):
    final_ply = Path(model_path) / "splat" / f"iteration_{iterations}" / "splat.ply"
    out_ply = Path(model_path) / "output_3dgs_final.ply"
    if final_ply.exists():
        shutil.copy2(final_ply, out_ply)
        if logger:
            logger.info(f"Saved final PLY alias: {out_ply}")
    elif logger:
        logger.warning(f"Final PLY not found: {final_ply}")


def maybe_prune_sky_gaussians_at_final(scene, gaussians, dataset, opt, pipe, render_func, iteration, logger=None):
    if not bool(getattr(opt, "sky_prune_at_final", False)):
        return

    cameras = str(getattr(opt, "sky_prune_cameras", "08 09 10 11 12 13")).split()
    views = select_pruning_cameras(
        scene.getTrainCameras(),
        scene.getTestCameras(),
        split=getattr(opt, "sky_prune_camera_split", "all"),
        camera_ids=cameras,
        view_stride=int(getattr(opt, "sky_prune_view_stride", 4)),
        max_views=int(getattr(opt, "sky_prune_max_views", 120)),
    )
    if not views:
        if logger:
            logger.warning("Sky Gaussian pruning requested, but no sky-mask views were selected.")
        return

    model_path = Path(scene.model_path)
    out_dir = model_path / "sky_pruned" / f"iteration_{iteration}"
    contribution_records = None
    if bool(getattr(opt, "sky_prune_write_contribution_records", False)):
        contribution_records = out_dir / "sky_contribution_records.jsonl"

    stats = accumulate_sky_pruning_stats(
        views,
        gaussians,
        render_func,
        pipe,
        scene.background,
        iteration,
        dataset.render_mode,
        radius_scale=float(getattr(opt, "sky_prune_radius_scale", 1.0)),
        min_radius_px=float(getattr(opt, "sky_prune_min_radius_px", 1.0)),
        max_radius_px=float(getattr(opt, "sky_prune_max_radius_px", 64.0)),
        contribution_records_path=contribution_records,
        max_contribution_records=int(getattr(opt, "sky_prune_max_contribution_records", 500000)),
    )
    prune_mask = sky_prune_mask(
        stats,
        sky_ratio_threshold=float(getattr(opt, "sky_prune_ratio_threshold", 0.8)),
        min_observations=int(getattr(opt, "sky_prune_min_observations", 3)),
        min_footprint_area=float(getattr(opt, "sky_prune_min_footprint_area", 32.0)),
        max_prune_fraction=float(getattr(opt, "sky_prune_max_fraction", 0.25)),
    )
    pruned = prune_gaussians_in_place(gaussians, prune_mask)
    save_pruned_gaussians(gaussians, out_dir, iteration)
    source_checkpoint_dir = model_path / "splat" / f"iteration_{iteration}"
    copy_checkpoint_sidecars(source_checkpoint_dir, out_dir)
    pruned_alias = model_path / "output_3dgs_final_sky_pruned.ply"
    shutil.copy2(out_dir / "splat.ply", pruned_alias)

    thresholds = {
        "sky_prune_ratio_threshold": float(getattr(opt, "sky_prune_ratio_threshold", 0.8)),
        "sky_prune_min_observations": int(getattr(opt, "sky_prune_min_observations", 3)),
        "sky_prune_min_footprint_area": float(getattr(opt, "sky_prune_min_footprint_area", 32.0)),
        "sky_prune_max_fraction": float(getattr(opt, "sky_prune_max_fraction", 0.25)),
        "sky_prune_camera_split": getattr(opt, "sky_prune_camera_split", "all"),
        "sky_prune_cameras": cameras,
        "sky_prune_view_stride": int(getattr(opt, "sky_prune_view_stride", 4)),
        "sky_prune_max_views": int(getattr(opt, "sky_prune_max_views", 120)),
        "sky_prune_radius_scale": float(getattr(opt, "sky_prune_radius_scale", 1.0)),
        "sky_prune_min_radius_px": float(getattr(opt, "sky_prune_min_radius_px", 1.0)),
        "sky_prune_max_radius_px": float(getattr(opt, "sky_prune_max_radius_px", 64.0)),
    }
    write_sky_pruning_report(
        stats,
        prune_mask,
        out_dir / "sky_pruning_report.json",
        thresholds=thresholds,
        checkpoint_dir=out_dir,
        candidate_npz=out_dir / "sky_candidate_stats.npz",
    )
    if logger:
        logger.info(
            "Sky Gaussian pruning saved %s; pruned %s/%s anchors",
            out_dir,
            pruned,
            stats["n_anchors"],
        )


def setup_sky_state(opt, pipe, model_path=None, iteration=-1, logger=None, train=True):
    sky_model = None
    if model_path:
        sky_model = load_sky_model(model_path, iteration)
    if sky_model is None:
        sky_model = create_sky_model(opt)
    if sky_model is None:
        if hasattr(pipe, "sky_model"):
            pipe.sky_model = None
        return None, None, None

    from scene.sky_model import maybe_add_camera_exposure
    maybe_add_camera_exposure(sky_model, opt)
    pipe.sky_model = sky_model
    if logger:
        logger.info(
            "Sky model enabled: type=%s envmap=%sx%s use_sky_mask_for_loss=%s",
            getattr(opt, "sky_model_type", "envmap"),
            getattr(opt, "sky_envmap_height", 16),
            getattr(opt, "sky_envmap_width", 64),
            getattr(opt, "use_sky_mask_for_loss", True),
        )
    if not train:
        sky_model.eval()
        return sky_model, None, None

    sky_model.train()
    sky_optimizer = torch.optim.Adam(
        sky_model.parameters(),
        lr=float(getattr(opt, "sky_lr_init", 0.01)),
        eps=1e-15,
    )
    sky_scheduler = get_expon_lr_func(
        float(getattr(opt, "sky_lr_init", 0.01)),
        float(getattr(opt, "sky_lr_final", 0.001)),
        lr_delay_mult=float(getattr(opt, "sky_lr_delay_mult", 0.01)),
        max_steps=int(getattr(opt, "sky_lr_max_steps", getattr(opt, "iterations", 40000))),
    )
    return sky_model, sky_optimizer, sky_scheduler


def training(
    dataset,
    opt,
    pipe,
    dataset_name,
    testing_iterations,
    saving_iterations,
    checkpoint_iterations,
    checkpoint,
    debug_from,
    wandb=None,
    logger=None,
    ply_path=None,
    resume_model_path=None,
    resume_iteration=None,
):
    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)

    modules = __import__('scene.gs_model_'+dataset.base_model, fromlist=[''])
    model_config = dataset.model_config
    gaussians = getattr(modules, model_config['name'])(**model_config['kwargs'])
    load_iteration = int(resume_iteration) if resume_iteration is not None else None
    if checkpoint and load_iteration is not None:
        raise ValueError("--start_checkpoint and --resume_iteration cannot be used together")

    scene_dataset = dataset
    if resume_model_path:
        scene_dataset = copy.copy(dataset)
        scene_dataset.model_path = resume_model_path

    scene = Scene(
        scene_dataset,
        gaussians,
        load_iteration=load_iteration,
        ply_path=ply_path,
        shuffle=False,
        logger=logger,
        resolution_scales=dataset.resolution_scales,
    )
    if resume_model_path:
        scene.model_path = dataset.model_path
        # load_ply leaves spatial_lr_scale=0 -> anchor/offset LR would be exactly 0;
        # opt-in to re-enable geometric updates on resumed models
        if bool(getattr(opt, "resume_unfreeze_anchors", False)):
            gaussians.spatial_lr_scale = scene.cameras_extent

    gaussians.set_coarse_interval(opt)
    gaussians.training_setup(opt)

    # Temporal view-consistency (opt-in optim_params.lambda_view_consistency):
    # for each train camera, find its nearest neighbor along the SAME rig
    # camera's pose sequence (parsed from the "images/<cam_id>/image.<pose_id>.*"
    # convention). Precomputed once;
    # used as a cheap auxiliary loss below (no extra rendering).
    temporal_neighbor = {}
    if float(getattr(opt, "lambda_view_consistency", 0.0)) > 0.0:
        # Match the camera-id folder immediately preceding the filename
        # (".../<cam>/image.<pose>.ext") rather than anchoring on a literal
        # "images/" segment — whole-scene datasets that rewrite file_path to
        # point straight at "images_tonemapped/<scene>/<cam>/" have the scene
        # id, not the camera id, right after "images_tonemapped".
        _frame_re = re.compile(r"/(\d{2})/image\.(\d+)")
        _by_cam = {}
        for _cam in scene.getTrainCameras():
            _m = _frame_re.search(str(getattr(_cam, "image_path", "")))
            if not _m:
                continue
            _by_cam.setdefault(_m.group(1), []).append((int(_m.group(2)), _cam))
        for _cid, _lst in _by_cam.items():
            _lst.sort(key=lambda x: x[0])
            for _i, (_pid, _cam) in enumerate(_lst):
                _cands = ([_lst[_i - 1]] if _i > 0 else []) + ([_lst[_i + 1]] if _i < len(_lst) - 1 else [])
                if _cands:
                    temporal_neighbor[_cam.image_path] = min(_cands, key=lambda c: abs(c[0] - _pid))[1]
        if logger:
            logger.info("View-consistency enabled: %d/%d train cameras have a temporal neighbor",
                         len(temporal_neighbor), len(scene.getTrainCameras()))

    boundary_state = setup_boundary_state(dataset, scene, opt, logger)
    sky_load_path = resume_model_path if resume_model_path else (scene.model_path if load_iteration is not None else None)
    sky_model, sky_optimizer, sky_scheduler = setup_sky_state(
        opt,
        pipe,
        model_path=sky_load_path,
        iteration=load_iteration if load_iteration is not None else -1,
        logger=logger,
        train=True,
    )
    # Per-frame exposure compensation (opt-in optim_params.per_frame_exposure):
    # one learnable per-channel log-gain per TRAIN image, applied to the render
    # before the photometric losses only. Absorbs auto-exposure hunting so
    # gaussians/floaters don't have to. Eval renders are untouched.
    expo_table, expo_optimizer = None, None
    if bool(getattr(opt, "per_frame_exposure", False)):
        _names = sorted({cam.image_name for cam in scene.getTrainCameras()})
        expo_table = {n: torch.zeros(3, 1, 1, device="cuda", requires_grad=True) for n in _names}
        expo_optimizer = torch.optim.Adam(
            list(expo_table.values()),
            lr=float(getattr(opt, "per_frame_exposure_lr", 1e-3)),
            weight_decay=float(getattr(opt, "per_frame_exposure_wd", 1e-3)),
        )
        if logger:
            logger.info("Per-frame exposure enabled: %d train images", len(expo_table))

    # PPISP photometric-ISP correction (opt-in optim_params.use_ppisp): see
    # scene/ppisp_model.py. Unlike per_frame_exposure above, its controller
    # generalizes the learned per-frame correction to eval/novel views.
    ppisp_load_path = resume_model_path if resume_model_path else (scene.model_path if load_iteration is not None else None)
    ppisp_model, ppisp_optimizers, ppisp_schedulers, ppisp_freeze_scene_from_iter = setup_ppisp_state(
        opt,
        pipe,
        len(scene.getTrainCameras()),
        model_path=ppisp_load_path,
        iteration=load_iteration if load_iteration is not None else -1,
        logger=logger,
        train=True,
    )
    # PPISP's controller-distillation phase (README: "the scene representation
    # should be frozen" once the controller activates) detaches its own input
    # internally, but regularizers that don't depend on the render (mcmc
    # opacity/scale reg, sky TV, dreg, ...) would otherwise keep pulling on an
    # un-opposed scene for the rest of training. Freeze the scene/sky
    # optimizers from that point on to match the documented contract.
    # ppisp_freeze_scene_from_iter (returned by setup_ppisp_state, already in
    # absolute-iteration terms) correctly accounts for PPISP being introduced
    # fresh mid-resume — see scene/ppisp_model.py.
    if ppisp_freeze_scene_from_iter is not None and logger:
        logger.info("PPISP controller distillation active: freezing scene/sky optimizers from iteration %d", ppisp_freeze_scene_from_iter)

    if load_iteration is not None:
        first_iter = load_iteration
        if logger:
            logger.info(
                "Resuming training from model_path=%s iteration=%s; saving to %s",
                resume_model_path or scene.model_path,
                load_iteration,
                scene.model_path,
            )
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    ema_depth_loss_for_log = 0.0
    ema_depth_valid_for_log = 0.0
    lambda_depth_init = getattr(opt, "lambda_depth", 0.0)
    lambda_depth_final = getattr(opt, "lambda_depth_final", lambda_depth_init)
    depth_weight_schedule = None
    if lambda_depth_init > 0 and lambda_depth_final > 0 and lambda_depth_final != lambda_depth_init:
        depth_weight_schedule = get_expon_lr_func(
            lambda_depth_init,
            lambda_depth_final,
            max_steps=getattr(opt, "iterations", 40000),
        )
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    modules = __import__('gaussian_renderer')
    for iteration in range(first_iter, opt.iterations + 1):
        # network gui not available in octree-gs yet
        if network_gui.conn == None:
            network_gui.try_connect()
        while network_gui.conn != None:
            try:
                net_image_bytes = None
                custom_cam, do_training, pipe.compute_cov3D_python, keep_alive = network_gui.receive()
                if custom_cam != None:
                    net_image = getattr(modules, get_render_func(dataset.base_model))(custom_cam, gaussians, pipe, scene.background, iteration, dataset.render_mode)["render"]
                    net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception as e:
                network_gui.conn = None

        iter_start.record()

        gaussians.update_learning_rate(iteration)
        if sky_optimizer is not None and sky_scheduler is not None:
            sky_lr = sky_scheduler(iteration)
            for param_group in sky_optimizer.param_groups:
                param_group["lr"] = sky_lr

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))

        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True

        render_pkg = getattr(modules, get_render_func(dataset.base_model))(viewpoint_cam, gaussians, pipe, scene.background, iteration, dataset.render_mode)
        image, scaling = render_pkg["render"], render_pkg["scaling"]

        gt_image = viewpoint_cam.original_image.cuda()

        if expo_table is not None:
            _g = expo_table.get(viewpoint_cam.image_name)
            if _g is not None:
                image = image * torch.exp(_g)

        if ppisp_model is not None:
            image = apply_ppisp(pipe, image, viewpoint_cam, frame_idx=viewpoint_cam.uid)

        non_sky_mask = get_loss_mask(opt, viewpoint_cam, image.device)
        Ll1 = masked_l1_loss(image, gt_image, non_sky_mask)

        # Optional sky-alpha suppression: push gaussian opacity toward 0 in
        # SAM3-sky regions so floaters/cloud gaussians can't camp in the sky
        # (opt-in via optim_params.lambda_sky_alpha > 0; needs the camera's
        # sky mask and the render alpha channel).
        lambda_sky_alpha = float(getattr(opt, "lambda_sky_alpha", 0.0))
        if lambda_sky_alpha > 0.0:
            _nsm = get_non_sky_mask(viewpoint_cam, image.device)
            _alpha = render_pkg.get("render_alpha", None)
            if _nsm is not None and _alpha is not None:
                _sky = (1.0 - _nsm.squeeze()).clamp(0.0, 1.0)
                sky_alpha_loss = (_alpha.squeeze() * _sky).sum() / _sky.sum().clamp(min=1.0)
            else:
                sky_alpha_loss = None
        if hasattr(opt, "lambda_ssim"):
            lambda_ssim = float(getattr(opt, "lambda_ssim", 0.0))
        else:
            lambda_ssim = float(getattr(opt, "lambda_dssim", 0.0))
        lambda_l1 = float(getattr(opt, "lambda_l1", max(0.0, 1.0 - lambda_ssim)))
        ssim_loss = masked_ssim_loss(image, gt_image, non_sky_mask)
        loss = lambda_l1 * Ll1 + lambda_ssim * ssim_loss
        if lambda_sky_alpha > 0.0 and sky_alpha_loss is not None:
            loss = loss + lambda_sky_alpha * sky_alpha_loss

        # Optional dynamic-object alpha suppression (opt-in
        # optim_params.lambda_dynamic_alpha): push gaussian opacity toward 0
        # wherever a moving car/person/bicycle was detected (dynamic_mask),
        # so the removed object cannot be reconstructed by nearby anchors.
        lambda_dynamic_alpha = float(getattr(opt, "lambda_dynamic_alpha", 0.0))
        if lambda_dynamic_alpha > 0.0:
            _dyn_mask = get_dynamic_mask(viewpoint_cam, image.device)
            _alpha = render_pkg.get("render_alpha", None)
            if _dyn_mask is not None and _alpha is not None:
                _dyn = _dyn_mask.squeeze().clamp(0.0, 1.0)
                dynamic_alpha_loss = (_alpha.squeeze() * _dyn).sum() / _dyn.sum().clamp(min=1.0)
                loss = loss + lambda_dynamic_alpha * dynamic_alpha_loss

        # Optional temporal view-consistency (opt-in optim_params.lambda_view_consistency):
        # the SAME visible anchors' predicted color shouldn't gratuitously change between
        # this camera and its nearest temporal neighbor (same rig camera, adjacent pose).
        # No extra render — reuses render_pkg["visible_mask"] and two small mlp_color
        # forward passes at the two view directions. Targets exactly the ground/road
        # flicker caused by the view-conditioned color MLP soaking up unmodeled
        # per-frame exposure variation, without needing optical flow (the 3D anchors
        # are static; only the viewing direction differs between adjacent frames).
        lambda_view_consistency = float(getattr(opt, "lambda_view_consistency", 0.0))
        if (
            lambda_view_consistency > 0.0
            and temporal_neighbor
            and not getattr(gaussians, "use_feat_bank", False)
            and getattr(gaussians, "appearance_dim", 0) == 0
        ):
            _nb_cam = temporal_neighbor.get(viewpoint_cam.image_path)
            _vis_mask = render_pkg.get("visible_mask")
            if _nb_cam is not None and _vis_mask is not None and bool(_vis_mask.any()):
                _anchor_vc = gaussians.get_anchor[_vis_mask]
                _feat_vc = gaussians.get_anchor_feat[_vis_mask]
                _ov_now = _anchor_vc - viewpoint_cam.camera_center
                _ov_now = _ov_now / _ov_now.norm(dim=1, keepdim=True).clamp_min(1e-6)
                _ov_nb = _anchor_vc - _nb_cam.camera_center.to(_anchor_vc.device)
                _ov_nb = _ov_nb / _ov_nb.norm(dim=1, keepdim=True).clamp_min(1e-6)
                _color_now = gaussians.get_color_mlp(torch.cat([_feat_vc, _ov_now], dim=1))
                _color_nb = gaussians.get_color_mlp(torch.cat([_feat_vc, _ov_nb], dim=1))
                view_consistency_loss = (_color_now - _color_nb).abs().mean()
                loss = loss + lambda_view_consistency * view_consistency_loss

        lambda_lpips = float(getattr(opt, "lambda_lpips", 0.0))
        lpips_loss = None
        lpips_start_iter = int(getattr(opt, "lpips_start_iter", 0))
        lpips_interval = max(1, int(getattr(opt, "lpips_interval", 1)))
        if (
            lambda_lpips > 0.0
            and iteration >= lpips_start_iter
            and (iteration - lpips_start_iter) % lpips_interval == 0
        ):
            lpips_loss = lpips_perceptual_loss(
                image,
                gt_image,
                non_sky_mask,
                int(getattr(opt, "lpips_max_side", 512)),
            )
            loss += lambda_lpips * lpips_loss

        lambda_taesd_perceptual = float(getattr(opt, "lambda_taesd_perceptual", 0.0))
        taesd_loss = None
        taesd_start_iter = int(getattr(opt, "taesd_perceptual_start_iter", 0))
        taesd_interval = max(1, int(getattr(opt, "taesd_perceptual_interval", 1)))
        if (
            lambda_taesd_perceptual > 0.0
            and iteration >= taesd_start_iter
            and (iteration - taesd_start_iter) % taesd_interval == 0
        ):
            taesd_loss = taesd_perceptual_loss(
                image,
                gt_image,
                opt,
                non_sky_mask,
                logger if iteration == first_iter else None,
            )
            loss += lambda_taesd_perceptual * taesd_loss

        if opt.lambda_dreg > 0:
            if scaling.shape[0] > 0:
                scaling_reg = scaling.prod(dim=1).mean()
            else:
                scaling_reg = torch.tensor(0.0, device="cuda")
            loss += opt.lambda_dreg * scaling_reg

        # 3DGS-MCMC (Kheradmand et al. 2024) opacity + scale L1 regularization, applied to the
        # neural gaussians. Active only under densify_update_strategy == "gsplat_mcmc".
        if getattr(opt, "densify_update_strategy", "gradient") == "gsplat_mcmc":
            mcmc_opacity_reg = float(getattr(opt, "mcmc_opacity_reg", 0.01))
            mcmc_scale_reg = float(getattr(opt, "mcmc_scale_reg", 0.01))
            mcmc_opacity = render_pkg.get("opacity")
            if mcmc_opacity_reg > 0 and mcmc_opacity is not None and mcmc_opacity.numel() > 0:
                loss += mcmc_opacity_reg * mcmc_opacity.abs().mean()
            if mcmc_scale_reg > 0 and scaling.shape[0] > 0:
                loss += mcmc_scale_reg * scaling.abs().mean()

        if opt.lambda_normal > 0 and iteration > opt.normal_start_iter:
            # normal consistency loss
            normals = render_pkg["render_normals"].squeeze(0).permute((2, 0, 1))
            normals_from_depth = render_pkg["render_normals_from_depth"] * render_pkg["render_alphas"].squeeze(0).detach()
            if len(normals_from_depth.shape) == 4:
                normals_from_depth = normals_from_depth.squeeze(0)
            normals_from_depth = normals_from_depth.permute((2, 0, 1))
            normal_error = (1 - (normals * normals_from_depth).sum(dim=0))[None]
            loss += opt.lambda_normal * normal_error.mean()

        lambda_depth_normal_smooth = getattr(opt, "lambda_depth_normal_smooth", 0.0)
        depth_normal_smooth_start_iter = getattr(opt, "depth_normal_smooth_start_iter", 0)
        if lambda_depth_normal_smooth > 0 and iteration > depth_normal_smooth_start_iter:
            if render_pkg.get("render_depth") is None:
                raise RuntimeError("lambda_depth_normal_smooth requires render_mode RGB+ED so render_depth is available.")
            depth_smooth = depth_normal_smooth_loss(
                render_pkg.get("render_depth"),
                viewpoint_cam,
                non_sky_mask,
                getattr(opt, "depth_normal_smooth_edge_weight", 20.0),
            )
            loss += lambda_depth_normal_smooth * depth_smooth

        lambda_depth = depth_weight_schedule(iteration) if depth_weight_schedule is not None else getattr(opt, "lambda_depth", 0.0)
        depth_start_iter = getattr(opt, "depth_start_iter", 0)
        depth_loss_value = 0.0
        depth_valid_pixels = 0
        if lambda_depth > 0 and iteration > depth_start_iter:
            depth_loss, depth_valid_pixels = depth_supervision_loss(
                render_pkg.get("render_depth"),
                viewpoint_cam,
                non_sky_mask,
                getattr(opt, "depth_loss_type", "smooth_l1"),
                getattr(opt, "depth_min_m", 0.1),
                getattr(opt, "depth_max_m", 250.0),
                getattr(opt, "depth_smooth_l1_beta", 1.0),
                getattr(opt, "depth_require_reliable", False),
            )
            loss += lambda_depth * depth_loss
            depth_loss_value = float(depth_loss.detach().item())
            if logger and iteration == first_iter and depth_valid_pixels == 0:
                logger.warning("Depth supervision enabled, but first sampled view had no valid depth pixels.")

        lambda_boundary = getattr(opt, "lambda_boundary", 0.0)
        boundary_start_iter = getattr(opt, "boundary_start_iter", 0)
        if boundary_state is not None and lambda_boundary > 0 and iteration > boundary_start_iter:
            loss += lambda_boundary * gaussian_boundary_loss(gaussians, boundary_state)

        if sky_model is not None and getattr(opt, "sky_tv_weight", 0.0) > 0:
            loss += float(getattr(opt, "sky_tv_weight", 0.0)) * sky_model.tv_loss()

        if ppisp_model is not None:
            loss = loss + ppisp_model.get_regularization_loss()

        if opt.lambda_dist and iteration > opt.dist_start_iter:
            loss += opt.lambda_dist * render_pkg["render_distort"].mean()

        loss.backward()

        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            ema_depth_loss_for_log = 0.4 * (lambda_depth * depth_loss_value) + 0.6 * ema_depth_loss_for_log
            ema_depth_valid_for_log = 0.4 * depth_valid_pixels + 0.6 * ema_depth_valid_for_log

            if iteration % 10 == 0:
                postfix = {"Loss": f"{ema_loss_for_log:.{7}f}"}
                if lambda_depth_init > 0:
                    postfix["Depth"] = f"{ema_depth_loss_for_log:.{7}f}"
                    postfix["Dpx"] = f"{ema_depth_valid_for_log:.0f}"
                progress_bar.set_postfix(postfix)
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            loss_terms = {
                "ssim_loss": ssim_loss.detach(),
                "lambda_ssim": lambda_ssim,
                "lambda_l1": lambda_l1,
            }
            if lpips_loss is not None:
                loss_terms["lpips_loss"] = lpips_loss.detach()
                loss_terms["lambda_lpips"] = lambda_lpips
            if taesd_loss is not None:
                loss_terms["taesd_perceptual_loss"] = taesd_loss.detach()
                loss_terms["lambda_taesd_perceptual"] = lambda_taesd_perceptual
            training_report(tb_writer, dataset_name, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, getattr(modules, get_render_func(dataset.base_model)), (pipe, scene.background, iteration, dataset.render_mode), wandb, logger, loss_terms)
            if (iteration in saving_iterations):
                logger.info("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)
                save_sky_model(sky_model, scene.model_path, iteration)
                save_ppisp_model(ppisp_model, scene.model_path, iteration)
                if iteration == opt.iterations:
                    maybe_prune_sky_gaussians_at_final(
                        scene,
                        gaussians,
                        dataset,
                        opt,
                        pipe,
                        getattr(modules, get_render_func(dataset.base_model)),
                        iteration,
                        logger,
                    )

            # densification
            if (
                ppisp_freeze_scene_from_iter is None or iteration < ppisp_freeze_scene_from_iter
            ) and iteration < opt.update_until and iteration > opt.start_stat:
                # add statis
                gaussians.training_statis(render_pkg, image.shape[2], image.shape[1])

                # densification
                if opt.densification and iteration > opt.update_from and iteration % opt.update_interval == 0:
                    gaussians.run_densify(iteration, opt)

            elif iteration == opt.update_until:
                gaussians.clean()

            # Optimizer step
            scene_frozen = ppisp_freeze_scene_from_iter is not None and iteration >= ppisp_freeze_scene_from_iter
            if iteration < opt.iterations:
                if not scene_frozen:
                    gaussians.optimizer.step()
                    # 3DGS-MCMC exploration noise on anchor positions (no-op unless gsplat_mcmc)
                    gaussians.add_mcmc_noise(opt, iteration)
                gaussians.optimizer.zero_grad(set_to_none = True)
                if sky_optimizer is not None:
                    if not scene_frozen:
                        sky_optimizer.step()
                    sky_optimizer.zero_grad(set_to_none=True)
                if expo_optimizer is not None:
                    expo_optimizer.step()
                    expo_optimizer.zero_grad(set_to_none=True)
                if ppisp_optimizers is not None:
                    for _ppisp_opt in ppisp_optimizers:
                        _ppisp_opt.step()
                        _ppisp_opt.zero_grad(set_to_none=True)
                    for _ppisp_sched in ppisp_schedulers:
                        _ppisp_sched.step()
            if (iteration in checkpoint_iterations):
                logger.info("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")

def prepare_output_and_logger(args):
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])

    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

def scalar_log_value(value):
    if torch.is_tensor(value):
        return value.detach().item()
    return float(value)


def training_report(tb_writer, dataset_name, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderArgs, wandb=None, logger=None, loss_terms=None):
    if tb_writer:
        tb_writer.add_scalar(f'{dataset_name}/train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar(f'{dataset_name}/train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar(f'{dataset_name}/iter_time', elapsed, iteration)
        for name, value in (loss_terms or {}).items():
            tb_writer.add_scalar(f'{dataset_name}/train_loss_patches/{name}', scalar_log_value(value), iteration)


    if wandb is not None:
        log_payload = {"train_l1_loss": Ll1, "train_total_loss": loss}
        for name, value in (loss_terms or {}).items():
            log_payload[f"train_{name}"] = scalar_log_value(value)
        wandb.log(log_payload)

    # Report test and samples of training set
    if iteration in testing_iterations:
        scene.gaussians.eval()
        torch.cuda.empty_cache()

        validation_configs = ({'name': 'test', 'cameras' : scene.getTestCameras()},
                                  {'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                psnr_no_sky_test = 0.0

                if wandb is not None:
                    gt_image_list = []
                    render_image_list = []
                    errormap_list = []

                for idx, viewpoint in enumerate(config['cameras']):

                    raw_image = renderFunc(viewpoint, scene.gaussians, *renderArgs)["render"]
                    # frame_idx=None: eval/novel-view mode (controller prediction, or
                    # identity if PPISP is disabled/not yet activated) — never the
                    # train-fitted per-frame parameters, even for the 'train' sample split.
                    raw_image = apply_ppisp(renderArgs[0], raw_image, viewpoint, frame_idx=None)
                    image = torch.clamp(raw_image, 0.0, 1.0)
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    non_sky_mask = get_non_sky_mask(viewpoint, image.device)
                    if tb_writer and (idx < 30):
                        tb_writer.add_images(f'{dataset_name}/'+config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)
                        tb_writer.add_images(f'{dataset_name}/'+config['name'] + "_view_{}/errormap".format(viewpoint.image_name), (gt_image[None]-image[None]).abs(), global_step=iteration)

                        if wandb:
                            render_image_list.append(image[None])
                            errormap_list.append((gt_image[None]-image[None]).abs())

                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(f'{dataset_name}/'+config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)
                            if wandb:
                                gt_image_list.append(gt_image[None])

                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                    psnr_no_sky_test += masked_psnr(image, gt_image, non_sky_mask).mean().double()

                psnr_test /= len(config['cameras'])
                psnr_no_sky_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])
                logger.info("\n[ITER {}] Evaluating {}: L1 {} PSNR {} PSNR_NO_SKY {}".format(iteration, config['name'], l1_test, psnr_test, psnr_no_sky_test))

                if tb_writer:
                    tb_writer.add_scalar(f'{dataset_name}/'+config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(f'{dataset_name}/'+config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)
                    tb_writer.add_scalar(f'{dataset_name}/'+config['name'] + '/loss_viewpoint - psnr_no_sky', psnr_no_sky_test, iteration)
                if wandb is not None:
                    wandb.log({f"{config['name']}_loss_viewpoint_l1_loss":l1_test, f"{config['name']}_PSNR":psnr_test, f"{config['name']}_PSNR_NO_SKY":psnr_no_sky_test})

        if tb_writer:
            tb_writer.add_scalar(f'{dataset_name}/'+'total_points', len(scene.gaussians.get_anchor), iteration)
        torch.cuda.empty_cache()

        scene.gaussians.train()

def render_set(base_model, model_path, name, iteration, views, gaussians, pipe, background, render_mode):
    render_path = os.path.join(model_path, name, "ours_{}".format(iteration), "renders")
    error_path = os.path.join(model_path, name, "ours_{}".format(iteration), "errors")
    gts_path = os.path.join(model_path, name, "ours_{}".format(iteration), "gt")
    sky_masks_path = os.path.join(model_path, name, "ours_{}".format(iteration), "sky_masks")
    makedirs(render_path, exist_ok=True)
    makedirs(error_path, exist_ok=True)
    makedirs(gts_path, exist_ok=True)
    makedirs(sky_masks_path, exist_ok=True)

    t_list = []
    visible_count_list = []
    per_view_dict = {}
    modules = __import__('gaussian_renderer')
    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):

        torch.cuda.synchronize();t_start = time.time()

        render_pkg = getattr(modules, get_render_func(base_model))(view, gaussians, pipe, background, iteration, render_mode)
        torch.cuda.synchronize();t_end = time.time()

        t_list.append(t_end - t_start)

        # renders
        raw_rendering = apply_ppisp(pipe, render_pkg["render"], view, frame_idx=None)
        rendering = torch.clamp(raw_rendering, 0.0, 1.0)
        visible_count = render_pkg["visibility_filter"].sum()
        visible_count_list.append(visible_count)

        # gts
        gt = view.original_image[0:3, :, :]
        sky_mask = getattr(view, "sky_mask", None)
        if sky_mask is None:
            sky_mask = torch.zeros_like(gt[:1])
        else:
            sky_mask = sky_mask.to(gt.device).float().clamp(0.0, 1.0)

        # error maps
        if gt.device != rendering.device:
            rendering = rendering.to(gt.device)
        errormap = (rendering - gt).abs()

        torchvision.utils.save_image(rendering, os.path.join(render_path, '{0:05d}'.format(idx) + ".png"))
        torchvision.utils.save_image(errormap, os.path.join(error_path, '{0:05d}'.format(idx) + ".png"))
        torchvision.utils.save_image(gt, os.path.join(gts_path, '{0:05d}'.format(idx) + ".png"))
        torchvision.utils.save_image(sky_mask, os.path.join(sky_masks_path, '{0:05d}'.format(idx) + ".png"))
        per_view_dict['{0:05d}'.format(idx) + ".png"] = visible_count.item()

    with open(os.path.join(model_path, name, "ours_{}".format(iteration), "per_view_count.json"), 'w') as fp:
            json.dump(per_view_dict, fp, indent=True)

    return t_list, visible_count_list

def render_sets(dataset, opt, pipe, iteration, skip_train=False, skip_test=False, wandb=None, tb_writer=None, dataset_name=None, logger=None):
    with torch.no_grad():
        modules = __import__('scene.gs_model_'+dataset.base_model, fromlist=[''])
        model_config = dataset.model_config
        gaussians = getattr(modules, model_config['name'])(**model_config['kwargs'])
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False, resolution_scales=dataset.resolution_scales)
        if bool(getattr(opt, "use_sky_model", False)) and getattr(pipe, "sky_model", None) is None:
            setup_sky_state(opt, pipe, model_path=dataset.model_path, iteration=scene.loaded_iter, logger=logger, train=False)
        if bool(getattr(opt, "use_ppisp", False)) and getattr(pipe, "ppisp", None) is None:
            setup_ppisp_state(opt, pipe, len(scene.getTrainCameras()), model_path=dataset.model_path, iteration=scene.loaded_iter, logger=logger, train=False)
        gaussians.eval()
        gaussians.set_coarse_interval(opt)
        if not os.path.exists(dataset.model_path):
            os.makedirs(dataset.model_path)

        if not skip_train:
            t_train_list, visible_count = render_set(dataset.base_model, dataset.model_path, "train", scene.loaded_iter, scene.getTrainCameras(), gaussians, pipe, scene.background, dataset.render_mode)
            train_fps = 1.0 / torch.tensor(t_train_list[5:]).mean()
            logger.info(f'Train FPS: \033[1;35m{train_fps.item():.5f}\033[0m')
            if tb_writer:
                tb_writer.add_scalar(f'{dataset_name}/train_FPS', train_fps.item(), 0)
            if wandb is not None:
                wandb.log({"train_fps":train_fps.item(), })

        if not skip_test:
            t_test_list, visible_count = render_set(dataset.base_model, dataset.model_path, "test", scene.loaded_iter, scene.getTestCameras(), gaussians, pipe, scene.background, dataset.render_mode)
            test_fps = 1.0 / torch.tensor(t_test_list[5:]).mean()
            logger.info(f'Test FPS: \033[1;35m{test_fps.item():.5f}\033[0m')
            if tb_writer:
                tb_writer.add_scalar(f'{dataset_name}/test_FPS', test_fps.item(), 0)
            if wandb is not None:
                wandb.log({"test_fps":test_fps, })

    return visible_count


def readImages(renders_dir, gt_dir, sky_masks_dir=None):
    renders = []
    gts = []
    sky_masks = []
    image_names = []
    for fname in sorted(os.listdir(renders_dir)):
        render = Image.open(renders_dir / fname)
        gt = Image.open(gt_dir / fname)
        renders.append(tf.to_tensor(render).unsqueeze(0)[:, :3, :, :].cuda())
        gts.append(tf.to_tensor(gt).unsqueeze(0)[:, :3, :, :].cuda())
        if sky_masks_dir is not None and (sky_masks_dir / fname).exists():
            sky_mask = Image.open(sky_masks_dir / fname).convert("L")
            sky_masks.append(tf.to_tensor(sky_mask).unsqueeze(0)[:, :1, :, :].cuda())
        else:
            sky_masks.append(torch.zeros_like(gts[-1][:, :1, :, :]))
        image_names.append(fname)
    return renders, gts, sky_masks, image_names


def evaluate(model_paths, eval_name, visible_count=None, wandb=None, tb_writer=None, dataset_name=None, logger=None):

    full_dict = {}
    per_view_dict = {}
    full_dict_polytopeonly = {}
    per_view_dict_polytopeonly = {}

    scene_dir = model_paths
    full_dict[scene_dir] = {}
    per_view_dict[scene_dir] = {}
    full_dict_polytopeonly[scene_dir] = {}
    per_view_dict_polytopeonly[scene_dir] = {}

    test_dir = Path(scene_dir) / eval_name

    for method in os.listdir(test_dir):

        full_dict[scene_dir][method] = {}
        per_view_dict[scene_dir][method] = {}
        full_dict_polytopeonly[scene_dir][method] = {}
        per_view_dict_polytopeonly[scene_dir][method] = {}

        method_dir = test_dir / method
        gt_dir = method_dir/ "gt"
        renders_dir = method_dir / "renders"
        sky_masks_dir = method_dir / "sky_masks"
        renders, gts, sky_masks, image_names = readImages(renders_dir, gt_dir, sky_masks_dir)

        ssims = []
        psnrs = []
        psnrs_no_sky = []
        lpipss = []

        for idx in tqdm(range(len(renders)), desc="Metric evaluation progress"):
            ssims.append(ssim(renders[idx], gts[idx]))
            psnrs.append(psnr(renders[idx], gts[idx]))
            psnrs_no_sky.append(masked_psnr(renders[idx], gts[idx], 1.0 - sky_masks[idx]))
            lpipss.append(lpips_fn(renders[idx], gts[idx]).detach())

        logger.info(f"model_paths: \033[1;35m{model_paths}\033[0m")
        logger.info("  PSNR : \033[1;35m{:>12.7f}\033[0m".format(torch.tensor(psnrs).mean(), ".5"))
        logger.info("  PSNR_NO_SKY : \033[1;35m{:>12.7f}\033[0m".format(torch.tensor(psnrs_no_sky).mean(), ".5"))
        logger.info("  SSIM : \033[1;35m{:>12.7f}\033[0m".format(torch.tensor(ssims).mean(), ".5"))
        logger.info("  LPIPS: \033[1;35m{:>12.7f}\033[0m".format(torch.tensor(lpipss).mean(), ".5"))
        logger.info("  GS_NUMS: \033[1;35m{:>12.7f}\033[0m".format(torch.tensor(visible_count).float().mean(), ".5"))
        print("")

        if wandb is not None:
            wandb.log({"test_PSNR":torch.stack(psnrs).mean().item(), })
            wandb.log({"test_PSNR_NO_SKY":torch.stack(psnrs_no_sky).mean().item(), })
            wandb.log({"test_SSIM":torch.stack(ssims).mean().item(), })
            wandb.log({"test_LPIPS":torch.stack(lpipss).mean().item(), })
            wandb.log({"test_GS_NUMS":torch.stack(visible_count).float().mean().item(), })

        if tb_writer:
            tb_writer.add_scalar(f'{dataset_name}/PSNR', torch.tensor(psnrs).mean().item(), 0)
            tb_writer.add_scalar(f'{dataset_name}/PSNR_NO_SKY', torch.tensor(psnrs_no_sky).mean().item(), 0)
            tb_writer.add_scalar(f'{dataset_name}/SSIM', torch.tensor(ssims).mean().item(), 0)
            tb_writer.add_scalar(f'{dataset_name}/LPIPS', torch.tensor(lpipss).mean().item(), 0)
            tb_writer.add_scalar(f'{dataset_name}/GS_NUMS', torch.tensor(visible_count).float().mean().item(), 0)

        full_dict[scene_dir][method].update({
            "PSNR": torch.tensor(psnrs).mean().item(),
            "PSNR_NO_SKY": torch.tensor(psnrs_no_sky).mean().item(),
            "SSIM": torch.tensor(ssims).mean().item(),
            "LPIPS": torch.tensor(lpipss).mean().item(),
            "GS_NUMS": torch.tensor(visible_count).float().mean().item(),
            })

        per_view_dict[scene_dir][method].update({
            "PSNR": {name: psnr for psnr, name in zip(torch.tensor(psnrs).tolist(), image_names)},
            "PSNR_NO_SKY": {name: psnr for psnr, name in zip(torch.tensor(psnrs_no_sky).tolist(), image_names)},
            "SSIM": {name: ssim for ssim, name in zip(torch.tensor(ssims).tolist(), image_names)},
            "LPIPS": {name: lp for lp, name in zip(torch.tensor(lpipss).tolist(), image_names)},
            "GS_NUMS": {name: vc for vc, name in zip(torch.tensor(visible_count).tolist(), image_names)}
            })

    with open(scene_dir + "/results.json", 'w') as fp:
        json.dump(full_dict[scene_dir], fp, indent=True)
    with open(scene_dir + "/per_view.json", 'w') as fp:
        json.dump(per_view_dict[scene_dir], fp, indent=True)

def get_logger(path):
    import logging

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    fileinfo = logging.FileHandler(os.path.join(path, "outputs.log"))
    fileinfo.setLevel(logging.INFO)
    controlshow = logging.StreamHandler()
    controlshow.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s - %(levelname)s: %(message)s")
    fileinfo.setFormatter(formatter)
    controlshow.setFormatter(formatter)

    logger.addHandler(fileinfo)
    logger.addHandler(controlshow)

    return logger

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    parser.add_argument('--config', type=str, help='train config file path')
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument('--warmup', action='store_true', default=False)
    parser.add_argument('--use_wandb', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[-1])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[-1])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    parser.add_argument("--resume_model_path", type=str, default=None)
    parser.add_argument("--resume_iteration", type=int, default=None)
    parser.add_argument("--output_model_path", type=str, default=None)
    parser.add_argument("--gpu", type=str, default = '-1')
    args = parser.parse_args(sys.argv[1:])
    with open(args.config) as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
        lp, op, pp = parse_cfg(cfg)
        args.save_iterations.append(op.iterations)

    if args.resume_model_path and args.resume_iteration is None:
        raise ValueError("--resume_model_path requires --resume_iteration")
    if args.resume_model_path:
        args.resume_model_path = os.path.abspath(args.resume_model_path)
        if not os.path.isdir(args.resume_model_path):
            raise FileNotFoundError(f"--resume_model_path does not exist: {args.resume_model_path}")
        resume_point_cloud = os.path.join(args.resume_model_path, "splat", f"iteration_{args.resume_iteration}", "splat.ply")
        if not os.path.exists(resume_point_cloud):
            raise FileNotFoundError(f"Missing resume splat: {resume_point_cloud}")

    # enable logging
    cur_time = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
    lp.model_path = args.output_model_path or os.path.join("outputs", lp.dataset_name, lp.scene_name, cur_time)
    os.makedirs(lp.model_path, exist_ok=True)
    shutil.copy(args.config, os.path.join(lp.model_path, "config.yaml"))

    logger = get_logger(lp.model_path)

    if args.test_iterations[0] == -1:
        args.test_iterations = [i for i in range(10000, op.iterations + 1, 10000)]
    if len(args.test_iterations) == 0 or args.test_iterations[-1] != op.iterations:
        args.test_iterations.append(op.iterations)

    if args.save_iterations[0] == -1:
        args.save_iterations = [i for i in range(10000, op.iterations + 1, 10000)]
    if len(args.save_iterations) == 0 or args.save_iterations[-1] != op.iterations:
        args.save_iterations.append(op.iterations)

    if args.gpu != '-1':
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
        os.system("echo $CUDA_VISIBLE_DEVICES")
        logger.info(f'using GPU {args.gpu}')

    try:
        saveRuntimeCode(os.path.join(lp.model_path, 'backup'))
    except:
        logger.info(f'save code failed~')

    exp_name = lp.scene_name if lp.dataset_name=="" else lp.dataset_name+"_"+lp.scene_name
    if args.use_wandb:
        wandb.login()
        run = wandb.init(
            # Set the project where this run will be logged
            project=f"Octree-GS",
            name=exp_name,
            # Track hyperparameters and run metadata
            settings=wandb.Settings(start_method="fork"),
            config=vars(args)
        )
    else:
        wandb = None

    logger.info("Optimizing " + lp.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start GUI server, configure and run training
    network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    # training
    training(
        lp,
        op,
        pp,
        exp_name,
        args.test_iterations,
        args.save_iterations,
        args.checkpoint_iterations,
        args.start_checkpoint,
        args.debug_from,
        wandb,
        logger,
        resume_model_path=args.resume_model_path,
        resume_iteration=args.resume_iteration,
    )
    if args.warmup:
        logger.info("\n Warmup finished! Reboot from last checkpoints")
        new_ply_path = os.path.join(lp.model_path, f'splat/iteration_{op.iterations}', 'splat.ply')
        training(lp, op, pp, exp_name, args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from, wandb, logger, new_ply_path)

    # All done
    logger.info("\nTraining complete.")
    copy_final_ply(lp.model_path, op.iterations, logger)

    # rendering
    logger.info(f'\nStarting Rendering~')
    if lp.eval:
        visible_count = render_sets(lp, op, pp, -1, skip_train=True, skip_test=False, wandb=wandb, logger=logger)
    else:
        visible_count = render_sets(lp, op, pp, -1, skip_train=False, skip_test=True, wandb=wandb, logger=logger)
    logger.info("\nRendering complete.")

    # calc metrics
    logger.info("\n Starting evaluation...")
    eval_name = 'test' if lp.eval else 'train'
    evaluate(lp.model_path, eval_name, visible_count=visible_count, wandb=wandb, logger=logger)
    logger.info("\nEvaluating complete.")
