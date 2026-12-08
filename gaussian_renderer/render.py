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
import torch
import math
from gaussian_renderer.gsplat_backend import (
    fully_fused_projection,
    fully_fused_projection_2dgs,
    rasterization,
    rasterization_2dgs,
    scalar_radii,
    visibility_from_radii,
)


def _background_for_rasterization(bg_color, pipe):
    if getattr(pipe, "sky_model", None) is not None:
        return torch.zeros_like(bg_color)
    return bg_color


def _composite_sky(rendered_image, render_alphas, viewpoint_camera, pipe):
    alpha = render_alphas[0].permute(2, 0, 1).clamp(0.0, 1.0)
    sky_model = getattr(pipe, "sky_model", None)
    if sky_model is None:
        return rendered_image, alpha, None
    sky = sky_model(viewpoint_camera).to(device=rendered_image.device, dtype=rendered_image.dtype)
    return rendered_image + (1.0 - alpha) * sky, alpha, sky

def render(viewpoint_camera, pc, pipe, bg_color, iteration, render_mode, ape_code=-1):
    """
    Render the scene.

    Background tensor (bg_color) must be on GPU!
    """
    pc.set_anchor_mask(viewpoint_camera.camera_center, iteration, viewpoint_camera.resolution_scale)
    visible_mask = prefilter_voxel(viewpoint_camera, pc, pipe, bg_color).squeeze()
    xyz, color, opacity, scaling, rot, sh_degree, selection_mask = pc.generate_neural_gaussians(viewpoint_camera, visible_mask, ape_code)

    # Gaussian dropout (DropGaussian-style): randomly zero a fraction of neural
    # gaussians during TRAINING only (mlp_opacity.training is False in every eval
    # path — training_report, render_sets, render.py all call gaussians.eval()),
    # compensating kept opacities by 1/(1-p). Configured via pipeline_params.
    dropout_p = float(getattr(pipe, "gaussian_dropout", 0.0) or 0.0)
    if dropout_p > 0.0 and pc.mlp_opacity.training:
        keep = (torch.rand_like(opacity) >= dropout_p).float()
        opacity = opacity * keep / (1.0 - dropout_p)

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    focal_length_x = viewpoint_camera.image_width / (2 * tanfovx)
    focal_length_y = viewpoint_camera.image_height / (2 * tanfovy)
    K = torch.tensor(
        [
            [focal_length_x, 0, viewpoint_camera.image_width / 2.0],
            [0, focal_length_y, viewpoint_camera.image_height / 2.0],
            [0, 0, 1],
        ],
        device="cuda",
    )

    viewmat = viewpoint_camera.world_view_transform.transpose(0, 1) # [4, 4]
    raster_bg = _background_for_rasterization(bg_color, pipe)

    if xyz.shape[0] == 0:
        # gsplat's kernel launcher raises SIGFPE (integer div-by-zero) when
        # rasterizing zero gaussians, which happens for edge cameras whose few
        # in-frustum anchors all gate to zero opacity. Synthesize the empty
        # render instead: background + full sky, no gaussian contribution.
        H = int(viewpoint_camera.image_height)
        W = int(viewpoint_camera.image_width)
        rendered_image = raster_bg.view(3, 1, 1).expand(3, H, W).contiguous()
        empty_alphas = torch.zeros(1, H, W, 1, device=xyz.device)
        depth = torch.zeros(1, H, W, device=xyz.device) if render_mode.endswith("ED") else None
        rendered_image, render_alpha, sky_render = _composite_sky(rendered_image, empty_alphas, viewpoint_camera, pipe)
        means2d = torch.zeros(1, 0, 2, device=xyz.device, requires_grad=True)
        means2d.grad = torch.zeros_like(means2d)
        radii = torch.zeros(0, device=xyz.device, dtype=torch.int32)
        return {
            "render": rendered_image,
            "scaling": scaling,
            "viewspace_points": means2d,
            "visibility_filter": radii > 0,
            "radii": radii,
            "visible_mask": visible_mask,
            "selection_mask": selection_mask,
            "opacity": opacity,
            "render_depth": depth,
            "render_alpha": render_alpha,
            "sky_render": sky_render,
        }

    render_colors, render_alphas, info = rasterization(
        means=xyz,  # [N, 3]
        quats=rot,  # [N, 4]
        scales=scaling,  # [N, 3]
        opacities=opacity.squeeze(-1),  # [N,]
        colors=color,
        viewmats=viewmat[None],  # [1, 4, 4]
        Ks=K[None],  # [1, 3, 3]
        backgrounds=raster_bg[None],
        width=int(viewpoint_camera.image_width),
        height=int(viewpoint_camera.image_height),
        packed=False,
        sh_degree=sh_degree,
        render_mode=render_mode,
    )

    # [1, H, W, 3] -> [3, H, W]
    if render_colors.shape[-1] == 4:
        colors, depths = render_colors[..., 0:3], render_colors[..., 3:4]
        depth = depths[0].permute(2, 0, 1)
    else:
        colors = render_colors
        depth = None

    rendered_image = colors[0].permute(2, 0, 1)
    rendered_image, render_alpha, sky_render = _composite_sky(rendered_image, render_alphas, viewpoint_camera, pipe)
    radii = scalar_radii(info["radii"]) # [N,]
    try:
        info["means2d"].retain_grad() # [1, N, 2]
    except:
        pass

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    return_dict = {
        "render": rendered_image,
        "scaling": scaling,
        "viewspace_points": info["means2d"],
        "visibility_filter" : radii > 0,
        "radii": radii,
        "visible_mask": visible_mask,
        "selection_mask": selection_mask,
        "opacity": opacity,
        "render_depth": depth,
        "render_alpha": render_alpha,
        "sky_render": sky_render,
    }

    return return_dict


def prefilter_voxel(viewpoint_camera, pc, pipe, bg_color):
    """
    Render the scene.

    Background tensor (bg_color) must be on GPU!
    """

    means = pc.get_anchor[pc._anchor_mask]
    scales = pc.get_scaling[pc._anchor_mask][:, :3]
    quats = pc.get_rotation[pc._anchor_mask]
    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    focal_length_x = viewpoint_camera.image_width / (2 * tanfovx)
    focal_length_y = viewpoint_camera.image_height / (2 * tanfovy)

    Ks = torch.tensor([
            [focal_length_x, 0, viewpoint_camera.image_width / 2.0],
            [0, focal_length_y, viewpoint_camera.image_height / 2.0],
            [0, 0, 1],
        ],device="cuda",)[None]
    viewmats = viewpoint_camera.world_view_transform.transpose(0, 1)[None]

    N = means.shape[0]
    C = viewmats.shape[0]
    device = means.device
    assert means.shape == (N, 3), means.shape
    assert quats.shape == (N, 4), quats.shape
    assert scales.shape == (N, 3), scales.shape
    assert viewmats.shape == (C, 4, 4), viewmats.shape
    assert Ks.shape == (C, 3, 3), Ks.shape

    # Project Gaussians to 2D. Directly pass in {quats, scales} is faster than precomputing covars.
    proj_results = fully_fused_projection(
        means,
        None,  # covars,
        quats,
        scales,
        viewmats,
        Ks,
        int(viewpoint_camera.image_width),
        int(viewpoint_camera.image_height),
        eps2d=0.3,
        packed=False,
        near_plane=0.01,
        far_plane=1e10,
        radius_clip=0.0,
        sparse_grad=False,
        calc_compensations=False,
    )

    # The results are with shape [C, N, ...]. Only the elements with radii > 0 are valid.
    radii, means2d, depths, conics, compensations = proj_results
    camera_ids, gaussian_ids = None, None

    visible_mask = pc._anchor_mask.clone()
    visible_mask[pc._anchor_mask] = visibility_from_radii(radii)

    return visible_mask

def render_2dgs(viewpoint_camera, pc, pipe, bg_color, iteration, render_mode):
    """
    Render the scene.

    Background tensor (bg_color) must be on GPU!
    """

    assert render_mode=="RGB+ED", "Only RGB+ED mode is supported for 2D Gaussians."
    pc.set_anchor_mask(viewpoint_camera.camera_center, iteration, viewpoint_camera.resolution_scale)
    visible_mask = prefilter_voxel_2dgs(viewpoint_camera, pc, pipe, bg_color).squeeze()
    xyz, color, opacity, scaling, rot, sh_degree, selection_mask = pc.generate_neural_gaussians(viewpoint_camera, visible_mask)

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    focal_length_x = viewpoint_camera.image_width / (2 * tanfovx)
    focal_length_y = viewpoint_camera.image_height / (2 * tanfovy)
    K = torch.tensor(
        [
            [focal_length_x, 0, viewpoint_camera.image_width / 2.0],
            [0, focal_length_y, viewpoint_camera.image_height / 2.0],
            [0, 0, 1],
        ],
        device="cuda",
    )

    viewmat = viewpoint_camera.world_view_transform.transpose(0, 1) # [4, 4]
    raster_bg = _background_for_rasterization(bg_color, pipe)
    (render_colors,
    render_alphas,
    render_normals,
    render_normals_from_depth,
    render_distort,
    render_median,), info = \
    rasterization_2dgs(
        means=xyz,  # [N, 3]
        quats=rot,  # [N, 4]
        scales=scaling,  # [N, 3]
        opacities=opacity.squeeze(-1),  # [N,]
        colors=color,
        viewmats=viewmat[None],  # [1, 4, 4]
        Ks=K[None],  # [1, 3, 3]
        backgrounds=raster_bg[None],
        width=int(viewpoint_camera.image_width),
        height=int(viewpoint_camera.image_height),
        packed=False,
        sh_degree=sh_degree,
        render_mode=render_mode,
        # gsplat 1.5.3 defaults depth_mode to "expected"; the tongji-rkr/gsplat-2dgs
        # fork this code was written against defaulted to "median". Pin it explicitly
        # so render_median / render_normals_from_depth match the original backend.
        depth_mode="median",
    )

    # [1, H, W, 3] -> [3, H, W]
    if render_colors.shape[-1] == 4:
        colors, depths = render_colors[..., 0:3], render_colors[..., 3:4]
        depth = depths[0].permute(2, 0, 1)
    else:
        colors = render_colors
        depth = None

    rendered_image = colors[0].permute(2, 0, 1)
    rendered_image, render_alpha, sky_render = _composite_sky(rendered_image, render_alphas, viewpoint_camera, pipe)
    radii = scalar_radii(info["radii"]) # [N,]
    try:
        info["means2d"].retain_grad() # [1, N, 2]
    except:
        pass

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    return_dict = {
        "render": rendered_image,
        "scaling": scaling,
        "viewspace_points": info["means2d"],
        "visibility_filter" : radii > 0,
        "radii": radii,
        "visible_mask": visible_mask,
        "selection_mask": selection_mask,
        "opacity": opacity,
        "render_depth": depth,
        "render_normals": render_normals,
        "render_alphas": render_alphas,
        "render_alpha": render_alpha,
        "sky_render": sky_render,
        "render_normals_from_depth": render_normals_from_depth,
        "render_distort": render_distort,
    }

    return return_dict


def prefilter_voxel_2dgs(viewpoint_camera, pc, pipe, bg_color):
    """
    Render the scene.

    Background tensor (bg_color) must be on GPU!
    """

    means = pc.get_anchor[pc._anchor_mask]
    scales = pc.get_scaling[pc._anchor_mask][:, :3]
    quats = pc.get_rotation[pc._anchor_mask]
    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    focal_length_x = viewpoint_camera.image_width / (2 * tanfovx)
    focal_length_y = viewpoint_camera.image_height / (2 * tanfovy)

    Ks = torch.tensor([
            [focal_length_x, 0, viewpoint_camera.image_width / 2.0],
            [0, focal_length_y, viewpoint_camera.image_height / 2.0],
            [0, 0, 1],
        ],device="cuda",)[None]
    viewmats = viewpoint_camera.world_view_transform.transpose(0, 1)[None]

    N = means.shape[0]
    C = viewmats.shape[0]
    device = means.device
    assert means.shape == (N, 3), means.shape
    assert quats.shape == (N, 4), quats.shape
    assert scales.shape == (N, 3), scales.shape
    assert viewmats.shape == (C, 4, 4), viewmats.shape
    assert Ks.shape == (C, 3, 3), Ks.shape

    # Project Gaussians to 2D. Directly pass in {quats, scales} is faster than precomputing covars.
    proj_results = fully_fused_projection_2dgs(
        means,
        quats,
        scales,
        viewmats,
        Ks,
        int(viewpoint_camera.image_width),
        int(viewpoint_camera.image_height),
        eps2d=0.3,
        packed=False,
        near_plane=0.01,
        far_plane=1e10,
        radius_clip=0.0,
        sparse_grad=False,
    )

    # gsplat 1.5.3 fully_fused_projection_2dgs returns
    # (radii[C,N,2], means2d[C,N,2], depths[C,N], ray_transforms[C,N,3,3], normals[C,N,3]).
    # Only radii is needed here (for the visibility mask below).
    radii, means2d, depths, ray_transforms, normals = proj_results
    camera_ids, gaussian_ids = None, None

    visible_mask = pc._anchor_mask.clone()
    visible_mask[pc._anchor_mask] = visibility_from_radii(radii)

    return visible_mask
