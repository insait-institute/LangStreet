from __future__ import annotations

from typing import Any

import torch

try:
    from gsplat.rendering import rasterization as _rasterization
    from gsplat.rendering import rasterization_2dgs as _rasterization_2dgs
except ImportError:
    import gsplat as _gsplat

    _rasterization = _gsplat.rasterization
    _rasterization_2dgs = _gsplat.rasterization_2dgs

from gsplat.cuda._wrapper import fully_fused_projection as _fully_fused_projection
from gsplat.cuda._wrapper import fully_fused_projection_2dgs as _fully_fused_projection_2dgs


def rasterization(*args: Any, **kwargs: Any):
    return _rasterization(*args, **kwargs)


def rasterization_2dgs(*args: Any, **kwargs: Any):
    result = _rasterization_2dgs(*args, **kwargs)
    if len(result) == 2 and isinstance(result[0], (tuple, list)):
        return tuple(result[0]), result[1]
    if len(result) == 7 and isinstance(result[-1], dict):
        return tuple(result[:-1]), result[-1]
    raise RuntimeError(f"Unsupported gsplat rasterization_2dgs return format: {type(result)!r}")


def fully_fused_projection(*args: Any, **kwargs: Any):
    return _fully_fused_projection(*args, **kwargs)


def fully_fused_projection_2dgs(
    means: torch.Tensor,
    quats: torch.Tensor,
    scales: torch.Tensor,
    viewmats: torch.Tensor,
    Ks: torch.Tensor,
    width: int,
    height: int,
    **kwargs: Any,
):
    try:
        return _fully_fused_projection_2dgs(
            means,
            quats,
            scales,
            viewmats,
            Ks,
            width,
            height,
            **kwargs,
        )
    except TypeError as upstream_error:
        batch_dims = means.shape[:-2]
        densifications = torch.zeros(
            batch_dims + (viewmats.shape[-3], means.shape[-2], 2),
            dtype=means.dtype,
            device=means.device,
        )
        try:
            return _fully_fused_projection_2dgs(
                means,
                quats,
                scales,
                viewmats,
                densifications,
                Ks,
                width,
                height,
                **kwargs,
            )
        except TypeError:
            raise upstream_error


def scalar_radii(radii: torch.Tensor) -> torch.Tensor:
    if radii.ndim > 0 and radii.shape[-1] == 2:
        radii = radii.amax(dim=-1)
    elif radii.ndim > 0 and radii.shape[-1] == 1:
        radii = radii.squeeze(-1)

    while radii.ndim > 1 and radii.shape[0] == 1:
        radii = radii.squeeze(0)
    return radii


def visibility_from_radii(radii: torch.Tensor) -> torch.Tensor:
    return scalar_radii(radii) > 0
