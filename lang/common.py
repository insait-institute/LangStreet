# SPDX-License-Identifier: MIT
"""Shared helpers for the LangStreet language field.

Notation follows the paper. An anchor-decoded reconstruction stores N anchors,
each with K decoder slots; ``(n, k)`` is a persistent slot address and
``n * K + k`` its flat index. A *field pack* is a ``.pth`` dictionary holding

    features     fp16 [A, D]  unit directions (zero rows carry no evidence)
    weight       fp32 [A]     accumulated support  m
    consistency  fp16 [A]     resultant length  ||eta|| / m  in [0, 1]
    level        "anchor" (A = N) or "slot" (A = N * K)
    n_anchor, n_offsets, feature_dim

so the unnormalised evidence ``eta = features * consistency * weight`` can be
recovered from a pack. LangStreet (base) packs replace ``features`` by the
anchor directions, the rank-r basis and the per-slot codes; ``load_field``
decodes them on load.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gaussian_renderer.gsplat_backend import rasterization  # noqa: E402
from gaussian_renderer.render import prefilter_voxel  # noqa: E402
from utils.general_utils import parse_cfg  # noqa: E402

EPS = 1e-8


# ----------------------------------------------------------------------------
# scene and views
# ----------------------------------------------------------------------------
def frame_stem(image_path: str) -> str:
    """Image path relative to ``images*/`` with '/' -> '_' and no extension."""
    parts = Path(image_path).parts
    cut = 0
    for i, part in enumerate(parts):
        if part.startswith("images"):
            cut = i + 1
    return "_".join(parts[cut:]).rsplit(".", 1)[0]


def load_scene(model_path, iteration: int = -1):
    """Load a frozen reconstruction. Returns (lp, op, pp, gaussians, scene, iteration)."""
    with open(os.path.join(model_path, "config.yaml")) as f:
        lp, op, pp = parse_cfg(yaml.load(f, Loader=yaml.FullLoader))
    lp.model_path = str(model_path)

    from scene import Scene

    modules = __import__("scene.gs_model_" + lp.base_model, fromlist=[""])
    gaussians = getattr(modules, lp.model_config["name"])(**lp.model_config["kwargs"])
    scene = Scene(lp, gaussians, load_iteration=iteration, shuffle=False,
                  resolution_scales=lp.resolution_scales)
    gaussians.eval()
    gaussians.set_coarse_interval(op)
    return lp, op, pp, gaussians, scene, scene.loaded_iter


def camera_matrices(view, width: int, height: int, device):
    tanfovx = math.tan(view.FoVx * 0.5)
    tanfovy = math.tan(view.FoVy * 0.5)
    K = torch.tensor(
        [[width / (2 * tanfovx), 0, width / 2.0],
         [0, height / (2 * tanfovy), height / 2.0],
         [0, 0, 1]], device=device)
    viewmat = view.world_view_transform.transpose(0, 1).to(device)
    return K, viewmat


def decode_children(gaussians, view, pp, iteration, device="cuda"):
    """Instantiate the view-conditioned children of one view.

    Returns ``(xyz, color, opacity, scaling, rot, slot_ids)`` where ``slot_ids``
    holds the flat persistent slot index ``n * K + k`` of every child, or
    ``None`` if the view decodes no child.
    """
    with torch.no_grad():
        gaussians.set_anchor_mask(view.camera_center, iteration, view.resolution_scale)
        visible = prefilter_voxel(view, gaussians, pp, torch.zeros(3, device=device)).squeeze()
        xyz, color, opacity, scaling, rot, _, selection = \
            gaussians.generate_neural_gaussians(view, visible, -1)
    if xyz.shape[0] == 0:
        return None
    n_offsets = int(getattr(gaussians, "n_offsets", 1))
    anchor_ids = torch.nonzero(visible, as_tuple=False).squeeze(1).long()
    slot_ids = (anchor_ids[:, None] * n_offsets
                + torch.arange(n_offsets, device=anchor_ids.device)[None, :]).reshape(-1)
    slot_ids = slot_ids[selection.reshape(-1).bool()]
    return xyz, color, opacity, scaling, rot, slot_ids


def rasterize(children, values, view, width, height, device="cuda"):
    """Alpha-composite per-child ``values`` [M, C]; returns (image [H, W, C], alpha [H, W])."""
    xyz, _, opacity, scaling, rot, _ = children
    K, viewmat = camera_matrices(view, width, height, device)
    image, alpha, _ = rasterization(
        means=xyz, quats=rot, scales=scaling, opacities=opacity.squeeze(-1),
        colors=values, viewmats=viewmat[None], Ks=K[None], backgrounds=None,
        width=width, height=height, packed=False, sh_degree=None, render_mode="RGB")
    return image[0], alpha[0, ..., 0]


def canonical_slot_positions(gaussians) -> torch.Tensor:
    """View-independent slot centres  mu_nk = x_n + Delta_nk  as [N * K, 3] on the host."""
    with torch.no_grad():
        mu = (gaussians.get_anchor.unsqueeze(1)
              + gaussians._offset * gaussians.get_scaling[:, :3].unsqueeze(1))
    return mu.view(-1, 3).detach().float().cpu()


# ----------------------------------------------------------------------------
# field packs
# ----------------------------------------------------------------------------
def field_dir(model_path, iteration: int | None = None) -> Path:
    """``<model>/lang_feat/iteration_<it>`` (latest iteration when not given)."""
    root = Path(model_path) / "lang_feat"
    if iteration is not None:
        return root / f"iteration_{iteration}"
    dirs = sorted(root.glob("iteration_*"), key=lambda q: int(q.name.split("_")[1]))
    if not dirs:
        raise SystemExit(f"no lang_feat/iteration_* under {model_path}")
    return dirs[-1]


def decode_base(anchor_dirs, basis, codes, n_offsets, device=None, rows=1 << 18):
    """Anchor-relative decode  z_nk = normalize(z_n + B q_nk)  ->  fp16 [N * K, D]."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = torch.empty(codes.shape[0], anchor_dirs.shape[1], dtype=torch.float16)
    B = basis.float().to(device)                     # [r, D]
    for s in range(0, codes.shape[0], rows):
        e = min(s + rows, codes.shape[0])
        z_n = anchor_dirs[torch.arange(s, e) // n_offsets].float().to(device)
        z = z_n + codes[s:e].float().to(device) @ B
        out[s:e] = (z / z.norm(dim=-1, keepdim=True).clamp(min=EPS)).half().cpu()
    return out


def load_field(path):
    """Load a field pack onto the host, decoding a LangStreet (base) pack."""
    pack = torch.load(path, map_location="cpu")
    if pack.get("level") == "gaussian":      # packs written before the rename
        pack["level"] = "slot"
    if "features" not in pack:
        pack["features"] = decode_base(pack["anchor_dirs"], pack["residual_basis"],
                                       pack["residual_codes"], int(pack["n_offsets"]))
        pack["features"][pack["weight"] <= 0] = 0
    return pack


def evidence(pack):
    """Recover (z [A, D] fp16, m [A], ||eta|| [A]) from a pack."""
    m = pack["weight"].float()
    gamma = pack["consistency"].float() if "consistency" in pack else torch.ones_like(m)
    return pack["features"], m, gamma * m


def load_text_embeddings(path, queries, device="cpu") -> torch.Tensor:
    """Rows of the text bank ``path`` for ``queries``, as a float tensor [Q, D]."""
    bank = np.load(path, allow_pickle=False)
    index = {str(q): i for i, q in enumerate(bank["queries"])}
    missing = [q for q in queries if q not in index]
    if missing:
        raise SystemExit(f"text bank {path} lacks queries: {missing}")
    return torch.from_numpy(bank["embeds"][[index[q] for q in queries]]).float().to(device)


def text_bank_path(model_path, lp, explicit=None) -> Path:
    """Text bank of a model: ``explicit`` if given, else ``<model>/text_embeds.npz``
    (shipped with the released fields), else the one written next to the 2D
    observations, ``<source_path>/language_features/text_embeds.npz``."""
    if explicit is not None:
        return Path(explicit)
    shipped = Path(model_path) / "text_embeds.npz"
    return shipped if shipped.exists() else Path(lp.source_path) / "language_features" / "text_embeds.npz"


def text_scores(pack, embeds: torch.Tensor, device="cuda", invalid_value: float = -1.0):
    """Cosine scores  s_t(z) = <z, e_t>  of every address, [A, Q] on ``device``.

    The field stays fp16 on the host and is multiplied in row blocks; addresses
    without evidence receive ``invalid_value``.
    """
    feats = pack["features"]
    n, dim = feats.shape
    assert embeds.shape[1] == dim, f"query dim {embeds.shape[1]} != field dim {dim}"
    out = torch.empty(n, embeds.shape[0], device=device, dtype=torch.float32)
    rows = max(1, int(2 ** 23 // max(dim, 1)))
    for s in range(0, n, rows):
        e = min(s + rows, n)
        out[s:e] = feats[s:e].to(device=device, dtype=torch.float32) @ embeds.T
    out[pack["weight"].to(device) <= 0] = invalid_value
    return out


def render_class_scores(gaussians, view, pp, iteration, sims, level, n_offsets,
                        width, height, device="cuda"):
    """Rendered 2D query (Eq. 14): composite per-address scores with the
    renderer's responsibilities. Returns (scores [H, W, Q], alpha [H, W]) or None."""
    children = decode_children(gaussians, view, pp, iteration, device)
    if children is None:
        return None
    slot_ids = children[-1]
    address = slot_ids if level == "slot" else slot_ids // n_offsets
    with torch.no_grad():
        image, alpha = rasterize(children, sims[address].contiguous(), view, width, height, device)
    return image / alpha[..., None].clamp(min=1e-6), alpha
