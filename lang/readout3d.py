# SPDX-License-Identifier: MIT
"""3D readout policies: how a query point accesses a persistent address.

These are readout policies, not part of the stored field (Sec. 4.4):

    anchor        nearest supported anchor within ``max_dist``
    slot          nearest supported canonical slot among the K slots of the
                  three anchors nearest to the point, within ``max_dist``
    hierarchical  ``slot``, falling back to the anchor field where no
                  supported slot is in range

A point that no address answers is ``unassigned`` and counts as an error.
"""
from __future__ import annotations

import numpy as np
import torch

from common import canonical_slot_positions


def _class_per_address(feats, embeds, device, rows=1_000_000):
    out = torch.empty(feats.shape[0], dtype=torch.long)
    E = embeds.to(device)
    for s in range(0, feats.shape[0], rows):
        e = min(s + rows, feats.shape[0])
        out[s:e] = (feats[s:e].to(device).float() @ E.T).argmax(1).cpu()
    return out


def pool_to_anchors(pack):
    """Support-weighted anchor direction of a slot pack (anchor readout of a slot field)."""
    feats, weight = pack["features"], pack["weight"].float()
    n, k, dim = int(pack["n_anchor"]), int(pack["n_offsets"]), pack["features"].shape[1]
    w = weight.view(n, k)
    pooled = torch.empty(n, dim, dtype=torch.float32)
    step = max(1, int(2 ** 21 // max(dim * k, 1)))
    for a0 in range(0, n, step):
        a1 = min(a0 + step, n)
        block = feats[a0 * k:a1 * k].float().view(a1 - a0, k, dim)
        pooled[a0:a1] = (block * w[a0:a1, :, None]).sum(1)
    pooled /= pooled.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    return pooled, w.sum(1)


def build_predictor(pack, gaussians, embeds, n_classes, max_dist, slot_level=False,
                    fallback=None, device="cuda"):
    """Return ``predict(points [P, 3] numpy) -> class ids [P]`` (``n_classes`` = unassigned)."""
    anchors = gaussians.get_anchor.detach().float().cpu()
    slot_mode = bool(slot_level and pack["level"] == "slot")

    if not slot_mode:
        if pack["level"] == "slot":
            feats, weight = pool_to_anchors(pack)
        else:
            feats, weight = pack["features"].float(), pack["weight"].float()
        if feats.shape[0] != anchors.shape[0]:
            raise SystemExit(f"field has {feats.shape[0]} addresses, model {anchors.shape[0]} anchors")
        from scipy.spatial import cKDTree
        valid = (weight > 0).numpy()
        classes = (feats @ embeds.cpu().T).argmax(1).numpy().astype(np.int64)[valid]
        tree = cKDTree(anchors.numpy().astype(np.float64)[valid], compact_nodes=True,
                       balanced_tree=True)
        print(f"[readout] anchor: {int(valid.sum()):,} supported anchors")

        def predict(points, block=1_000_000):
            points = np.asarray(points, dtype=np.float64)
            out = np.full(points.shape[0], n_classes, dtype=np.int64)
            for s in range(0, points.shape[0], block):
                dist, idx = tree.query(points[s:s + block], k=1)
                pred = classes[idx]
                pred[dist > max_dist] = n_classes
                out[s:s + block] = pred
            return out
        return predict

    k = int(pack["n_offsets"])
    slot_pos = canonical_slot_positions(gaussians)
    if slot_pos.shape[0] != pack["features"].shape[0]:
        raise SystemExit("slot field does not match the reconstruction")
    A = anchors.to(device)
    SP = slot_pos.to(device)
    SC = _class_per_address(pack["features"], embeds, device).to(device)
    SV = (pack["weight"].float() > 0).to(device)
    FB = None
    if fallback is not None:
        if fallback["level"] != "anchor":
            raise SystemExit("the fallback field must be an anchor pack")
        FB = (fallback["features"].float() @ embeds.cpu().T).argmax(1).to(device)
    print(f"[readout] {'hierarchical' if FB is not None else 'slot'}: "
          f"{int(SV.sum()):,} supported slots")

    def predict(points):
        P = torch.from_numpy(np.asarray(points)).float().to(device)
        out = torch.empty(P.shape[0], dtype=torch.long, device=device)
        step = max(1, int(2 ** 26 // max(A.shape[0], 1)))
        offsets = torch.arange(k, device=device)
        for s in range(0, P.shape[0], step):
            p = P[s:s + step]
            anchor_dist, anchor_idx = torch.cdist(p, A).topk(3, largest=False)
            cand = (anchor_idx.unsqueeze(-1) * k + offsets).view(anchor_idx.shape[0], -1)
            d = (SP[cand] - p[:, None, :]).norm(dim=-1)
            d = torch.where(SV[cand], d, torch.full_like(d, float("inf")))
            slot_dist, slot_arg = d.min(1)
            pred = SC[cand.gather(1, slot_arg[:, None]).squeeze(1)]
            unassigned = torch.full_like(pred, n_classes)
            if FB is not None:
                coarse = torch.where(anchor_dist[:, 0] <= max_dist, FB[anchor_idx[:, 0]], unassigned)
                pred = torch.where(slot_dist <= max_dist, pred, coarse)
            else:
                pred = torch.where(slot_dist <= max_dist, pred, unassigned)
            out[s:s + step] = pred
        return out.cpu().numpy()
    return predict
