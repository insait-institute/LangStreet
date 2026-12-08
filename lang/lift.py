#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Renderer-routed additive evidence (Sec. 4.1).

For every construction view the frozen reconstruction decodes its
view-conditioned children, and the stock gsplat rasteriser routes the 2D
language observations f_v(p) to the persistent slot (n, k) each child came
from, weighted by the alpha-compositing responsibility w_vnk(p):

    eta_nk = sum_{v,p} w_vnk(p) f_v(p),      m_nk = sum_{v,p} w_vnk(p)
    eta_n  = sum_k eta_nk,                   m_n  = sum_k m_nk

No semantic CUDA kernel is needed: alpha compositing is linear in the per-child
channels, so one backward pass of  sum_p <R_v({h})(p), f_v(p)>  returns
sum_p w_vnk(p) f_v(p) for every child, and an extra all-ones channel returns
the support (Eq. 13).

    --level anchor   accumulate the anchor marginal only      -> light.pth
    --level slot     accumulate slots and their exact anchor
                     marginal in the same pass                -> slots.pth + light.pth

``--estimator`` selects the controlled baselines of the paper, which share the
reconstruction, observations and renderer and differ only in how a feature is
estimated at each address: ``center`` (Occam's LGS style centre-pixel
sampling), ``median`` (VALA style robust aggregation) and ``solver`` (Splat
Feature Solver style coupled solve); ``--diffusion-iters`` adds the LUDVIG
style graph refinement.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from common import (EPS, camera_matrices, canonical_slot_positions, decode_children,
                    field_dir, frame_stem, load_scene, rasterization, rasterize)


def channel_chunks(dim: int, max_chunk: int):
    sizes, left = [], dim
    while left > 0:
        sizes.append(min(max_chunk, left))
        left -= sizes[-1]
    return sizes


def diffuse_field(feats, nodes, weight, k, iters, lam):
    """Support-weighted graph smoothing on a k-nearest-neighbour graph.

    One step is  z <- normalize((1 - lam) z + lam * mean_w(neighbours))  with
    the neighbours weighted by their support. Blocked so that millions of
    1152-d nodes fit on one GPU.
    """
    n = nodes.shape[0]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    a = nodes.to(dev)
    idx = torch.empty(n, k, dtype=torch.long, device=dev)
    free_b = torch.cuda.mem_get_info()[0] if dev == "cuda" else 8 * 2 ** 30
    step = max(1, int((0.35 * free_b) // (4 * max(n, 1))))
    for s0 in range(0, n, step):
        s1 = min(s0 + step, n)
        d = torch.cdist(a[s0:s1], a)
        d[torch.arange(s1 - s0, device=dev), torch.arange(s0, s1, device=dev)] = float("inf")
        idx[s0:s1] = d.topk(k, largest=False).indices
        del d
    w = weight.to(dev).clamp(min=0)
    f = feats.to(dev)
    rows = max(1, int(2 ** 24 // max(k * feats.shape[1], 1)))
    for _ in range(iters):
        nxt = torch.empty(f.shape, dtype=f.dtype, device="cpu", pin_memory=(dev == "cuda"))
        for s0 in range(0, n, rows):
            s1 = min(s0 + rows, n)
            nb = f[idx[s0:s1]]                       # [b, k, D]
            nw = w[idx[s0:s1]][..., None]            # [b, k, 1]
            agg = (nb * nw).sum(1) / nw.sum(1).clamp(min=EPS)
            blk = (1.0 - lam) * f[s0:s1] + lam * agg
            nxt[s0:s1] = (blk / blk.norm(dim=-1, keepdim=True).clamp(min=EPS)).cpu()
            del nb, nw, agg, blk
        for s0 in range(0, n, rows * 8):
            s1 = min(s0 + rows * 8, n)
            f[s0:s1].copy_(nxt[s0:s1], non_blocking=True)
        if dev == "cuda":
            torch.cuda.synchronize()
        del nxt
    return f.cpu()


def finalize(numerator, denominator):
    """(eta, m) -> (unit directions fp16, resultant length); consumes ``numerator``."""
    numerator /= denominator.clamp(min=EPS)[:, None]
    consistency = numerator.norm(dim=-1).clamp(max=1.0)
    invalid = denominator <= 0
    consistency[invalid] = 0.0
    feats = torch.empty(numerator.shape, dtype=torch.float16, device="cpu")
    rows = max(1, int(2 ** 22 // max(numerator.shape[1], 1)))
    for s in range(0, numerator.shape[0], rows):
        e = min(s + rows, numerator.shape[0])
        block = numerator[s:e]
        block /= block.norm(dim=-1, keepdim=True).clamp(min=EPS)
        block[invalid[s:e]] = 0.0
        feats[s:e] = block.half().cpu()
    return feats, consistency.half().cpu()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-m", "--model_path", required=True)
    ap.add_argument("--iteration", type=int, default=-1)
    ap.add_argument("--features-dir", type=Path, default=None,
                    help="2D observations (default: <source_path>/language_features)")
    ap.add_argument("--level", choices=["anchor", "slot"], default="anchor")
    ap.add_argument("--estimator", choices=["footprint", "center", "median", "solver"],
                    default="footprint",
                    help="footprint: additive evidence (LangStreet); the others are "
                         "the controlled baselines")
    ap.add_argument("--median-eps", type=float, default=0.05)
    ap.add_argument("--median-iters", type=int, default=3)
    ap.add_argument("--solver-iters", type=int, default=8)
    ap.add_argument("--diffusion-iters", type=int, default=0,
                    help="graph refinement steps after aggregation (LUDVIG-style baseline)")
    ap.add_argument("--diffusion-neighbors", type=int, default=8)
    ap.add_argument("--diffusion-lambda", type=float, default=0.5)
    ap.add_argument("--max-chunk", type=int, default=512,
                    help="feature channels rasterised per backward pass")
    ap.add_argument("--accum-device", choices=["auto", "cuda", "cpu"], default="auto",
                    help="where the [addresses, D] accumulator lives")
    ap.add_argument("--out-name", default=None,
                    help="pack name (default: light.pth for anchors, slots.pth for slots)")
    args = ap.parse_args()

    lp, op, pp, gaussians, scene, iteration = load_scene(args.model_path, args.iteration)
    device = "cuda"
    views = list(scene.getTrainCameras())
    feat_dir = args.features_dir or (Path(lp.source_path) / "language_features")
    meta = (json.loads((feat_dir / "meta.json").read_text())
            if (feat_dir / "meta.json").exists() else {})

    n_offsets = int(getattr(gaussians, "n_offsets", 1))
    n_anchor = gaussians.get_anchor.shape[0]
    slot_level = args.level == "slot"
    n_addr = n_anchor * n_offsets if slot_level else n_anchor
    # a slot-level footprint pass also keeps the exact anchor marginal
    with_marginal = slot_level and args.estimator == "footprint" and args.diffusion_iters == 0

    dim = None
    for v in views:
        fp = feat_dir / f"{frame_stem(v.image_path)}_f.npy"
        if fp.exists():
            dim = int(np.load(fp, mmap_mode="r").shape[1])
            break
    if dim is None:
        raise SystemExit(f"no *_f.npy in {feat_dir} matches the construction views")

    # The accumulator is [addresses, D] floats; at slot level that is K times
    # the anchor field, so it moves to the host when it does not fit the GPU.
    need = n_addr * dim * 4
    free_b = torch.cuda.mem_get_info()[0]
    accum_device = args.accum_device
    if accum_device == "auto":
        accum_device = "cuda" if need < 0.45 * free_b else "cpu"
    print(f"[lift] addresses={n_addr:,} dim={dim} accumulator={need / 2 ** 30:.1f} GiB "
          f"on {accum_device}", flush=True)
    numerator = torch.zeros(n_addr, dim, dtype=torch.float32, device=accum_device)
    denominator = torch.zeros(n_addr, dtype=torch.float32, device=accum_device)
    if with_marginal:
        anchor_num = torch.zeros(n_anchor, dim, dtype=torch.float32, device=accum_device)
        anchor_den = torch.zeros(n_anchor, dtype=torch.float32, device=accum_device)
    chunks = channel_chunks(dim, args.max_chunk)

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    # The first pass is always the closed form. ``median`` then reweights each
    # observation by its inverse residual to the current render (a geometric
    # median in render space); ``solver`` runs Jacobi iterations of the normal
    # equations  W^T W f = W^T F, of which the closed form is the first step.
    extra = {"median": args.median_iters, "solver": args.solver_iters}.get(args.estimator, 0)
    field = rhs = None
    n_used = n_missing = n_empty = 0
    for it in range(1 + extra):
        if it:
            numerator.zero_()
            denominator.zero_()
            n_used = 0
        for view in views:
            stem = frame_stem(view.image_path)
            f_path, s_path = feat_dir / f"{stem}_f.npy", feat_dir / f"{stem}_s.npy"
            if not (f_path.exists() and s_path.exists()):
                n_missing += 1
                continue
            seg = torch.from_numpy(np.load(s_path)[0].astype(np.int64)).to(device)  # [H, W]
            table = torch.from_numpy(np.load(f_path).astype(np.float32))            # [M, D]
            H, W = seg.shape
            observed = (seg >= 0) & (seg < table.shape[0])      # Omega_v^obs
            if table.shape[0] == 0 or not observed.any():
                n_missing += 1
                continue
            table = table.to(device)
            seg = seg.clamp(min=0)

            children = decode_children(gaussians, view, pp, iteration, device)
            if children is None:
                n_empty += 1
                continue
            slot_ids = children[-1]
            address = slot_ids if slot_level else slot_ids // n_offsets
            n_child = slot_ids.shape[0]
            gate = observed.float()

            rendered = None
            if it:
                # refinement passes need the current estimate rendered into this view
                rendered = torch.zeros(H, W, dim, device=device)
                c0 = 0
                with torch.no_grad():
                    for csize in chunks:
                        cols = field[:, c0:c0 + csize].to(device)[address]
                        rendered[..., c0:c0 + csize] = rasterize(
                            children, cols.contiguous(), view, W, H, device)[0]
                        c0 += csize
                if args.estimator == "median":
                    resid = (rendered - table[seg]).norm(dim=-1)
                    gate = gate / resid.clamp(min=args.median_eps)

            if args.estimator == "center":
                # per-child significance (sum of w over observed pixels) times
                # the observation sampled at the projected child centre
                colors = torch.zeros(n_child, 1, device=device, requires_grad=True)
                xyz, _, opacity, scaling, rot, _ = children
                K, viewmat = camera_matrices(view, W, H, device)
                image, _, info = rasterization(
                    means=xyz, quats=rot, scales=scaling, opacities=opacity.squeeze(-1),
                    colors=colors, viewmats=viewmat[None], Ks=K[None], backgrounds=None,
                    width=W, height=H, packed=False, sh_degree=None, render_mode="RGB")
                (image[0] * gate[..., None]).sum().backward()
                significance = colors.grad.detach().squeeze(-1).float()
                means2d = info["means2d"].detach()[0]
                cx = means2d[:, 0].round().long().clamp(0, W - 1)
                cy = means2d[:, 1].round().long().clamp(0, H - 1)
                inside = ((means2d[:, 0] >= -0.5) & (means2d[:, 0] < W - 0.5)
                          & (means2d[:, 1] >= -0.5) & (means2d[:, 1] < H - 0.5))
                w = significance * (observed[cy, cx] & inside).float() * gate[cy, cx]
                target = address.to(accum_device)
                numerator.index_add_(0, target, (table[seg[cy, cx]] * w[:, None]).to(accum_device))
                denominator.index_add_(0, target, w.to(accum_device))
            else:
                target = address.to(accum_device)
                parent = (slot_ids // n_offsets).to(accum_device) if with_marginal else None
                c0 = 0
                for ci, csize in enumerate(chunks):
                    last = ci == len(chunks) - 1
                    n_ch = csize + (1 if last else 0)
                    seed = torch.zeros(H, W, n_ch, device=device)
                    if it and args.estimator == "solver":
                        seed[..., :csize] = rendered[..., c0:c0 + csize] * gate[..., None]
                    else:
                        seed[..., :csize] = table[:, c0:c0 + csize][seg] * gate[..., None]
                    if last:
                        seed[..., -1] = gate          # scalar seed of ones -> support
                    colors = torch.zeros(n_child, n_ch, device=device, requires_grad=True)
                    image, _ = rasterize(children, colors, view, W, H, device)
                    (image * seed).sum().backward()
                    grad = colors.grad.detach().float()   # [M, n_ch] = sum_p w(p) seed(p)

                    numerator[:, c0:c0 + csize].index_add_(0, target, grad[:, :csize].to(accum_device))
                    if with_marginal:
                        anchor_num[:, c0:c0 + csize].index_add_(
                            0, parent, grad[:, :csize].to(accum_device))
                    if last:
                        denominator.index_add_(0, target, grad[:, -1].to(accum_device))
                        if with_marginal:
                            anchor_den.index_add_(0, parent, grad[:, -1].to(accum_device))
                    c0 += csize
            n_used += 1
            if n_used % 25 == 0:
                print(f"[lift] {n_used}/{len(views)} views", flush=True)

        if extra:
            num_h, den_h = numerator.cpu(), denominator.cpu()
            if args.estimator == "solver":
                if it == 0:
                    rhs = num_h.clone()
                    field = rhs / den_h.clamp(min=EPS)[:, None]
                else:
                    field = field + (rhs - num_h) / den_h.clamp(min=EPS)[:, None]
            else:
                field = num_h / den_h.clamp(min=EPS)[:, None]
            if it < extra:
                print(f"[lift] pass {it + 1}/{1 + extra} done ({args.estimator})", flush=True)

    if n_used == 0:
        raise SystemExit(f"[lift] no view lifted ({n_missing} without observations, "
                         f"{n_empty} without children)")
    if extra:
        denominator = den_h
        numerator = field * den_h.clamp(min=EPS)[:, None]
    torch.cuda.synchronize(device)
    seconds = time.perf_counter() - t0
    peak_gib = torch.cuda.max_memory_allocated(device) / 2 ** 30

    out_dir = field_dir(args.model_path, iteration)
    out_dir.mkdir(parents=True, exist_ok=True)
    common = {"n_offsets": n_offsets, "n_anchor": n_anchor, "feature_dim": dim,
              "estimator": args.estimator, "views_used": n_used, "extract_meta": meta}

    def save(name, num, den, level, nodes=None):
        weight = den.cpu()
        feats, consistency = finalize(num, den)
        if nodes is not None:
            print(f"[lift] graph refinement on {nodes.shape[0]:,} nodes", flush=True)
            feats = diffuse_field(feats.float(), nodes, weight, args.diffusion_neighbors,
                                  args.diffusion_iters, args.diffusion_lambda).half()
        pack = dict(common, features=feats, weight=weight, consistency=consistency,
                    level=level, cost={"build_s": seconds, "peak_gpu_gib": peak_gib})
        torch.save(pack, out_dir / name)
        cover = float((weight > 0).float().mean())
        print(f"[lift] saved {out_dir / name} | {level} addresses={feats.shape[0]:,} "
              f"supported={cover:.3f} payload={feats.numel() * 2 / 2 ** 30:.2f} GiB")

    nodes = None
    if args.diffusion_iters > 0:
        nodes = (canonical_slot_positions(gaussians) if slot_level
                 else gaussians.get_anchor.detach().float().cpu())
    if with_marginal:
        save("light.pth", anchor_num, anchor_den, "anchor")
        del anchor_num
    save(args.out_name or ("slots.pth" if slot_level else "light.pth"),
         numerator, denominator, args.level, nodes)
    print(f"[lift] views={n_used} build={seconds:.1f}s peak_gpu={peak_gib:.1f} GiB")


if __name__ == "__main__":
    main()
