#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Neighbourhood smoothing of a stored field, used by the 3D readout.

This is a readout policy, not part of the stored field: the smoothed copy is a
transient that the 3D evaluators read (see README, "3D readout"). Anchor packs
are smoothed on the anchor graph, slot packs on the graph of canonical slot
centres  mu_nk = x_n + Delta_nk.
"""
from __future__ import annotations

import argparse

import torch

from common import canonical_slot_positions, field_dir, load_field, load_scene
from lift import diffuse_field


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-m", "--model_path", required=True)
    ap.add_argument("--field", default="light.pth")
    ap.add_argument("--out-name", default=None, help="default: <field>_smooth.pth")
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--neighbors", type=int, default=16)
    args = ap.parse_args()

    out_dir = field_dir(args.model_path)
    pack = load_field(out_dir / args.field)
    _, _, _, gaussians, _, _ = load_scene(args.model_path)
    nodes = (gaussians.get_anchor.detach().float().cpu() if pack["level"] == "anchor"
             else canonical_slot_positions(gaussians))
    assert nodes.shape[0] == pack["features"].shape[0], "field does not match the reconstruction"
    feats = diffuse_field(pack["features"].float(), nodes, pack["weight"].float(),
                          args.neighbors, args.iters, args.lam).half()
    out = {key: value for key, value in pack.items()
           if key not in ("anchor_dirs", "residual_basis", "residual_codes")}
    out.update(features=feats, readout={"kind": "neighbourhood_smoothing", "iters": args.iters,
                                        "lam": args.lam, "neighbors": args.neighbors,
                                        "source": args.field})
    name = args.out_name or args.field.replace(".pth", "_smooth.pth")
    torch.save(out, out_dir / name)
    print(f"[smooth] saved {out_dir / name}")


if __name__ == "__main__":
    main()
