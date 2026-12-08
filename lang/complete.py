#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Direction-preserving hierarchical completion (Sec. 4.2) and anchor-relative
coding (Sec. 4.3).

Reads the raw slot evidence and its exact anchor marginal written by
``lift.py --level slot`` and builds the two slot-level tiers:

    max.pth    every completed slot direction, stored explicitly
    base.pth   anchor directions + a shared rank-r basis + per-slot codes

Completion adds anchor-aligned evidence to each slot,

    eta_hat_nk = eta_nk + lambda_nk z_n,
    lambda_nk  = beta * R_n * mbar_n * mbar_n / (mbar_n + m_nk),
    R_n = ||eta_n|| / sum_k ||eta_nk||,      mbar_n = m_n / K,

so an unsupported slot inherits its anchor's direction, a well supported slot
keeps its own, and the summed slot evidence stays parallel to eta_n (Eq. 8).
Coding stores  q_nk = B^T (z_nk - z_n)  and decodes
z_nk = normalize(z_n + B q_nk)  with a rank-r orthonormal basis B fitted by a
truncated SVD of slot residuals.
"""
from __future__ import annotations

import argparse
import os
import time

import torch

from common import EPS, decode_base, evidence, field_dir, load_field


def complete(slots, anchors, beta: float, device):
    """Return (z_pool fp16 [N*K, D], m_hat [N*K], ||eta_hat|| / m_hat [N*K], R [N])."""
    z_s, m_s, r_s = evidence(slots)          # slot directions, support, ||eta_nk||
    z_a, m_a, r_a = evidence(anchors)        # anchor directions, support, ||eta_n||
    k = int(slots["n_offsets"])
    n, dim = z_a.shape
    assert z_s.shape[0] == n * k, f"{z_s.shape[0]} slots != {n} anchors x {k}"
    if float(m_s.sum()) == 0:
        raise SystemExit("[complete] the slot pack carries no evidence")

    agreement = (r_a / r_s.view(n, k).sum(1).clamp(min=EPS)).clamp(0.0, 1.0)   # R_n
    z_pool = torch.empty_like(z_s, dtype=torch.float16)
    m_hat = torch.empty_like(m_s)
    gamma_hat = torch.empty_like(m_s)
    rows = max(1, int(2 ** 22 // dim))
    for s in range(0, n, rows):
        e = min(s + rows, n)
        sl = slice(s * k, e * k)
        m_nk = m_s[sl].to(device)
        eta = z_s[sl].to(device) * r_s[sl].to(device)[:, None]
        z_n = z_a[s:e].to(device).repeat_interleave(k, dim=0)
        mbar = (m_a[s:e] / k).clamp(min=EPS).to(device).repeat_interleave(k)
        lam = (beta * agreement[s:e].to(device).repeat_interleave(k) * mbar
               * (mbar / (mbar + m_nk)))
        eta_hat = eta + lam[:, None] * z_n
        norm = eta_hat.norm(dim=-1).clamp(min=EPS)
        mass = m_nk + lam
        z_pool[sl] = (eta_hat / norm[:, None]).half().cpu()
        m_hat[sl] = mass.cpu()
        gamma_hat[sl] = (norm / mass.clamp(min=EPS)).clamp(max=1.0).cpu()
    return z_pool, m_hat, gamma_hat, agreement


def fit_codes(z_pool, z_a, k: int, rank: int, seed: int, device, sample: int = 200_000):
    """Fit the rank-r residual basis and code every slot. Returns (B [r, D], q [N*K, r], explained)."""
    total, dim = z_pool.shape
    generator = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randperm(total, generator=generator)[:min(sample, total)]
    if idx.numel() < rank or dim < rank:
        raise SystemExit(f"[complete] rank {rank} exceeds the sample ({idx.numel()}) or dimension ({dim})")
    residual = z_pool[idx].float() - z_a[idx // k].float()
    _, S, Vh = torch.linalg.svd(residual.to(device), full_matrices=False)
    basis = Vh[:rank].cpu()
    explained = float((S[:rank] ** 2).sum() / (S ** 2).sum())
    codes = torch.empty(total, rank, dtype=torch.float16)
    B = basis.to(device)
    rows = max(1, int(2 ** 24 // dim))
    for s in range(0, total, rows):
        e = min(s + rows, total)
        z_n = z_a[torch.arange(s, e) // k].float().to(device)
        codes[s:e] = ((z_pool[s:e].float().to(device) - z_n) @ B.T).half().cpu()
    return basis, codes, explained


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-m", "--model_path", required=True)
    ap.add_argument("--slots", default="slots.pth", help="raw slot evidence pack")
    ap.add_argument("--anchors", default="light.pth", help="anchor marginal pack")
    ap.add_argument("--beta", type=float, default=1e-3,
                    help="completion strength (the value used for the paper's fields)")
    ap.add_argument("--rank", type=int, default=128,
                    help="rank r of the anchor-relative code; 0 skips the base tier")
    ap.add_argument("--seed", type=int, default=0, help="seed of the basis-fitting subsample")
    ap.add_argument("--max-name", default="max.pth")
    ap.add_argument("--base-name", default="base.pth")
    args = ap.parse_args()
    if args.rank > 0:
        # make the SVD reproducible
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False

    out_dir = field_dir(args.model_path)
    slots = load_field(out_dir / args.slots)
    anchors = load_field(out_dir / args.anchors)
    if slots["level"] != "slot" or anchors["level"] != "anchor":
        raise SystemExit("[complete] --slots must be a slot pack and --anchors an anchor pack")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    k, n, dim = int(slots["n_offsets"]), anchors["features"].shape[0], anchors["features"].shape[1]
    meta = {key: slots[key] for key in ("n_offsets", "n_anchor", "feature_dim", "views_used",
                                        "extract_meta") if key in slots}

    t0 = time.perf_counter()
    z_pool, m_hat, gamma_hat, agreement = complete(slots, anchors, args.beta, device)
    empty = int((slots["weight"] == 0).sum())
    del slots
    seconds = time.perf_counter() - t0
    torch.save(dict(meta, level="slot", features=z_pool, weight=m_hat,
                    consistency=gamma_hat.half(),
                    completion={"beta": args.beta, "mean_agreement": float(agreement.mean())},
                    cost={"build_s": seconds}),
               out_dir / args.max_name)
    print(f"[complete] saved {out_dir / args.max_name} | mean R_n={agreement.mean():.3f} "
          f"completed {empty:,} unsupported slots | payload {n * k * dim * 2 / 2 ** 30:.2f} GiB")

    if args.rank > 0:
        z_a = anchors["features"]
        basis, codes, explained = fit_codes(z_pool, z_a, k, args.rank, args.seed, device)
        seconds = time.perf_counter() - t0
        payload = (n * dim + n * k * args.rank + args.rank * dim) * 2 / 2 ** 30
        torch.save(dict(meta, level="slot", weight=m_hat, consistency=gamma_hat.half(),
                        anchor_dirs=z_a.half(), residual_basis=basis.half(),
                        residual_codes=codes,
                        completion={"beta": args.beta, "mean_agreement": float(agreement.mean())},
                        coding={"rank": args.rank, "seed": args.seed, "explained_var": explained},
                        cost={"build_s": seconds}),
                   out_dir / args.base_name)
        print(f"[complete] saved {out_dir / args.base_name} | rank={args.rank} "
              f"explained={explained:.3f} | payload {payload:.2f} GiB")


if __name__ == "__main__":
    main()
