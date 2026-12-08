#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Encode a text bank with the SigLIP 2 text tower.

Writes an ``.npz`` with unit embeddings, so querying and evaluating a field
never needs ``transformers``. Replacing the text bank changes only the dot
products at query time; the field is not rebuilt.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from vocab import DEFAULT_QUERIES, PROMPT_TEMPLATE


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True,
                    help="e.g. <scene>/language_features/text_embeds.npz")
    ap.add_argument("--queries", nargs="+", default=None,
                    help="default: the evaluation classes of all three datasets "
                         "and a long-tail street vocabulary")
    ap.add_argument("--siglip-model", default="google/siglip2-so400m-patch16-512")
    ap.add_argument("--template", default=PROMPT_TEMPLATE)
    args = ap.parse_args()

    import torch
    from transformers import AutoModel, AutoProcessor

    queries = args.queries or DEFAULT_QUERIES
    model = AutoModel.from_pretrained(args.siglip_model, torch_dtype=torch.float16).eval().cuda()
    processor = AutoProcessor.from_pretrained(args.siglip_model)
    inputs = processor(text=[args.template.format(q) for q in queries],
                       padding="max_length", return_tensors="pt").to("cuda")
    with torch.no_grad():
        f = model.get_text_features(**inputs)
    if not torch.is_tensor(f):
        pooled = getattr(f, "pooler_output", None)
        f = pooled if pooled is not None else f[0]
    embeds = torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, queries=np.array(queries), embeds=embeds.astype(np.float32),
             model=np.array(args.siglip_model))
    print(f"[text] saved {args.out}: {len(queries)} queries")


if __name__ == "__main__":
    main()
