#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Download the released reconstructions and language fields.

    python tools/download_checkpoints.py --dataset kitti360 --data-root <kitti360>/city_format
    python tools/download_checkpoints.py --dataset vkitti2  --data-root <vkitti2>/city_format --units scene01
    python tools/download_checkpoints.py --dataset waymo    --data-root <waymo>/city_format

Each unit lands in ``<out>/<dataset>/<unit>/`` and is a model directory for
every script that takes ``-m``:

    config.yaml                        reconstruction config
    splat/iteration_200000/            splat.ply (anchors) and the decoder MLPs
    sky_model/iteration_200000.pth
    lang_feat/iteration_200000/        light.pth, base.pth (language fields)
    text_embeds.npz                    text bank of the benchmark vocabulary

``--data-root`` is the directory holding the converted scenes (see the README);
it replaces ``<DATA_ROOT>`` in the downloaded ``config.yaml``. Files are checked
against the hashes listed by the Hugging Face repository, and files that are
already complete are not downloaded again.
"""
import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

from make_config import UNITS

HUB = "https://huggingface.co"
NAME = "datasets/INSAIT-Institute/LangStreet"
REPO = f"{HUB}/{NAME}/resolve/main"
ITERATION = 200000
RECONSTRUCTION = ["config.yaml",
                  f"splat/iteration_{ITERATION}/splat.ply",
                  f"splat/iteration_{ITERATION}/color_mlp.pt",
                  f"splat/iteration_{ITERATION}/cov_mlp.pt",
                  f"splat/iteration_{ITERATION}/opacity_mlp.pt",
                  f"sky_model/iteration_{ITERATION}.pth"]
FIELDS = [f"lang_feat/iteration_{ITERATION}/light.pth",
          f"lang_feat/iteration_{ITERATION}/base.pth",
          "text_embeds.npz"]
RELEASED = ("kitti360", "vkitti2", "waymo")


def listed(prefix: str) -> dict:
    """Hash of every file under ``prefix`` as the repository lists it.

    Large files are stored with their SHA-256, small ones with their git blob id.
    """
    hashes, url = {}, f"{HUB}/api/{NAME}/tree/main/{prefix}?recursive=true"
    while url:
        with urllib.request.urlopen(url) as response:
            for entry in json.load(response):
                if entry["type"] == "file":
                    lfs = entry.get("lfs")
                    hashes[entry["path"]] = ("sha256", lfs["oid"]) if lfs else ("git", entry["oid"])
            link = response.headers.get("Link", "")
        url = link[link.find("<") + 1:link.find(">")] if 'rel="next"' in link else None
    return hashes


def matches(path: Path, expected) -> bool:
    kind, value = expected
    digest = hashlib.sha256() if kind == "sha256" else hashlib.sha1(b"blob %d\0" % path.stat().st_size)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest() == value


def fetch(url: str, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with urllib.request.urlopen(url) as response, open(part, "wb") as f:
        shutil.copyfileobj(response, f, 1 << 20)
    part.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=RELEASED)
    ap.add_argument("--units", nargs="+", default=None, help="default: every unit of the dataset")
    ap.add_argument("--data-root", type=Path, required=True,
                    help="directory holding the converted scenes of this dataset")
    ap.add_argument("--out", type=Path, default=Path("checkpoints"))
    ap.add_argument("--reconstruction-only", action="store_true",
                    help="skip the language fields and the text bank")
    args = ap.parse_args()

    units = args.units or UNITS[args.dataset]
    unknown = [u for u in units if u not in UNITS[args.dataset]]
    if unknown:
        raise SystemExit(f"unknown {args.dataset} units {unknown}; choose from {UNITS[args.dataset]}")

    files = RECONSTRUCTION + ([] if args.reconstruction_only else FIELDS)
    for unit in units:
        model = args.out / args.dataset / unit
        sums = listed(f"{args.dataset}/{unit}")
        for name in files:
            key = f"{args.dataset}/{unit}/{name}"
            target = model / (name + ".template" if name == "config.yaml" else name)
            if not (target.exists() and matches(target, sums[key])):
                print(f"  {key}", flush=True)
                fetch(f"{REPO}/{key}", target)
                if not matches(target, sums[key]):
                    raise SystemExit(f"checksum mismatch: {key}")
        template = model / "config.yaml.template"
        (model / "config.yaml").write_text(
            template.read_text().replace("<DATA_ROOT>", str(args.data_root.resolve())))
        template.unlink()
        print(f"{model}", flush=True)


if __name__ == "__main__":
    main()
