#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Instantiate a reconstruction config for one benchmark unit.

    python tools/make_config.py --template configs/vkitti2_200k.yaml \
        --unit scene01 --data-root <vkitti2>/city_format --out outputs/scene01.yaml

``--data-root`` is the directory holding the converted scenes. The KITTI-360
200k stage additionally needs ``--seed-model`` (the output directory of the 40k
seed stage) and ``--taesd-encoder`` (see the README).
"""
import argparse
from pathlib import Path

# The units evaluated in the paper.
UNITS = {
    "kitti360": ["seq0000_3713_4088", "seq0002_5991_6366", "seq0004_3314_3689",
                 "seq0005_4727_5135", "seq0006_785_1160", "seq0007_368_541",
                 "seq0009_5338_5713", "seq0010_1842_2098"],
    "vkitti2": ["scene01", "scene02", "scene06", "scene18", "scene20"],
    "waymo": ["003", "005", "006", "007", "008", "009", "010", "011", "012", "013", "014"],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--template", type=Path, required=True)
    ap.add_argument("--unit", required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--seed-model", type=Path, default=None)
    ap.add_argument("--taesd-encoder", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    text = args.template.read_text()
    values = {"<UNIT>": args.unit, "<DATA_ROOT>": str(args.data_root.resolve()),
              "<SEED_MODEL>": args.seed_model and str(args.seed_model.resolve()),
              "<TAESD_ENCODER>": args.taesd_encoder and str(args.taesd_encoder.resolve())}
    for key, value in values.items():
        if key in text:
            if value is None:
                raise SystemExit(f"{args.template.name} needs --{key.strip('<>').lower().replace('_', '-')}")
            text = text.replace(key, value)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
