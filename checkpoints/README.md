The released reconstructions and language fields go here. `tools/download_checkpoints.py` fetches them from
[Hugging Face](https://huggingface.co/datasets/INSAIT-Institute/LangStreet) and fills in the data path:

```bash
python tools/download_checkpoints.py --dataset kitti360 --data-root <kitti360>/city_format
python tools/download_checkpoints.py --dataset vkitti2  --data-root <vkitti2>/city_format
python tools/download_checkpoints.py --dataset waymo    --data-root <waymo>/city_format
```

```
checkpoints/
├── kitti360/
│   ├── seq0000_3713_4088/
│   │   ├── config.yaml
│   │   ├── splat/iteration_200000/        # splat.ply, color_mlp.pt, cov_mlp.pt, opacity_mlp.pt
│   │   ├── sky_model/iteration_200000.pth
│   │   ├── lang_feat/iteration_200000/    # light.pth, base.pth
│   │   └── text_embeds.npz
│   └── ...                                # 8 street windows
├── vkitti2/
│   ├── scene01/
│   └── ...                                # 5 clone scenes
└── waymo/
    ├── 003/
    └── ...                                # 11 segments
```

Each unit folder is a model directory: pass it with `-m` to `render.py`, `metrics.py` and every script in `lang/`.
Fields you build yourself are written next to the released ones in `<unit>/lang_feat/iteration_200000/`.
