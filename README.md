<div align="center">

<h1><img src="assets/logo.svg" height="42" align="top" alt=""> LangStreet</h1>

<h3><em>Persistent Language Fields for Anchor-Decoded Street Gaussians</em></h3>

<p>
  <a href="https://3dvconf.github.io/2027/">
    <img src="assets/logos/3dv2027.jpg" width="440" alt="3DV 2027, International Conference on 3D Vision, Thessaloniki, April 6-9, 2027">
  </a>
</p>

<p>
  <a href="https://arxiv.org/abs/2609.11616">
    <img src="https://img.shields.io/badge/Paper-3DV%202027-b31b1b.svg?style=flat-square" alt="Paper">
  </a>
  <a href="https://arxiv.org/abs/2609.11616">
    <img src="https://img.shields.io/badge/arXiv-2609.11616-4c8bf5.svg?style=flat-square" alt="arXiv">
  </a>
  <a href="https://insait-institute.github.io/LangStreet/">
    <img src="https://img.shields.io/badge/Project-Page-brightgreen.svg?style=flat-square" alt="Project Page">
  </a>
  <a href="https://huggingface.co/datasets/INSAIT-Institute/LangStreet">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Checkpoints-ffc107.svg?style=flat-square" alt="Checkpoints">
  </a>
  <img src="https://img.shields.io/badge/Rasterizer-gsplat%201.5.3-792ee5.svg?style=flat-square" alt="gsplat">
  <img src="https://img.shields.io/badge/Task-Open--Vocabulary%203D-00b4d8.svg?style=flat-square" alt="Task">
</p>

<p>
  <a href="https://runyiyang.github.io/">Runyi Yang</a><sup>1</sup> &nbsp;·&nbsp;
  <a href="https://vision.insait.ai/people/deheng-zhang/">Deheng Zhang</a><sup>1</sup> &nbsp;·&nbsp;
  <a href="https://vision.insait.ai/people/xiaoye-wang/">Xiaoye Wang</a><sup>1</sup> &nbsp;·&nbsp;
  <a href="https://vision.insait.ai/people/mengjiao-ma/">Mengjiao Ma</a><sup>1</sup> &nbsp;·&nbsp;
  <a href="https://ahupujr.github.io/">Lei Sun</a><sup>1</sup><br/>
  <a href="https://scholar.google.com/citations?user=N0WHQ2wAAAAJ">Kanzhi Wu</a><sup>2</sup> &nbsp;·&nbsp;
  <a href="https://vision.insait.ai/people/ajad-chhatkuli/">Ajad Chhatkuli</a><sup>1</sup> &nbsp;·&nbsp;
  <a href="https://vision.insait.ai/people/luc-van-gool/">Luc Van Gool</a><sup>1</sup> &nbsp;·&nbsp;
  <a href="https://vision.insait.ai/people/danda-paudel/">Danda Pani Paudel</a><sup>1</sup>
</p>

<p>
  <sup>1</sup>INSAIT, Sofia University "St. Kliment Ohridski" &nbsp;
  <sup>2</sup>vivo Mobile Communication Co., Ltd.
</p>

<p>
  <a href="https://insait.ai/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/logos/insait-dark.png">
      <img src="assets/logos/insait-light.png" height="56" alt="INSAIT">
    </picture>
  </a>
</p>

<img src="assets/teaser.jpg" width="96%" alt="LangStreet teaser">
<p><em>From posed RGB images and fixed pretrained priors, LangStreet assigns language to persistent anchors and slots
without scene labels. (a, b) An RGB observation and the language field. (c–e) Object, affordance and scene-level text
queries. (f) Semantic predictions across methods. (g) Accuracy against feature storage.</em></p>

</div>

---

## 🗞️ News

- `12/2026` 🔖 Reconstructions and language fields for KITTI-360 and Virtual KITTI 2 released on [Hugging Face](https://huggingface.co/datasets/INSAIT-Institute/LangStreet).
- `12/2026` 💻 Code released.
- `12/2026` 🎉 LangStreet is accepted at **3DV 2027**.

---

## 📖 Method

Language Gaussian fields assume that the primitive carrying semantics stays identifiable across views. Scalable
anchor-decoded representations break this assumption: persistent anchors generate view-conditioned child Gaussians
whose geometry and appearance vary with the camera. LangStreet builds the language field around **semantic
ownership**: transient children route observations, while persistent decoder slots and their parent anchors own the
language field. It needs posed RGB images and fixed pretrained priors, and no scene-specific semantic optimization or
scene labels.

<div align="center">
<img src="assets/pipeline.jpg" width="96%" alt="LangStreet overview">
</div>

- **Renderer-routed additive evidence.** Alpha-compositing responsibilities route the 2D language observations of
  every construction view to persistent slots. The unnormalized statistics are additive, so they sum exactly to the
  anchor marginal ([`lang/lift.py`](lang/lift.py)).
- **Direction-preserving hierarchical completion.** Weakly supported slots receive anchor-aligned evidence, allocated
  by sibling agreement and target-slot support; the anchor direction is preserved ([`lang/complete.py`](lang/complete.py)).
- **Anchor-relative coding.** Each anchor is a local semantic origin; slots store low-rank residual codes in a shared
  basis ([`lang/complete.py`](lang/complete.py)).

The same construction yields three variants:

| Variant | Stores | Dominant payload | Field file |
|:--------|:-------|:----------------:|:----------:|
| LangStreet (light) | one feature per anchor | `N·D` | `light.pth` |
| **LangStreet (base)** | anchor features + rank-`r` slot codes + basis | `N·D + N·K·r + D·r` | `base.pth` |
| LangStreet (max) | every completed slot feature | `N·K·D` | `max.pth` |

with `N` anchors, `K` slots per anchor and feature dimension `D` (`K = 10`, `D = 1152`, `r = 128` in the paper).

---

## 🛠️ Installation

```bash
git clone https://github.com/insait-institute/LangStreet.git
cd LangStreet

uv sync                      # Python 3.8, PyTorch 2.1.2 (CUDA 11.8), gsplat 1.5.3, resolved from uv.lock
# torch-scatter: the cu118 wheels live on the PyG index
uv pip install torch-scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.1.2+cu118.html

python -c "import torch, gsplat; print(torch.__version__, gsplat.__version__)"
```

gsplat compiles its CUDA extension on first use, so the machine needs a CUDA 11.8 toolkit and a matching host
compiler (GCC 11).

<details>
<summary><b>🔧 Optional components</b></summary>

- **2D observation models**, only for `lang/extract_features.py` and `lang/encode_text.py`: `uv sync --extra priors`
  installs `transformers`. SigLIP 2 (`google/siglip2-so400m-patch16-512`) is downloaded from the Hugging Face Hub on
  first use. [SAM 3](https://github.com/facebookresearch/sam3) is distributed separately: install it following its
  own instructions and pass the weights with `--sam3-checkpoint`. Lifting, completion, coding, querying and
  evaluation need neither model.
- **TAESD encoder**, only for training the KITTI-360 200k stage: download `taesd_encoder.pth` from
  [madebyollin/taesd](https://github.com/madebyollin/taesd) and pass it to `tools/make_config.py --taesd-encoder`.
- **Waymo labels**: `tools/extract_waymo_seg_gt.py` reads the raw TFRecords and needs
  `waymo-open-dataset-tf-2-12-0`, which pins dependencies that conflict with this environment. Run that one script
  in a separate environment.
</details>

---

## 📦 Datasets

> ⚠️ Please follow the licenses of the original datasets. This repository ships converters, not data.

Every scene is converted to one directory, and `<DATA_ROOT>` is the folder holding the scene directories of one
dataset.

<details>
<summary><b>📂 Scene directory structure</b></summary>

```
<DATA_ROOT>/<scene>/
├── transforms.json               # per-frame camera-to-world pose, intrinsics and train/test split
├── images/<cam>/<frame>.*        # posed RGB images
├── point_cloud.ply               # point cloud that initialises the reconstruction
├── language_features/            # 2D observations and text bank (lang/extract_features.py, lang/encode_text.py)
└── seg_gt_2d/<cam>/<frame>.png   # 2D labels (Virtual KITTI 2 and Waymo)
```
</details>

### 1) KITTI-360

Download [KITTI-360](https://www.cvlibs.net/datasets/kitti-360/) (perspective images, calibration, poses,
`data_2d_semantics` and `data_3d_semantics`). Eight street windows are evaluated.

| Unit | Sequence | Frames |
|:-----|:---------|:------:|
| `seq0000_3713_4088` | `2013_05_28_drive_0000_sync` | 3713–4088 |
| `seq0002_5991_6366` | `2013_05_28_drive_0002_sync` | 5991–6366 |
| `seq0004_3314_3689` | `2013_05_28_drive_0004_sync` | 3314–3689 |
| `seq0005_4727_5135` | `2013_05_28_drive_0005_sync` | 4727–5135 |
| `seq0006_785_1160` | `2013_05_28_drive_0006_sync` | 785–1160 |
| `seq0007_368_541` | `2013_05_28_drive_0007_sync` | 368–541 |
| `seq0009_5338_5713` | `2013_05_28_drive_0009_sync` | 5338–5713 |
| `seq0010_1842_2098` | `2013_05_28_drive_0010_sync` | 1842–2098 |

```bash
# 1. convert the rectified stereo pair of one window
python tools/convert_kitti360.py --kitti-root <KITTI-360> \
    --sequence 2013_05_28_drive_0000_sync --start-frame 3713 --end-frame 4088 \
    --out-root <kitti360>/city_format

# 2. initial point cloud from stereo depth (FoundationStereo; no LiDAR)
FOUNDATION_STEREO_REPO=<FoundationStereo> python tools/kitti360_stereo_init.py \
    --scene-dir <kitti360>/city_format/seq0000_3713_4088 --ckpt <model_best_bp2.pth>

# 3. sky masks (SAM 3)
python tools/sky_masks.py --scene-dir <kitti360>/city_format/seq0000_3713_4088 \
    --checkpoint-path <sam3.pt>
```

Steps 2 and 3 are needed for training only.

### 2) Virtual KITTI 2

Download [Virtual KITTI 2](https://europe.naverlabs.com/proxy-virtual-worlds-vkitti-2/) (RGB, depth, class
segmentation and the text files with intrinsics and extrinsics). The five `clone` scenes are evaluated: `Scene01`,
`Scene02`, `Scene06`, `Scene18`, `Scene20`.

```bash
python tools/convert_vkitti2.py --scene Scene01 --vkitti-root <vkitti2>
# -> <vkitti2>/city_format/scene01_clone
```

The converter exports the 2D labels as Cityscapes trainIds and seeds the point cloud from the released depth. The 3D
evaluation reads the raw depth of the held-out frames from `<vkitti2>/SceneXX/clone/frames/depth`.

### 3) Waymo

Eleven segments of the [Waymo Open Dataset](https://waymo.com/open/) (perception, with camera labels) are evaluated,
preprocessed with the EmerNeRF / NOTR tooling (all five cameras).

<details>
<summary><b>📋 Segment list</b></summary>

| Unit | Segment |
|:-----|:--------|
| `003` | `segment-10061305430875486848_1080_000_1100_000_with_camera_labels` |
| `005` | `segment-10072231702153043603_5725_000_5745_000_with_camera_labels` |
| `006` | `segment-10075870402459732738_1060_000_1080_000_with_camera_labels` |
| `007` | `segment-10082223140073588526_6140_000_6160_000_with_camera_labels` |
| `008` | `segment-10094743350625019937_3420_000_3440_000_with_camera_labels` |
| `009` | `segment-10096619443888687526_2820_000_2840_000_with_camera_labels` |
| `010` | `segment-10107710434105775874_760_000_780_000_with_camera_labels` |
| `011` | `segment-10153695247769592104_787_000_807_000_with_camera_labels` |
| `012` | `segment-10206293520369375008_2796_800_2816_800_with_camera_labels` |
| `013` | `segment-10212406498497081993_5300_000_5320_000_with_camera_labels` |
| `014` | `segment-1022527355599519580_4866_960_4886_960_with_camera_labels` |
</details>

```bash
python tools/convert_waymo.py --segment 003 --waymo-root <waymo>/processed/training \
    --out-root <waymo>/city_format

# 2D labels from the raw TFRecords (separate environment, see Installation);
# the manifest is a CSV with scene_id,segment_name columns
python tools/extract_waymo_seg_gt.py --segment 003 --raw-dir <waymo>/raw \
    --city-root <waymo>/city_format --manifest <manifest.csv>
```

---

## 🔖 Checkpoints

The reconstructions behind the KITTI-360, Virtual KITTI 2 and Waymo tables of the paper and their LangStreet (light) and
(base) language fields are on [Hugging Face](https://huggingface.co/datasets/INSAIT-Institute/LangStreet). Each KITTI-360 and Virtual KITTI 2 unit was downloaded again and
evaluated with this code; per-unit results are in [`CHECKPOINTS.md`](CHECKPOINTS.md).

| Dataset | Units | Config | Paper table | PSNR | 2D / 3D mIoU, LangStreet (base) | Download |
|:--------|:------|:-------|:-----------:|:----:|:-------------------------------:|:--------:|
| KITTI-360 | 8 street windows | [`configs/kitti360_mcmc_200k.yaml`](configs/kitti360_mcmc_200k.yaml) | Table 1a | 20.28 | 34.17 / 20.59 | [kitti360/](https://huggingface.co/datasets/INSAIT-Institute/LangStreet/tree/main/kitti360) |
| Virtual KITTI 2 | 5 `clone` scenes | [`configs/vkitti2_200k.yaml`](configs/vkitti2_200k.yaml) | Table 1b | 20.94 | 42.91 / 25.35 | [vkitti2/](https://huggingface.co/datasets/INSAIT-Institute/LangStreet/tree/main/vkitti2) |
| Waymo | 11 segments | [`configs/waymo_200k.yaml`](configs/waymo_200k.yaml) | Table 2 | 27.67 | 16.25 / – | [waymo/](https://huggingface.co/datasets/INSAIT-Institute/LangStreet/tree/main/waymo) |

```bash
python tools/download_checkpoints.py --dataset kitti360 --data-root <kitti360>/city_format
python tools/download_checkpoints.py --dataset vkitti2  --data-root <vkitti2>/city_format
python tools/download_checkpoints.py --dataset waymo    --data-root <waymo>/city_format
```

The script downloads to `checkpoints/<dataset>/<unit>/`, checks every file against the hashes listed by the repository and fills
the data path in `config.yaml`. Each unit is then a `<model>` directory that is ready for inference:

```bash
M=checkpoints/vkitti2/scene01
python lang/query.py -m $M --field base.pth --queries car "traffic sign"   # rendered text queries
python lang/eval_vkitti2_2d.py -m $M --field base.pth                      # 2D open-vocabulary mIoU
```

```
checkpoints/<dataset>/<unit>/
├── config.yaml
├── splat/iteration_200000/       # splat.ply (anchors), color_mlp.pt, cov_mlp.pt, opacity_mlp.pt
├── sky_model/iteration_200000.pth
├── lang_feat/iteration_200000/   # light.pth, base.pth
└── text_embeds.npz               # SigLIP 2 text bank of the benchmark vocabulary
```

File formats are described on the [dataset card](https://huggingface.co/datasets/INSAIT-Institute/LangStreet). LangStreet (max) is 5 to 10 times larger than (base) and is
not stored; build it as described under Language Field. Add `--reconstruction-only` to skip the fields. The Waymo
units hold the fields of the paper and were not evaluated again after the upload.

---

## 🧭 Language Field

`<model>` is a reconstruction directory (`checkpoints/<dataset>/<unit>` or the output of `train.py`) and `<scene>`
its converted scene directory. The reconstruction stays frozen in every step. The released units already contain
`light.pth`, `base.pth` and a text bank, so steps 1 to 3 are only needed to build a field yourself.

```bash
# 1. 2D language observations: SAM 3 proposes masks, SigLIP 2 embeds them; the text bank is encoded once
python lang/extract_features.py --scene-dir <scene> --sam3-checkpoint <sam3.pt>
python lang/encode_text.py --out <scene>/language_features/text_embeds.npz

# 2. slot evidence and its exact anchor marginal  ->  slots.pth, light.pth
python lang/lift.py -m <model> --level slot

# 3. completion and anchor-relative coding        ->  max.pth, base.pth
python lang/complete.py -m <model> --rank 128

# 4. open-vocabulary query
python lang/query.py -m <model> --field base.pth --queries "street lamp" "bench"
```

`python lang/lift.py -m <model> --level anchor` builds LangStreet (light) alone. Fields are written to
`<model>/lang_feat/iteration_<it>/`. A query is a dot product with a text embedding, so a new text bank needs
`encode_text.py` only; the field is not rebuilt. The scripts read `<model>/text_embeds.npz` if it exists and
`<scene>/language_features/text_embeds.npz` otherwise; `--text-embeds` selects another bank.

---

## 🚀 Evaluation

Held-out views of the reconstruction:

```bash
python render.py -m <model> --skip_train && python metrics.py -m <model>
```

2D open-vocabulary segmentation (rendered class scores):

```bash
python lang/eval_kitti360_2d.py -m <model> --field base.pth --kitti360-root <KITTI-360>
python lang/eval_vkitti2_2d.py  -m <model> --field base.pth
python lang/eval_waymo_2d.py    -m <model> --field base.pth
```

3D open-vocabulary segmentation (KITTI-360 accumulated semantic points, Virtual KITTI 2 back-projected held-out
depth). A 3D query accesses a persistent anchor or canonical slot through a readout policy, which is not part of the
stored field. The readout of each variant is fixed per dataset:

| Variant | KITTI-360 | Virtual KITTI 2 |
|:--------|:----------|:----------------|
| light | nearest anchor of the smoothed anchor field | same |
| base, max | nearest supported slot of the smoothed slot field, anchor fallback | nearest supported slot, anchor fallback |

```bash
# anchor fallback, used by every variant
python lang/smooth.py -m <model> --field light.pth                       # -> light_smooth.pth

# light
python lang/eval_kitti360_3d.py -m <model> --field light_smooth.pth --kitti360-root <KITTI-360>
python lang/eval_vkitti2_3d.py  -m <model> --field light_smooth.pth

# base / max on Virtual KITTI 2
python lang/eval_vkitti2_3d.py -m <model> --field base.pth --slot-level --fallback light_smooth.pth \
   

# base / max on KITTI-360
python lang/smooth.py -m <model> --field base.pth                        # -> base_smooth.pth
python lang/eval_kitti360_3d.py -m <model> --field base_smooth.pth --slot-level \
    --fallback light_smooth.pth --kitti360-root <KITTI-360>
```

Points that no address answers count as errors. Results are printed and saved next to the field as
`eval2d_<field>.json` and `eval3d_<field>.json`.

<details>
<summary><b>⚖️ Controlled baselines</b></summary>

`lang/lift.py` also builds the controlled estimator baselines on the same reconstruction and observations. They are
adaptations of each estimation principle to the anchor-decoded backbone, not reproductions of the original systems.

```bash
python lang/lift.py -m <model> --level slot --out-name feature3dgs.pth                        # Feature 3DGS style (raw slot field)
python lang/lift.py -m <model> --level slot --estimator center --out-name occam.pth           # Occam's LGS style
python lang/lift.py -m <model> --level slot --diffusion-iters 5 --out-name ludvig.pth         # LUDVIG style
python lang/lift.py -m <model> --level slot --estimator solver --solver-iters 6 --out-name sfs.pth  # Splat Feature Solver style
python lang/lift.py -m <model> --level slot --estimator median --out-name vala.pth            # VALA style
```
</details>

---

## 🏋️ Training

The reconstruction is an Octree-GS anchor decoder rasterized with gsplat. `tools/make_config.py` instantiates a config
template for one unit.

```bash
# Virtual KITTI 2
python tools/make_config.py --template configs/vkitti2_200k.yaml --unit scene01 \
    --data-root <vkitti2>/city_format --out outputs/scene01.yaml
python train.py --config outputs/scene01.yaml --output_model_path outputs/vkitti2/scene01

# Waymo
python tools/make_config.py --template configs/waymo_200k.yaml --unit 003 \
    --data-root <waymo>/city_format --out outputs/waymo_003.yaml
python train.py --config outputs/waymo_003.yaml --output_model_path outputs/waymo/003
```

KITTI-360 runs in two stages, a 40k seed stage and the 200k stage that starts from it:

```bash
python tools/make_config.py --template configs/kitti360_seed_40k.yaml --unit seq0000_3713_4088 \
    --data-root <kitti360>/city_format --out outputs/seq0000_seed.yaml
python train.py --config outputs/seq0000_seed.yaml --output_model_path outputs/kitti360_seed/seq0000_3713_4088

python tools/make_config.py --template configs/kitti360_mcmc_200k.yaml --unit seq0000_3713_4088 \
    --data-root <kitti360>/city_format --seed-model outputs/kitti360_seed/seq0000_3713_4088 \
    --taesd-encoder <taesd_encoder.pth> --out outputs/seq0000.yaml
python train.py --config outputs/seq0000.yaml --output_model_path outputs/kitti360/seq0000_3713_4088
```

---

## 📊 Main Results

Results as reported in the paper. All methods share reconstruction, observations, prompts, renderer and evaluator.
Bold and underline mark the best and second-best comparable results. *Build* is the incremental field construction
after reconstruction and 2D preprocessing; *Payload* counts the stored FP16 semantic variables.

<details open>
<summary><b>KITTI-360 (Table 1a)</b></summary>

| Method | PSNR ↑ | 2D mIoU ↑ | 3D mIoU ↑ | Build ↓ | Payload ↓ | FPS ↑ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Image Teacher (SAM3) | – | 32.91 | – | – | – | – |
| LangSplat (anchor) | 20.28 | 30.26 | 12.28 | 506.6 s | **1.29 GiB** | **861** |
| Feature 3DGS | 20.28 | **34.20** | 16.29 | 124.0 s | 12.90 GiB | 137 |
| OccamLGS | 20.28 | 33.33 | 15.28 | **13.3 s** | 12.90 GiB | 137 |
| LUDVIG | 20.28 | 33.27 | 16.27 | 235.0 s | 12.90 GiB | 137 |
| SFS | 20.28 | 33.64 | 13.67 | 153.9 min | 12.90 GiB | 137 |
| VALA | 20.28 | 33.64 | 15.75 | 95.3 min | 12.90 GiB | 137 |
| **LangStreet (light)** | 20.28 | 33.70 | 17.63 | <u>95.3 s</u> | **1.29 GiB** | <u>860</u> |
| **LangStreet (base)** | 20.28 | <u>34.19</u> | **20.62** | 22.3 min | <u>2.72 GiB</u> | 145 |
| **LangStreet (max)** | 20.28 | **34.20** | <u>20.56</u> | 154.6 s | 12.90 GiB | 137 |
</details>

<details open>
<summary><b>Virtual KITTI 2 (Table 1b)</b></summary>

| Method | PSNR ↑ | 2D mIoU ↑ | 3D mIoU ↑ | Build ↓ | Payload ↓ | FPS ↑ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Image Teacher (SAM3) | – | 42.69 | – | – | – | – |
| LangSplat (anchor) | 20.94 | 31.82 | 10.59 | 12.6 min | **0.57 GiB** | **1261** |
| Feature 3DGS | 20.94 | <u>42.86</u> | 22.32 | <u>153.2 s</u> | 5.69 GiB | 372 |
| OccamLGS | 20.94 | 41.78 | 22.10 | **17.5 s** | 5.69 GiB | 371 |
| LUDVIG | 20.94 | 41.39 | 22.71 | 174.8 s | 5.69 GiB | 372 |
| SFS | 20.94 | 42.67 | 18.38 | 187.3 min | 5.69 GiB | 372 |
| VALA | 20.94 | 42.37 | 21.96 | 95.3 min | 5.69 GiB | 371 |
| **LangStreet (light)** | 20.94 | 42.58 | 22.70 | 238.6 s | **0.57 GiB** | <u>1258</u> |
| **LangStreet (base)** | 20.94 | **42.87** | <u>25.25</u> | 281.0 s | <u>1.20 GiB</u> | 372 |
| **LangStreet (max)** | 20.94 | **42.87** | **25.30** | 165.4 s | 5.69 GiB | 371 |
</details>

<details>
<summary><b>Waymo (Table 2)</b></summary>

| Method | PSNR ↑ | 2D mIoU ↑ | Build ↓ | Payload ↓ | FPS ↑ |
|---|:---:|:---:|:---:|:---:|:---:|
| Image Teacher (SAM3) | – | 15.55 | – | – | – |
| LangSplat (anchor) | 27.67 | 7.95 | 17.0 min | **1.10 GiB** | **872** |
| Feature 3DGS | 27.67 | **16.27** | 147.9 s | 11.04 GiB | 144 |
| OccamLGS | 27.67 | 15.39 | **140.8 s** | 11.04 GiB | 144 |
| SFS | 27.67 | 14.06 | 349.6 min | 11.04 GiB | 144 |
| VALA | 27.67 | 16.06 | 180.1 min | 11.04 GiB | 144 |
| **LangStreet (light)** | 27.67 | 16.14 | <u>147.8 s</u> | **1.10 GiB** | <u>866</u> |
| **LangStreet (base)** | 27.67 | <u>16.25</u> | 795.5 s | <u>2.32 GiB</u> | 144 |
| **LangStreet (max)** | 27.67 | **16.27** | 168.3 s | 11.04 GiB | 144 |
</details>

---

## 📁 Repository Structure

```
LangStreet/
├── lang/                    # language field
│   ├── extract_features.py  #   2D observations (SAM 3 + SigLIP 2)
│   ├── encode_text.py       #   text bank
│   ├── lift.py              #   renderer-routed additive evidence (and controlled baselines)
│   ├── complete.py          #   hierarchical completion + anchor-relative coding
│   ├── smooth.py            #   3D readout smoothing
│   ├── readout3d.py         #   anchor and slot readouts
│   ├── query.py             #   open-vocabulary queries
│   └── eval_*.py            #   2D / 3D evaluation per dataset
├── tools/                   # dataset converters, config helper, checkpoint download
├── configs/                 # reconstruction config templates, one per benchmark
├── checkpoints/             # released reconstructions and language fields go here
├── train.py  render.py  metrics.py
└── scene/  gaussian_renderer/  arguments/  utils/    # anchor-decoded reconstruction (Octree-GS, gsplat)
```

---

## 📝 Citation

If you find this work useful, please consider citing:

```bibtex
@inproceedings{yang2027langstreet,
  title     = {LangStreet: Persistent Language Fields for Anchor-Decoded Street Gaussians},
  author    = {Yang, Runyi and Zhang, Deheng and Wang, Xiaoye and Ma, Mengjiao and Sun, Lei and Wu, Kanzhi and Chhatkuli, Ajad and Van Gool, Luc and Paudel, Danda Pani},
  booktitle = {International Conference on 3D Vision (3DV)},
  year      = {2027}
}
```

---

## 📄 License

`lang/`, `tools/` and `configs/` are released under the MIT license ([LICENSE](LICENSE)). The reconstruction code is
derived from 3D Gaussian Splatting (Inria / MPII) by way of Scaffold-GS and Octree-GS and remains under the original
license ([LICENSE-gaussian-splatting.md](LICENSE-gaussian-splatting.md)), which permits research and evaluation use
only. `LICENSE` lists the split.

---

## 🙏 Acknowledgements

The codebase builds on [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting),
[Scaffold-GS](https://github.com/city-super/Scaffold-GS), [Octree-GS](https://github.com/city-super/Octree-GS) and
[gsplat](https://github.com/nerfstudio-project/gsplat), and uses [SAM 3](https://github.com/facebookresearch/sam3) and
SigLIP 2 for the 2D observations.

---

<div align="center">
  <sub>3DV 2027</sub>
</div>
