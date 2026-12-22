# LangStreet checkpoints

The release contains the reconstructions behind the KITTI-360, Virtual KITTI 2 and Waymo tables of the 3DV 2027 paper
and their language fields: 8 KITTI-360 street windows, the 5 Virtual KITTI 2 `clone` scenes and 11 Waymo segments.
They are hosted on [Hugging Face](https://huggingface.co/datasets/INSAIT-Institute/LangStreet).

Each unit holds

- the reconstruction: anchors (`splat.ply`), the three decoder MLPs (TorchScript), the sky model and the config;
- `light.pth`, the LangStreet (light) field of the paper, one feature per anchor;
- `base.pth`, the LangStreet (base) field: the completed slot field of the paper stored as anchor features and
  rank-128 slot codes, written with `fit_codes` of [`lang/complete.py`](lang/complete.py);
- `text_embeds.npz`, the SigLIP 2 text bank used for the evaluation.

LangStreet (max) is 5 to 10 times larger than (base) and is not stored.

The KITTI-360 and Virtual KITTI 2 results below were produced from a fresh download with

```bash
python tools/download_checkpoints.py --dataset <dataset> --data-root <DATA_ROOT>
M=checkpoints/<dataset>/<unit>
python render.py -m $M --skip_train && python metrics.py -m $M
```

followed by the evaluation commands of the [README](README.md#-evaluation) on `light.pth` and `base.pth`, on one
RTX A6000 (PyTorch 2.1.2, gsplat 1.5.3). They are shown with the corresponding row of the paper.

## KITTI-360 (Table 1a)

Mean over the units; mIoU is listed as LangStreet (light) / (base).

| | PSNR | 2D mIoU | 3D mIoU |
|:--|:-:|:-:|:-:|
| Released fields, this code | 20.28 | 33.68 / 34.17 | 17.63 / 20.59 |
| Paper | 20.28 | 33.70 / 34.19 | 17.63 / 20.62 |

| Unit | Anchors | PSNR | SSIM | LPIPS | 2D mIoU | 3D mIoU |
|:--|--:|:-:|:-:|:-:|:-:|:-:|
| [`seq0000_3713_4088`](https://huggingface.co/datasets/INSAIT-Institute/LangStreet/tree/main/kitti360/seq0000_3713_4088) | 599,748 | 20.36 | 0.693 | 0.392 | 38.43 / 38.88 | 13.09 / 17.41 |
| [`seq0002_5991_6366`](https://huggingface.co/datasets/INSAIT-Institute/LangStreet/tree/main/kitti360/seq0002_5991_6366) | 599,822 | 24.04 | 0.805 | 0.266 | 30.71 / 30.97 | 22.45 / 22.90 |
| [`seq0004_3314_3689`](https://huggingface.co/datasets/INSAIT-Institute/LangStreet/tree/main/kitti360/seq0004_3314_3689) | 599,446 | 20.95 | 0.749 | 0.309 | 26.76 / 26.89 | 17.20 / 19.03 |
| [`seq0005_4727_5135`](https://huggingface.co/datasets/INSAIT-Institute/LangStreet/tree/main/kitti360/seq0005_4727_5135) | 599,877 | 19.63 | 0.678 | 0.385 | 33.92 / 34.37 | 17.09 / 22.50 |
| [`seq0006_785_1160`](https://huggingface.co/datasets/INSAIT-Institute/LangStreet/tree/main/kitti360/seq0006_785_1160) | 599,646 | 19.21 | 0.712 | 0.371 | 36.79 / 37.28 | 18.66 / 22.76 |
| [`seq0007_368_541`](https://huggingface.co/datasets/INSAIT-Institute/LangStreet/tree/main/kitti360/seq0007_368_541) | 599,962 | 16.61 | 0.526 | 0.478 | 26.38 / 26.90 | 12.45 / 15.62 |
| [`seq0009_5338_5713`](https://huggingface.co/datasets/INSAIT-Institute/LangStreet/tree/main/kitti360/seq0009_5338_5713) | 599,894 | 21.61 | 0.754 | 0.306 | 43.34 / 43.95 | 24.83 / 26.04 |
| [`seq0010_1842_2098`](https://huggingface.co/datasets/INSAIT-Institute/LangStreet/tree/main/kitti360/seq0010_1842_2098) | 599,942 | 19.87 | 0.675 | 0.372 | 33.11 / 34.09 | 15.25 / 18.46 |

## Virtual KITTI 2 (Table 1b)

Mean over the units; mIoU is listed as LangStreet (light) / (base).

| | PSNR | 2D mIoU | 3D mIoU |
|:--|:-:|:-:|:-:|
| Released fields, this code | 20.94 | 42.62 / 42.91 | 22.69 / 25.35 |
| Paper | 20.94 | 42.58 / 42.87 | 22.70 / 25.25 |

| Unit | Anchors | PSNR | SSIM | LPIPS | 2D mIoU | 3D mIoU |
|:--|--:|:-:|:-:|:-:|:-:|:-:|
| [`scene01`](https://huggingface.co/datasets/INSAIT-Institute/LangStreet/tree/main/vkitti2/scene01) | 173,540 | 20.74 | 0.760 | 0.349 | 41.05 / 41.23 | 19.40 / 22.71 |
| [`scene02`](https://huggingface.co/datasets/INSAIT-Institute/LangStreet/tree/main/vkitti2/scene02) | 353,712 | 21.51 | 0.854 | 0.195 | 33.41 / 33.28 | 21.48 / 22.51 |
| [`scene06`](https://huggingface.co/datasets/INSAIT-Institute/LangStreet/tree/main/vkitti2/scene06) | 242,282 | 25.63 | 0.924 | 0.098 | 37.44 / 37.31 | 39.56 / 39.56 |
| [`scene18`](https://huggingface.co/datasets/INSAIT-Institute/LangStreet/tree/main/vkitti2/scene18) | 461,431 | 19.55 | 0.642 | 0.427 | 69.31 / 69.69 | 30.27 / 35.09 |
| [`scene20`](https://huggingface.co/datasets/INSAIT-Institute/LangStreet/tree/main/vkitti2/scene20) | 91,622 | 17.28 | 0.652 | 0.488 | 31.91 / 33.05 | 2.74 / 6.87 |

## Waymo (Table 2)

The Waymo units hold the fields of the paper: `light.pth` stores the paper's anchor features unchanged, and `base.pth`
is the paper's completed field coded with `fit_codes` (mean cosine similarity to the paper's field at least 0.9998 on
every unit). They were not evaluated again after the upload, so the values below are those of the paper. mIoU is the
2D mIoU of LangStreet (light) / (base); Waymo has no 3D evaluation.

| | PSNR | 2D mIoU |
|:--|:-:|:-:|
| Paper | 27.67 | 16.14 / 16.25 |

| Unit | Anchors | PSNR | SSIM | LPIPS | 2D mIoU |
|:--|--:|:-:|:-:|:-:|:-:|
| [`003`](https://huggingface.co/datasets/INSAIT-Institute/LangStreet/tree/main/waymo/003) | 580,608 | 24.87 | 0.809 | 0.367 | 20.84 / 20.97 |
| [`005`](https://huggingface.co/datasets/INSAIT-Institute/LangStreet/tree/main/waymo/005) | 102,345 | 22.14 | 0.790 | 0.475 | 13.55 / 14.37 |
| [`006`](https://huggingface.co/datasets/INSAIT-Institute/LangStreet/tree/main/waymo/006) | 284,372 | 25.58 | 0.834 | 0.410 | 18.74 / 19.07 |
| [`007`](https://huggingface.co/datasets/INSAIT-Institute/LangStreet/tree/main/waymo/007) | 157,354 | 30.46 | 0.749 | 0.424 | 13.81 / 13.87 |
| [`008`](https://huggingface.co/datasets/INSAIT-Institute/LangStreet/tree/main/waymo/008) | 1,214,522 | 31.63 | 0.900 | 0.178 | 16.60 / 15.64 |
| [`009`](https://huggingface.co/datasets/INSAIT-Institute/LangStreet/tree/main/waymo/009) | 597,018 | 23.99 | 0.763 | 0.458 | 25.42 / 25.75 |
| [`010`](https://huggingface.co/datasets/INSAIT-Institute/LangStreet/tree/main/waymo/010) | 210,396 | 29.87 | 0.718 | 0.446 | 11.83 / 12.15 |
| [`011`](https://huggingface.co/datasets/INSAIT-Institute/LangStreet/tree/main/waymo/011) | 95,666 | 26.74 | 0.899 | 0.381 | 12.83 / 13.00 |
| [`012`](https://huggingface.co/datasets/INSAIT-Institute/LangStreet/tree/main/waymo/012) | 113,041 | 29.24 | 0.738 | 0.423 | 4.62 / 4.59 |
| [`013`](https://huggingface.co/datasets/INSAIT-Institute/LangStreet/tree/main/waymo/013) | 1,282,809 | 30.54 | 0.895 | 0.216 | 20.65 / 20.73 |
| [`014`](https://huggingface.co/datasets/INSAIT-Institute/LangStreet/tree/main/waymo/014) | 1,005,746 | 29.34 | 0.890 | 0.254 | 18.62 / 18.67 |

## Checksums

SHA-256 of the reconstruction and field files of the KITTI-360 and Virtual KITTI 2 units. `tools/download_checkpoints.py`
checks every downloaded file against the hashes listed by the Hugging Face repository.

| File | SHA-256 |
|:--|:--|
| `kitti360/seq0000_3713_4088/splat/iteration_200000/splat.ply` | `39f2c6a060c2dee966c92e62c482f1aa1c9b1779c29cc23010284eca0f08e279` |
| `kitti360/seq0000_3713_4088/lang_feat/iteration_200000/light.pth` | `d87f7d4ca9f6c58d53c0dbfc842fc51cdf98a20c62940cf3ba504ce5b2a4f050` |
| `kitti360/seq0000_3713_4088/lang_feat/iteration_200000/base.pth` | `88fffdf60c1abcb9b6d056843a644de37539f2f9f978ade4540d3a4bdefe8eb6` |
| `kitti360/seq0002_5991_6366/splat/iteration_200000/splat.ply` | `6cfd312a1169e782354d43c7120528b465046f68750c9c73747c76f593d32265` |
| `kitti360/seq0002_5991_6366/lang_feat/iteration_200000/light.pth` | `ea7a43258f0f90aa0178f33f2299597157d20e67f5c38d43526f5ec4a59fe6fb` |
| `kitti360/seq0002_5991_6366/lang_feat/iteration_200000/base.pth` | `08d7f8c6db66d2afee0058a518b5815f31f251f33db841abe84dca4276d12bdd` |
| `kitti360/seq0004_3314_3689/splat/iteration_200000/splat.ply` | `a78843e289a23b998bab9768c16f392a5548cc6c652608f165477313fcad651e` |
| `kitti360/seq0004_3314_3689/lang_feat/iteration_200000/light.pth` | `513a1dcff24b4a01742e4d1f391b021d919cb74b4fe6d1edd15eb0adb5489251` |
| `kitti360/seq0004_3314_3689/lang_feat/iteration_200000/base.pth` | `d34c671394e9d1f562a053f4be639289795b3422ce1e41c6c1b284e3f5840f0e` |
| `kitti360/seq0005_4727_5135/splat/iteration_200000/splat.ply` | `668aa6ef374f7feb9f0ac00b8f29fd737ddb56db4dfe57f60977993c934aba34` |
| `kitti360/seq0005_4727_5135/lang_feat/iteration_200000/light.pth` | `33b9ec2f831a82585281885d69de817c1e84059399cc49a042437354a46b38e9` |
| `kitti360/seq0005_4727_5135/lang_feat/iteration_200000/base.pth` | `b49a5791869bbf0f42f590f1b25656556994b94578b8d812e633a0aaf9dc6d51` |
| `kitti360/seq0006_785_1160/splat/iteration_200000/splat.ply` | `e48a740545889a8a504226485299dc5592e1f15c759301166bd7df7e8f7d39a1` |
| `kitti360/seq0006_785_1160/lang_feat/iteration_200000/light.pth` | `6ab306602c217b24bd207339c956fbe8f496b6362591cc5d5da907ae11ba44cc` |
| `kitti360/seq0006_785_1160/lang_feat/iteration_200000/base.pth` | `618b93a420f63df569ea01dec4d599dc2e7995d0ebaeead845dd9098dd40a71d` |
| `kitti360/seq0007_368_541/splat/iteration_200000/splat.ply` | `3a802998bdb0605c15414c0f65ee85367dba090e59da3485330d4036506a0fb4` |
| `kitti360/seq0007_368_541/lang_feat/iteration_200000/light.pth` | `2e0f91fad644c4f58599c635c242eea2ebd5b9d4873448b605bdaf90fdcb796a` |
| `kitti360/seq0007_368_541/lang_feat/iteration_200000/base.pth` | `80fa57539a13da808697f9535206910858e8eec29a160c8db1fe1c19768bc8b5` |
| `kitti360/seq0009_5338_5713/splat/iteration_200000/splat.ply` | `bf2d472a83920f400b5a92c80aa79be04e39e650d86dcf0d0a16e624327a9b01` |
| `kitti360/seq0009_5338_5713/lang_feat/iteration_200000/light.pth` | `873bd8dd7445f2c33f292cc45fd8be3c00205a849d7c6880d10ad276ad673e9e` |
| `kitti360/seq0009_5338_5713/lang_feat/iteration_200000/base.pth` | `696daa63d4c4e08fd37b3e73784219ef063be55e5c3bdaaf9a5c7afc54bc760e` |
| `kitti360/seq0010_1842_2098/splat/iteration_200000/splat.ply` | `020e5611c757701484222cee0619f47d7788a083ea047704005db1be645f1ba1` |
| `kitti360/seq0010_1842_2098/lang_feat/iteration_200000/light.pth` | `18b38be71b9277faf042f23b93c8ff9eb1a680f6ca3ef17c416f6325a3fe56a2` |
| `kitti360/seq0010_1842_2098/lang_feat/iteration_200000/base.pth` | `0ffb501a37669b106fff0b0ec4eec71c96921d3b7c96d4f20e33cc63648db414` |
| `vkitti2/scene01/splat/iteration_200000/splat.ply` | `80d3f179d99eb8bbc55d05b76dfdc94be2bc4b2aab38db574fd0cf73203d89f0` |
| `vkitti2/scene01/lang_feat/iteration_200000/light.pth` | `19f8e5e5950b21ab3fc2ac319037f12b657e4a63a964c56ccd7acc0cccf4e16a` |
| `vkitti2/scene01/lang_feat/iteration_200000/base.pth` | `632f0fe1a0bf2249672bb41ee5bc585237430c4edf3da0da7f324a5ffee30a53` |
| `vkitti2/scene02/splat/iteration_200000/splat.ply` | `acc951bce0156ace28300a3f3f1f499d1884d84118fd6eb89c473a7d449cff0e` |
| `vkitti2/scene02/lang_feat/iteration_200000/light.pth` | `df41e5291d69ca6d3c6a7fc665331734ee3d1ae157cded9c13563b297de6971d` |
| `vkitti2/scene02/lang_feat/iteration_200000/base.pth` | `6ac47949957dabeabe2de16ba1f155c153536129f0078163cfd252008eb9af63` |
| `vkitti2/scene06/splat/iteration_200000/splat.ply` | `b04e9333a6a54654c97d14aee20d3b2a06555ad6e100388a9b617c3910c9c9bc` |
| `vkitti2/scene06/lang_feat/iteration_200000/light.pth` | `821eca29c7ab537ca8cbd0bc4e6efbc79560aab68a44ca2767d7d43d20218e52` |
| `vkitti2/scene06/lang_feat/iteration_200000/base.pth` | `5e731c7f10e7bb98a24f450e49be75d14f570971ec1a86417b3deb0e8f044e4f` |
| `vkitti2/scene18/splat/iteration_200000/splat.ply` | `710ef965fa464f2dfb80b4f3008360510e64f9067efc8200650f94b9bcd81a8d` |
| `vkitti2/scene18/lang_feat/iteration_200000/light.pth` | `613aef247ea68a4a142ae4f5918dd1c40fa3b15f145e3ec9e0383e9d5cc76837` |
| `vkitti2/scene18/lang_feat/iteration_200000/base.pth` | `324cf144ec1092d42ed4f6350a260af27828b58766c3b27e1f8743efc8e36a95` |
| `vkitti2/scene20/splat/iteration_200000/splat.ply` | `b665b1c55a6b2b51a0ddf8472648907cc26c053636a66870b477cc448f9611f8` |
| `vkitti2/scene20/lang_feat/iteration_200000/light.pth` | `01b71922d60639552e2f6200dfbb834401898e9d1a1a50e4056fbfe3aeaa71ec` |
| `vkitti2/scene20/lang_feat/iteration_200000/base.pth` | `93607500e35e2d78173dfed2c299bc8198ef716380140a04daf1ff3103b2f718` |
