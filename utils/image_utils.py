#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch

def mse(img1, img2):
    return (((img1 - img2)) ** 2).view(img1.shape[0], -1).mean(1, keepdim=True)

def psnr(img1, img2):
    mse = (((img1 - img2)) ** 2).view(img1.shape[0], -1).mean(1, keepdim=True)
    return 20 * torch.log10(1.0 / torch.sqrt(mse))

def masked_psnr(img1, img2, mask, eps=1e-8):
    if img1.dim() == 3:
        img1 = img1.unsqueeze(0)
    if img2.dim() == 3:
        img2 = img2.unsqueeze(0)

    if mask is None:
        return psnr(img1, img2)

    if mask.dim() == 2:
        mask = mask.unsqueeze(0).unsqueeze(0)
    elif mask.dim() == 3:
        mask = mask.unsqueeze(1)

    mask = mask.to(device=img1.device, dtype=img1.dtype)
    if mask.shape[0] == 1 and img1.shape[0] != 1:
        mask = mask.expand(img1.shape[0], -1, -1, -1)
    mask = mask.expand(-1, img1.shape[1], -1, -1)

    se = (img1 - img2) ** 2
    denom = mask.reshape(mask.shape[0], -1).sum(1, keepdim=True).clamp_min(1.0)
    masked_mse = (se * mask).reshape(se.shape[0], -1).sum(1, keepdim=True) / denom
    return 20 * torch.log10(1.0 / torch.sqrt(masked_mse.clamp_min(eps)))
