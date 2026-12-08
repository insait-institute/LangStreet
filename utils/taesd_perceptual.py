from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv(n_in, n_out, **kwargs):
    return nn.Conv2d(n_in, n_out, 3, padding=1, **kwargs)


class Block(nn.Module):
    def __init__(self, n_in, n_out, use_midblock_gn=False):
        super().__init__()
        self.conv = nn.Sequential(
            conv(n_in, n_out),
            nn.ReLU(),
            conv(n_out, n_out),
            nn.ReLU(),
            conv(n_out, n_out),
        )
        self.skip = nn.Conv2d(n_in, n_out, 1, bias=False) if n_in != n_out else nn.Identity()
        self.fuse = nn.ReLU()
        self.pool = None
        if use_midblock_gn:
            hidden = n_in * 4
            self.pool = nn.Sequential(
                nn.Conv2d(n_in, hidden, 1, bias=False),
                nn.GroupNorm(4, hidden),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden, n_in, 1, bias=False),
            )

    def forward(self, x):
        if self.pool is not None:
            x = x + self.pool(x)
        return self.fuse(self.conv(x) + self.skip(x))


def Encoder(latent_channels=4, use_midblock_gn=False):
    mb_kw = dict(use_midblock_gn=use_midblock_gn)
    return nn.Sequential(
        conv(3, 64),
        Block(64, 64),
        conv(64, 64, stride=2, bias=False),
        Block(64, 64),
        Block(64, 64),
        Block(64, 64),
        conv(64, 64, stride=2, bias=False),
        Block(64, 64),
        Block(64, 64),
        Block(64, 64),
        conv(64, 64, stride=2, bias=False),
        Block(64, 64, **mb_kw),
        Block(64, 64, **mb_kw),
        Block(64, 64, **mb_kw),
        conv(64, latent_channels),
    )


def load_state_dict(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


class TAESDPerceptualLoss(nn.Module):
    def __init__(self, encoder_path, layers=2, latent_channels=4, max_side=512):
        super().__init__()
        encoder_path = Path(encoder_path)
        if not encoder_path.exists():
            raise FileNotFoundError(
                "TAESD encoder checkpoint not found: {}. "
                "Set optim_params.taesd_encoder_path to a valid taesd_encoder.pth.".format(encoder_path)
            )
        full_encoder = Encoder(latent_channels=latent_channels)
        full_encoder.load_state_dict(load_state_dict(encoder_path), strict=True)
        modules = list(full_encoder.children())
        if layers < 1 or layers > len(modules):
            raise ValueError("taesd_perceptual_layers must be in [1, {}], got {}".format(len(modules), layers))
        self.features = nn.Sequential(*modules[:layers]).eval()
        self.max_side = int(max_side)
        for param in self.parameters():
            param.requires_grad_(False)

    def prepare(self, image, mask):
        if mask is not None:
            image = image * mask.to(device=image.device, dtype=image.dtype)
        image = image.unsqueeze(0).clamp(0.0, 1.0)
        if self.max_side and max(image.shape[-2:]) > self.max_side:
            height, width = image.shape[-2:]
            scale = float(self.max_side) / float(max(height, width))
            size = (max(1, int(round(height * scale))), max(1, int(round(width * scale))))
            image = F.interpolate(image, size=size, mode="bilinear", align_corners=False)
        return image

    def forward(self, image, gt_image, mask=None):
        image_features = self.features(self.prepare(image, mask))
        with torch.no_grad():
            gt_features = self.features(self.prepare(gt_image, mask))
        return F.l1_loss(image_features, gt_features)
