import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


class SkyEnvMap(nn.Module):
    def __init__(self, height=16, width=64, init_color=(0.55, 0.68, 0.85), camera_ids=None):
        super().__init__()
        self.height = int(height)
        self.width = int(width)
        init = torch.tensor(init_color, dtype=torch.float32).view(1, 3, 1, 1)
        init = init.expand(1, 3, self.height, self.width).contiguous().clamp(1e-4, 1.0 - 1e-4)
        self.logits = nn.Parameter(torch.logit(init))
        self.camera_ids = []
        if camera_ids:
            self.add_camera_exposure(camera_ids)

    def add_camera_exposure(self, camera_ids):
        """Per-camera affine on the envmap (rig cameras have very different
        exposures; a shared envmap otherwise can't fit the sky of all views).
        Identity-initialized: behavior is unchanged until trained."""
        self.camera_ids = [str(c) for c in camera_ids]
        dev = self.logits.device
        self.cam_log_gain = nn.ParameterDict(
            {c: nn.Parameter(torch.zeros(3, device=dev)) for c in self.camera_ids})
        self.cam_offset = nn.ParameterDict(
            {c: nn.Parameter(torch.zeros(3, device=dev)) for c in self.camera_ids})

    def _camera_id(self, viewpoint_camera):
        if not self.camera_ids:
            return None
        cam = Path(str(getattr(viewpoint_camera, "image_path", "") or "")).parent.name
        return cam if cam in self.cam_log_gain else None

    def forward(self, viewpoint_camera):
        directions = camera_ray_directions(viewpoint_camera)
        x, y, z = directions.unbind(dim=-1)
        u = torch.atan2(x, z) / math.pi
        v = -torch.asin(y.clamp(-1.0, 1.0)) / (0.5 * math.pi)
        grid = torch.stack((u, v), dim=-1).unsqueeze(0).to(dtype=self.logits.dtype)
        sky = F.grid_sample(
            torch.sigmoid(self.logits),
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).squeeze(0)
        cam = self._camera_id(viewpoint_camera)
        if cam is not None:
            gain = torch.exp(self.cam_log_gain[cam]).view(3, 1, 1)
            offset = self.cam_offset[cam].view(3, 1, 1)
            sky = (sky * gain + offset).clamp(0.0, 1.0)
        return sky

    def tv_loss(self):
        env = torch.sigmoid(self.logits)
        dx = (env[:, :, :, 1:] - env[:, :, :, :-1]).abs().mean()
        dy = (env[:, :, 1:, :] - env[:, :, :-1, :]).abs().mean()
        return dx + dy

    def capture(self):
        return {
            "type": "SkyEnvMap",
            "height": self.height,
            "width": self.width,
            "camera_ids": list(self.camera_ids),
            "state_dict": self.state_dict(),
        }


def maybe_add_camera_exposure(sky_model, opt):
    """Opt-in upgrade (optim_params.sky_per_camera_exposure: true) — adds
    identity-initialized per-camera exposure params to a (possibly just-loaded)
    sky model so resume runs can enable it."""
    if sky_model is None or not bool(getattr(opt, "sky_per_camera_exposure", False)):
        return sky_model
    if not getattr(sky_model, "camera_ids", []):
        ids = str(getattr(opt, "sky_exposure_camera_ids", "08 09 10 11 12 13")).split()
        sky_model.add_camera_exposure(ids)
    return sky_model


def camera_ray_directions(viewpoint_camera):
    h = int(viewpoint_camera.image_height)
    w = int(viewpoint_camera.image_width)
    device = viewpoint_camera.world_view_transform.device
    dtype = viewpoint_camera.world_view_transform.dtype
    ys, xs = torch.meshgrid(
        torch.arange(h, device=device, dtype=dtype),
        torch.arange(w, device=device, dtype=dtype),
        indexing="ij",
    )
    fx = w / (2.0 * math.tan(viewpoint_camera.FoVx * 0.5))
    fy = h / (2.0 * math.tan(viewpoint_camera.FoVy * 0.5))
    dirs_cam = torch.stack(
        (
            (xs + 0.5 - w * 0.5) / fx,
            -(ys + 0.5 - h * 0.5) / fy,
            torch.ones_like(xs),
        ),
        dim=-1,
    )
    dirs_cam = F.normalize(dirs_cam, dim=-1, eps=1e-6)
    viewmat = viewpoint_camera.world_view_transform.transpose(0, 1)
    c2w = torch.inverse(viewmat)
    dirs_world = torch.einsum("ij,hwj->hwi", c2w[:3, :3], dirs_cam)
    return F.normalize(dirs_world, dim=-1, eps=1e-6)


def create_sky_model(opt):
    if not bool(getattr(opt, "use_sky_model", False)):
        return None
    model_type = getattr(opt, "sky_model_type", "envmap")
    if model_type != "envmap":
        raise ValueError(f"Unsupported sky_model_type: {model_type}")
    return SkyEnvMap(
        height=getattr(opt, "sky_envmap_height", 16),
        width=getattr(opt, "sky_envmap_width", 64),
        init_color=(
            getattr(opt, "sky_init_r", 0.55),
            getattr(opt, "sky_init_g", 0.68),
            getattr(opt, "sky_init_b", 0.85),
        ),
    ).cuda()


def save_sky_model(sky_model, model_path, iteration):
    if sky_model is None:
        return
    out_dir = Path(model_path) / "sky_model"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = sky_model.capture()
    payload["iteration"] = int(iteration)
    torch.save(payload, out_dir / f"iteration_{iteration}.pth")
    torch.save(payload, out_dir / "latest.pth")


def load_sky_model(model_path, iteration=-1):
    sky_dir = Path(model_path) / "sky_model"
    if iteration is None or int(iteration) < 0:
        path = sky_dir / "latest.pth"
    else:
        path = sky_dir / f"iteration_{int(iteration)}.pth"
    if not path.exists():
        return None
    payload = torch.load(path, map_location="cuda")
    if payload.get("type") != "SkyEnvMap":
        raise ValueError(f"Unsupported saved sky model type: {payload.get('type')}")
    model = SkyEnvMap(height=payload["height"], width=payload["width"],
                      camera_ids=payload.get("camera_ids") or None).cuda()
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model
