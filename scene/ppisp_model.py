#
# PPISP integration (opt-in via optim_params.use_ppisp).
#
# Wraps NVIDIA's PPISP module (https://arxiv.org/abs/2601.18336,
# https://github.com/nv-tlabs/ppisp) — a physically-grounded photometric
# correction (per-frame exposure + per-camera vignetting/CRF + per-frame
# color-homography white-balance) with a CNN controller that predicts the
# per-frame terms for novel/test views from the rendered image itself. This
# generalizes to eval renders, unlike this codebase's existing
# optim_params.per_frame_exposure table (train-loss-only, never applied at
# eval) and the appearance_dim embedding (keyed by a training-only camera
# uid that collides across train/test splits).
#
# Camera identity is the raw two-digit rig camera id (0-13) parsed from the
# "images/<cam_id>/image.<pose_id>.<ext>" path convention already used by
# scene/sky_model.py's _camera_id and train.py's temporal-neighbor regex.
# ppisp_num_cameras should be sized to the full rig (14) regardless of how
# many physical cameras a given chunk actually contains — unused camera rows
# just stay at their zero-initialized identity and never receive gradients.
#
import re
from pathlib import Path

import torch

_CAM_ID_RE = re.compile(r"/(\d{2})/image\.")


def camera_id_from_path(image_path):
    m = _CAM_ID_RE.search(str(image_path or ""))
    return int(m.group(1)) if m else None


def _make_config(opt):
    from ppisp import PPISPConfig

    lr = float(getattr(opt, "ppisp_lr", 0.002))
    return PPISPConfig(
        use_controller=bool(getattr(opt, "ppisp_use_controller", True)),
        controller_distillation=bool(getattr(opt, "ppisp_controller_distillation", True)),
        controller_activation_ratio=float(getattr(opt, "ppisp_controller_activation_ratio", 0.8)),
        ppisp_lr=lr,
        scheduler_base_lr=lr,
        controller_lr=float(getattr(opt, "ppisp_controller_lr", 0.001)),
    )


def create_ppisp_model(opt, num_frames):
    if not bool(getattr(opt, "use_ppisp", False)):
        return None
    from ppisp import PPISP

    num_cameras = int(getattr(opt, "ppisp_num_cameras", 14))
    return PPISP(num_cameras=num_cameras, num_frames=num_frames, config=_make_config(opt))


def _checkpoint_path(model_path, iteration):
    ppisp_dir = Path(model_path) / "ppisp"
    if iteration and iteration > 0:
        candidate = ppisp_dir / f"iteration_{iteration}.pth"
        if candidate.exists():
            return candidate
    latest = ppisp_dir / "latest.pth"
    return latest if latest.exists() else None


def load_ppisp_model(opt, model_path, iteration=-1):
    if not bool(getattr(opt, "use_ppisp", False)) or not model_path:
        return None
    ckpt_path = _checkpoint_path(model_path, iteration)
    if ckpt_path is None:
        return None
    from ppisp import PPISP

    payload = torch.load(ckpt_path, map_location="cuda")
    model = PPISP.from_state_dict(payload["state_dict"], config=_make_config(opt))
    return model


def save_ppisp_model(ppisp_model, model_path, iteration):
    if ppisp_model is None:
        return
    out_dir = Path(model_path) / "ppisp"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"state_dict": ppisp_model.state_dict()}
    torch.save(payload, out_dir / f"iteration_{iteration}.pth")
    torch.save(payload, out_dir / "latest.pth")


def setup_ppisp_state(opt, pipe, num_frames, model_path=None, iteration=-1, logger=None, train=True):
    """Mirrors scene/sky_model.py's setup_sky_state. Returns
    (ppisp_model, optimizers, schedulers, controller_activation_iter);
    optimizers/schedulers/controller_activation_iter are None when
    train=False or PPISP is disabled. controller_activation_iter is in
    ABSOLUTE iteration terms (directly comparable to train.py's own
    `iteration` loop variable) — callers use it to freeze the scene/sky
    optimizers once controller-distillation begins."""
    ppisp_model = None
    resumed = False
    if model_path:
        ppisp_model = load_ppisp_model(opt, model_path, iteration)
        resumed = ppisp_model is not None
    if ppisp_model is None:
        ppisp_model = create_ppisp_model(opt, num_frames)
    if ppisp_model is None:
        if hasattr(pipe, "ppisp"):
            pipe.ppisp = None
        return None, None, None, None

    pipe.ppisp = ppisp_model
    if logger:
        logger.info(
            "PPISP enabled: num_cameras=%d num_frames=%d use_controller=%s "
            "controller_activation_ratio=%s",
            ppisp_model.num_cameras,
            ppisp_model.num_frames,
            ppisp_model.config.use_controller,
            ppisp_model.config.controller_activation_ratio,
        )
    if not train:
        ppisp_model.eval()
        return ppisp_model, None, None, None

    ppisp_model.train()
    optimizers = ppisp_model.create_optimizers()
    total_iterations = int(getattr(opt, "iterations", 40000))
    # PPISP is "fresh" if either this is a from-scratch run, or it's being
    # introduced for the first time inside an otherwise resumed/finetune run
    # (no ppisp checkpoint existed to load — e.g. graduating it onto an
    # already-trained full-scene checkpoint via a new finetune stage). In
    # that second case its own schedule (crucially controller_activation_step
    # = ratio * max_optimization_iters) must be sized to the number of steps
    # it will actually see THIS stage (base_offset = the resume point), not
    # opt.iterations (the absolute, carried-over target) — otherwise
    # activation is computed against the whole run's history and can trigger
    # immediately (if opt.iterations is small relative to the resume point)
    # or never (if opt.iterations is large) instead of near the end of this
    # stage. This bit us during graduation smoke-testing: with iteration
    # already at 520000 and opt.iterations=520050, the unadjusted formula
    # (ratio * opt.iterations = 468045) was already below the resume point,
    # so the scene froze from the very first step of the finetune.
    fresh_during_resume = not resumed and bool(iteration) and int(iteration) > 0
    schedule_iterations = max(1, total_iterations - int(iteration)) if fresh_during_resume else total_iterations
    base_offset = int(iteration) if fresh_during_resume else 0
    schedulers = ppisp_model.create_schedulers(optimizers, schedule_iterations)

    controller_activation_iter = None
    if ppisp_model.config.use_controller and ppisp_model.config.controller_distillation:
        controller_activation_iter = base_offset + int(
            ppisp_model.config.controller_activation_ratio * schedule_iterations
        )

    if resumed and iteration and int(iteration) > 0:
        # PPISP's own "has the controller activated" check reads
        # scheduler.last_epoch, which always starts at 0 on a freshly
        # constructed scheduler (it isn't part of the saved state_dict).
        # Fast-forward it to the resume point so activation state (and the
        # main-param LR schedule) reflects absolute progress rather than
        # iterations-since-resume — otherwise a controller already activated
        # in the base run would look untrained for the whole finetune stage.
        for _ in range(int(iteration)):
            for sched in schedulers:
                sched.step()
        if logger:
            logger.info("PPISP: fast-forwarded scheduler by %d steps for resume", int(iteration))
    if logger and controller_activation_iter is not None:
        logger.info("PPISP controller distillation will activate at absolute iteration %d", controller_activation_iter)
    return ppisp_model, optimizers, schedulers, controller_activation_iter


def apply_ppisp(pipe, image_chw, viewpoint_camera, frame_idx=None):
    """Apply PPISP (if enabled on pipe) to a rendered [3,H,W] image.

    frame_idx=None (default) is eval/novel-view mode: the trained controller
    predicts the per-frame terms (or identity, if the controller hasn't
    activated yet / is disabled). Pass viewpoint_camera.uid at train time to
    use that image's own fitted per-frame parameters.
    """
    ppisp_model = getattr(pipe, "ppisp", None)
    if ppisp_model is None:
        return image_chw
    camera_idx = camera_id_from_path(getattr(viewpoint_camera, "image_path", None))
    if camera_idx is None:
        return image_chw
    rgb_hwc = image_chw.permute(1, 2, 0)
    corrected = ppisp_model(rgb_hwc, camera_idx=camera_idx, frame_idx=frame_idx)
    return corrected.permute(2, 0, 1)
