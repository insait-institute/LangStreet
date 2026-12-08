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

import os
import torch
from torch import nn
from functools import reduce
from utils.general_utils import inverse_sigmoid

class BasicModel:

    def setup_functions(self):
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log
        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid
        self.rotation_activation = torch.nn.functional.normalize

    def eval(self):
        return

    def train(self):
        return

    def set_appearance(self, num_cameras):
        self.embedding_appearance = None

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    def set_coarse_interval(self, opt):
        return

    def set_anchor_mask(self, *args):
        self._anchor_mask = torch.ones(self._anchor.shape[0], dtype=torch.bool, device="cuda")

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if  'mlp' in group['name'] or \
                'conv' in group['name'] or \
                'embedding' in group['name']:
                continue
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    # statis grad information to guide liftting.
    def training_statis(self, render_pkg, width, height):
        viewspace_point_tensor = render_pkg["viewspace_points"]
        update_filter = render_pkg["visibility_filter"]
        anchor_visible_mask = render_pkg["visible_mask"]
        offset_selection_mask = render_pkg["selection_mask"]
        opacity = render_pkg["opacity"]
        # update opacity stats

        temp_opacity = torch.zeros(offset_selection_mask.shape[0], dtype=torch.float32, device="cuda")
        temp_opacity[offset_selection_mask] = opacity.clone().view(-1).detach()

        temp_opacity = temp_opacity.view([-1, self.n_offsets])
        self.opacity_accum[anchor_visible_mask] += temp_opacity.sum(dim=1, keepdim=True)

        # update anchor visiting statis
        self.anchor_demon[anchor_visible_mask] += 1

        # update neural gaussian statis
        anchor_visible_mask = anchor_visible_mask.unsqueeze(dim=1).repeat([1, self.n_offsets]).view(-1)
        combined_mask = torch.zeros_like(self.offset_gradient_accum, dtype=torch.bool).squeeze(dim=1)
        combined_mask[anchor_visible_mask] = offset_selection_mask
        temp_mask = combined_mask.clone()
        combined_mask[temp_mask] = update_filter

        grad = viewspace_point_tensor.grad.squeeze(0) # [N, 2]
        grad[:, 0] *= width * 0.5
        grad[:, 1] *= height * 0.5
        grad_norm = torch.norm(grad[update_filter,:2], dim=-1, keepdim=True)
        self.offset_gradient_accum[combined_mask] += grad_norm
        self.offset_denom[combined_mask] += 1

    def maybe_mcmc_offset_proposals(self, grads_norm, offset_mask, opt):
        if getattr(opt, "densify_update_strategy", "gradient") != "mcmc":
            return grads_norm, offset_mask
        valid = offset_mask & torch.isfinite(grads_norm) & (grads_norm > 0)
        available = int(valid.sum().item())
        if available == 0:
            return grads_norm, offset_mask

        birth_fraction = float(getattr(opt, "mcmc_birth_fraction", 0.02))
        max_births = int(getattr(opt, "mcmc_max_births", 4096))
        min_births = int(getattr(opt, "mcmc_min_births", 256))
        requested = max(min_births, int(self.get_anchor.shape[0] * birth_fraction))
        num_births = min(available, max_births, requested)
        if num_births <= 0:
            return grads_norm, offset_mask

        weights = torch.zeros_like(grads_norm)
        weights[valid] = grads_norm[valid].clamp_min(1e-12)
        temperature = max(float(getattr(opt, "mcmc_temperature", 1.0)), 1e-6)
        if temperature != 1.0:
            weights[valid] = weights[valid].pow(1.0 / temperature)
        weights_sum = weights.sum()
        if not torch.isfinite(weights_sum) or weights_sum <= 0:
            return grads_norm, offset_mask

        sampled = torch.multinomial(weights / weights_sum, num_births, replacement=False)
        sampled_mask = torch.zeros_like(offset_mask)
        sampled_mask[sampled] = True
        proposal_grads = torch.zeros_like(grads_norm)
        proposal_grads[sampled] = float(getattr(opt, "densify_grad_threshold", 0.0002)) * 1.01
        return proposal_grads, sampled_mask

    def _mcmc_at_cap(self, opt):
        """True when the gsplat-MCMC strategy has reached its anchor budget (mcmc_cap_max)."""
        if getattr(opt, "densify_update_strategy", "gradient") != "gsplat_mcmc":
            return False
        cap_max = int(getattr(opt, "mcmc_cap_max", 0))
        return cap_max > 0 and self.get_anchor.shape[0] >= cap_max

    @torch.no_grad()
    def add_mcmc_noise(self, opt, iteration):
        """3DGS-MCMC (Kheradmand et al. 2024) position noise, adapted to Scaffold/Octree anchors.

        Perturbs anchor positions with covariance-shaped noise whose magnitude grows as the
        anchor's accumulated opacity drops -- so near-dead anchors explore (relocation-like)
        while confident anchors stay put -- scaled by the current anchor learning rate. No-op
        unless densify_update_strategy == 'gsplat_mcmc', anchors are being optimized
        (position lr > 0, i.e. posunfreeze), and we are inside the densification window.
        """
        if getattr(opt, "densify_update_strategy", "gradient") != "gsplat_mcmc":
            return
        if iteration <= int(getattr(opt, "start_stat", 0)) or iteration >= int(getattr(opt, "update_until", 1 << 60)):
            return
        noise_lr = float(getattr(opt, "mcmc_noise_lr", 5e5))
        if noise_lr <= 0:
            return
        anchor_lr = 0.0
        for group in self.optimizer.param_groups:
            if group.get("name") == "anchor":
                anchor_lr = float(group["lr"])
                break
        if anchor_lr <= 0:  # anchors frozen -> no MCMC exploration
            return
        N = self._anchor.shape[0]
        if N == 0:
            return
        # per-anchor opacity proxy (accumulated neural opacity / visits); >=~1 for active anchors
        if self.anchor_demon.shape[0] == N and self.opacity_accum.shape[0] == N:
            proxy = (self.opacity_accum / self.anchor_demon.clamp_min(1.0)).clamp(0.0, 1.0).view(-1)
        else:
            return  # accumulators out of sync (just grown/pruned) -> skip this step

        def op_sigmoid(x, k=100.0, x0=0.995):
            return 1.0 / (1.0 + torch.exp(-k * (x - x0)))

        gate = op_sigmoid(1.0 - proxy).unsqueeze(-1)  # ~1 for dead anchors, ~0 for confident ones
        scales = self.get_scaling[:, :3]  # anchor spatial extent [N,3]
        noise = torch.randn_like(self._anchor) * gate * (anchor_lr * noise_lr)
        try:
            from gsplat.cuda._wrapper import quat_scale_to_covar_preci
            covars, _ = quat_scale_to_covar_preci(
                self.get_rotation, scales, compute_covar=True, compute_preci=False, triu=False
            )  # [N, 3, 3]
            noise = torch.einsum("bij,bj->bi", covars, noise)
        except Exception:
            noise = noise * scales  # isotropic fallback shaped by anchor extent
        self._anchor.add_(noise)

    def confidence_prune_mask(self, opt, default_prune_mask, anchors_mask):
        if not bool(getattr(opt, "gaussian_confidence_check", False)):
            return default_prune_mask
        visits = self.anchor_demon.squeeze(dim=1)
        confidence = (self.opacity_accum.squeeze(dim=1) / visits.clamp_min(1.0)).nan_to_num(0.0)
        min_visits = float(getattr(opt, "gaussian_confidence_min_visits", 20))
        min_opacity = float(getattr(opt, "gaussian_confidence_min_opacity", 0.01))
        confidence_mask = (visits >= min_visits) & (confidence < min_opacity)
        prune_mask = default_prune_mask | (anchors_mask & confidence_mask)

        max_fraction = float(getattr(opt, "gaussian_confidence_max_prune_fraction", 0.15))
        if max_fraction <= 0:
            return prune_mask
        max_prune = int(max(1, self.get_anchor.shape[0] * max_fraction))
        if int(prune_mask.sum().item()) <= max_prune:
            return prune_mask

        candidate_idx = torch.nonzero(prune_mask, as_tuple=False).squeeze(1)
        candidate_conf = confidence[candidate_idx]
        keep_count = min(max_prune, candidate_idx.numel())
        selected_local = torch.topk(-candidate_conf, k=keep_count, largest=True).indices
        capped_mask = torch.zeros_like(prune_mask)
        capped_mask[candidate_idx[selected_local]] = True
        return capped_mask

    def _prune_anchor_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if  'mlp' in group['name'] or \
                'conv' in group['name'] or \
                'embedding' in group['name']:
                continue

            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                self.optimizer.state[group['params'][0]] = stored_state
                if group['name'] == "scaling":
                    scales = group["params"][0]
                    temp = scales[:,3:]
                    temp[temp>0.05] = 0.05
                    group["params"][0][:,3:] = temp
                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                if group['name'] == "scaling":
                    scales = group["params"][0]
                    temp = scales[:,3:]
                    temp[temp>0.05] = 0.05
                    group["params"][0][:,3:] = temp
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    # def get_remove_duplicates(self, grid_coords, selected_grid_coords_unique, use_chunk = True):

    #     if use_chunk:
    #         chunk_size = 4096
    #         max_iters = grid_coords.shape[0] // chunk_size + (1 if grid_coords.shape[0] % chunk_size != 0 else 0)
    #         remove_duplicates_list = []
    #         for i in range(max_iters):
    #             cur_remove_duplicates = (selected_grid_coords_unique.unsqueeze(1) == grid_coords[i*chunk_size:(i+1)*chunk_size, :]).all(-1).any(-1).view(-1)
    #             remove_duplicates_list.append(cur_remove_duplicates)
    #         remove_duplicates = reduce(torch.logical_or, remove_duplicates_list)
    #     else:
    #         remove_duplicates = (selected_grid_coords_unique.unsqueeze(1) == grid_coords).all(-1).any(-1).view(-1)
    #     return remove_duplicates

    def get_remove_duplicates(self, grid_coords, selected_grid_coords_unique, num_overlap=1, use_chunk=True):
        counts = torch.zeros(selected_grid_coords_unique.shape[0], dtype=torch.int, device=selected_grid_coords_unique.device)

        if use_chunk:
            chunk_size = 4096
            max_iters = grid_coords.shape[0] // chunk_size + (1 if grid_coords.shape[0] % chunk_size != 0 else 0)
            for i in range(max_iters):
                chunk = grid_coords[i * chunk_size:(i + 1) * chunk_size]
                matches = (selected_grid_coords_unique.unsqueeze(1) == chunk.unsqueeze(0)).all(-1)
                counts += matches.sum(dim=1)
        else:
            matches = (selected_grid_coords_unique.unsqueeze(1) == grid_coords.unsqueeze(0)).all(-1)
            counts = matches.sum(dim=1)

        remove_duplicates = counts >= num_overlap

        return remove_duplicates

    def map_to_int_level(self, pred_level, cur_level):
        if self.dist2level=='floor':
            int_level = torch.floor(pred_level).int()
            int_level = torch.clamp(int_level, min=0, max=cur_level)
        elif self.dist2level=='round':
            int_level = torch.round(pred_level).int()
            int_level = torch.clamp(int_level, min=0, max=cur_level)
        elif self.dist2level=='ceil':
            int_level = torch.ceil(pred_level).int()
            int_level = torch.clamp(int_level, min=0, max=cur_level)
        elif self.dist2level=='progressive':
            pred_level = torch.clamp(pred_level+1.0, min=0.9999, max=cur_level + 0.9999)
            int_level = torch.floor(pred_level).int()
            self._prog_ratio = torch.frac(pred_level).unsqueeze(dim=1)
            self.transition_mask = (self._level.squeeze(dim=1) == int_level)
        else:
            raise ValueError(f"Unknown dist2level: {self.dist2level}")

        return int_level

    def save_mlp_checkpoints(self, path):#split or unite
        return

    def load_mlp_checkpoints(self, path):
        return

    def clean(self):
        del self.opacity_accum
        del self.anchor_demon
        del self.offset_gradient_accum
        del self.offset_denom
        torch.cuda.empty_cache()
