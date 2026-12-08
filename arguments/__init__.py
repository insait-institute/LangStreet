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

from argparse import ArgumentParser, Namespace
import sys
import os

class GroupParams:
    pass

class ParamGroup:
    def __init__(self, parser: ArgumentParser, name : str, fill_none = False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None 
            if shorthand:
                if t == bool:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, action="store_true")
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=t)
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action="store_true")
                else:
                    group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group

class ModelParams(ParamGroup): 
    def __init__(self, parser, sentinel=False):
        self.feat_dim = 32
        self.n_offsets = 10
        self.fork = 2

        self.use_feat_bank = False
        self._source_path = ""
        self.point_cloud_path = ""
        self.dynamic_mask_folder = ""
        self._model_path = ""
        self._images = "images"
        self._resolution = 1
        self.white_background = False
        self.random_background = False
        self.resolution_scales = [1.0]

        self.data_device = "cuda"
        self.eval = False
        self.ds = 1
        self.ratio = 1 # sampling the input point cloud
        self.undistorted = False 

        self.appearance_dim = 32
        self.add_opacity_dist = False
        self.add_cov_dist = False
        self.add_color_dist = False
        self.add_level = False
        
        self.extend = 1.1
        self.dist2level = 'round'
        self.base_layer = -1 # -1(adaptive) or 10 (default) or 0 ~ 
        self.visible_threshold = 0.0 # -1(adaptive) or 0.0 ~ 1.0
        self.update_ratio = 0.2

        self.progressive = False
        self.dist_ratio = 0.999 # 0.99/0.999
        self.levels = -1 # -1(adaptive) or 0 ~ 
        self.init_level = -1 # -1(adaptive) or 0 ~ levels-1
        self.extra_ratio = 0.25
        self.extra_up = 0.01
        
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g

class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.compute_cov3D_python = False
        self.debug = False
        super().__init__(parser, "Pipeline Parameters")

class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.iterations = 40_000
        self.position_lr_init = 0.0
        self.position_lr_final = 0.0
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = self.iterations
        
        self.offset_lr_init = 0.01
        self.offset_lr_final = 0.0001
        self.offset_lr_delay_mult = 0.01
        self.offset_lr_max_steps = self.iterations

        self.feature_lr = 0.0075
        self.opacity_lr = 0.02
        self.scaling_lr = 0.007
        self.rotation_lr = 0.002
        
        self.mlp_opacity_lr_init = 0.002
        self.mlp_opacity_lr_final = 0.00002  
        self.mlp_opacity_lr_delay_mult = 0.01
        self.mlp_opacity_lr_max_steps = self.iterations

        self.mlp_cov_lr_init = 0.004
        self.mlp_cov_lr_final = 0.004
        self.mlp_cov_lr_delay_mult = 0.01
        self.mlp_cov_lr_max_steps = self.iterations
        
        self.mlp_color_lr_init = 0.008
        self.mlp_color_lr_final = 0.00005
        self.mlp_color_lr_delay_mult = 0.01
        self.mlp_color_lr_max_steps = self.iterations

        self.mlp_color_lr_init = 0.008
        self.mlp_color_lr_final = 0.00005
        self.mlp_color_lr_delay_mult = 0.01
        self.mlp_color_lr_max_steps = self.iterations
        
        self.mlp_featurebank_lr_init = 0.01
        self.mlp_featurebank_lr_final = 0.00001
        self.mlp_featurebank_lr_delay_mult = 0.01
        self.mlp_featurebank_lr_max_steps = self.iterations

        self.appearance_lr_init = 0.05
        self.appearance_lr_final = 0.0005
        self.appearance_lr_delay_mult = 0.01
        self.appearance_lr_max_steps = self.iterations

        self.percent_dense = 0.01
        self.lambda_dssim = 0.2
        self.lambda_ssim = 0.0
        self.lambda_lpips = 0.0
        self.lpips_start_iter = 0
        self.lpips_interval = 1
        self.lpips_max_side = 512
        self.lambda_taesd_perceptual = 0.0
        self.taesd_perceptual_start_iter = 0
        self.taesd_perceptual_interval = 1
        self.taesd_perceptual_max_side = 512
        self.taesd_perceptual_layers = 2
        self.taesd_latent_channels = 4
        self.taesd_encoder_path = ""
        self.use_sky_mask_for_loss = True
        self.use_sky_model = False
        self.sky_model_type = "envmap"
        self.sky_envmap_height = 16
        self.sky_envmap_width = 64
        self.sky_lr_init = 0.01
        self.sky_lr_final = 0.001
        self.sky_lr_delay_mult = 0.01
        self.sky_lr_max_steps = self.iterations
        self.sky_tv_weight = 0.0
        self.sky_init_r = 0.55
        self.sky_init_g = 0.68
        self.sky_init_b = 0.85
        self.lambda_depth_normal_smooth = 0.0
        self.depth_normal_smooth_start_iter = 0
        self.depth_normal_smooth_edge_weight = 20.0
        self.lambda_depth = 0.0
        self.lambda_depth_final = 0.0
        self.depth_start_iter = 0
        self.depth_loss_type = "smooth_l1"
        self.depth_min_m = 0.1
        self.depth_max_m = 250.0
        self.depth_smooth_l1_beta = 1.0
        self.depth_require_reliable = False
        self.lambda_boundary = 0.0
        self.boundary_start_iter = 0
        self.boundary_ply_path = ""
        self.boundary_margin_m = 0.0
        self.boundary_sample_max_points = 200000
        self.boundary_include_offsets = True
        self.boundary_loss_type = "smooth_l1"
        self.boundary_smooth_l1_beta = 1.0
        self.gaussian_confidence_check = False
        self.gaussian_confidence_min_opacity = 0.01
        self.gaussian_confidence_min_visits = 20
        self.gaussian_confidence_max_prune_fraction = 0.15
        self.sky_prune_at_final = False
        self.sky_prune_camera_split = "all"
        self.sky_prune_cameras = "08 09 10 11 12 13"
        self.sky_prune_view_stride = 4
        self.sky_prune_max_views = 120
        self.sky_prune_ratio_threshold = 0.8
        self.sky_prune_min_observations = 3
        self.sky_prune_min_footprint_area = 32.0
        self.sky_prune_max_fraction = 0.25
        self.sky_prune_radius_scale = 1.0
        self.sky_prune_min_radius_px = 1.0
        self.sky_prune_max_radius_px = 64.0
        self.sky_prune_write_contribution_records = False
        self.sky_prune_max_contribution_records = 500000
        self.densify_update_strategy = "gradient"
        self.mcmc_birth_fraction = 0.02
        self.mcmc_max_births = 4096
        self.mcmc_min_births = 256
        self.mcmc_temperature = 1.0
        
        # for anchor densification
        self.start_stat = 500
        self.update_from = 1500
        self.coarse_iter = 10000
        self.coarse_factor = 1.5
        self.update_interval = 100
        self.update_until = 25000
        self.update_anchor = True

        self.min_opacity = 0.005
        self.success_threshold = 0.8
        self.densify_grad_threshold = 0.0002

        super().__init__(parser, "Optimization Parameters")

def get_combined_args(parser : ArgumentParser):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)

    try:
        cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print("Config file found: {}".format(cfgfilepath))
            cfgfile_string = cfg_file.read()
    except TypeError:
        print("Config file not found at")
        pass
    args_cfgfile = eval(cfgfile_string)

    merged_dict = vars(args_cfgfile).copy()
    for k,v in vars(args_cmdline).items():
        if v != None:
            merged_dict[k] = v
    return Namespace(**merged_dict)
