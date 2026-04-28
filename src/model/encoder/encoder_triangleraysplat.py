from dataclasses import dataclass
from typing import Literal, Optional, List

import torch
from einops import rearrange
from jaxtyping import Float
from torch import Tensor, nn

from ...dataset.shims.patch_shim import apply_patch_shim
from ...dataset.types import BatchedExample, DataShim
from ...geometry.projection import sample_image_grid
from .common.gaussian_adapter import TriangleAdapter, TriangleAdapterCfg, Triangles
from .encoder import Encoder
from .visualization.encoder_visualizer_depthsplat_cfg import EncoderVisualizerDepthSplatCfg

import torch.nn.functional as F

from .unimatch.mv_unimatch import MultiViewUniMatch
from .unimatch.dpt_head import DPTHead


@dataclass
class EncoderTriangleRaySplatCfg:
    name: Literal["triangleraysplat"]
    d_feature: int
    num_depth_candidates: int
    num_surfaces: int
    visualizer: EncoderVisualizerDepthSplatCfg
    triangle_adapter: TriangleAdapterCfg
    unimatch_weights_path: str | None
    downscale_factor: int
    shim_patch_size: int
    multiview_trans_attn_split: int
    costvolume_unet_feat_dim: int
    costvolume_unet_channel_mult: List[int]
    costvolume_unet_attn_res: List[int]
    depth_unet_feat_dim: int
    depth_unet_attn_res: List[int]
    depth_unet_channel_mult: List[int]

    # mv_unimatch
    num_scales: int
    upsample_factor: int
    lowest_feature_resolution: int
    depth_unet_channels: int
    grid_sample_disable_cudnn: bool

    # depthsplat color branch
    init_sh_input_img: bool
    feature_upsampler_channels: int
    triangle_regressor_channels: int


    # loss config
    supervise_intermediate_depth: bool
    return_depth: bool

    # only depth
    train_depth_only: bool

    # monodepth config
    monodepth_vit_type: str

    # multi-view matching
    local_mv_match: int
    
     # γ initialization
    init_gamma_moderate: bool = True   # bias γ output toward γ ≈ 5 at init

class EncoderTriangleRaySplat(Encoder[EncoderTriangleRaySplatCfg]):
    def __init__(self, cfg: EncoderTriangleRaySplatCfg) -> None:
        super().__init__(cfg)

        self.depth_predictor = MultiViewUniMatch(
            num_scales=cfg.num_scales,
            upsample_factor=cfg.upsample_factor,
            lowest_feature_resolution=cfg.lowest_feature_resolution,
            vit_type=cfg.monodepth_vit_type,
            unet_channels=cfg.depth_unet_channels,
            grid_sample_disable_cudnn=cfg.grid_sample_disable_cudnn,
        )

        if self.cfg.train_depth_only:
            return

        # Feature upsampler
        model_configs = {
            'vits': {'in_channels': 384,  'features': 64,  'out_channels': [48, 96, 192, 384]},
            'vitb': {'in_channels': 768,  'features': 96,  'out_channels': [96, 192, 384, 768]},
            'vitl': {'in_channels': 1024, 'features': 128, 'out_channels': [128, 256, 512, 1024]},
        }

        self.feature_upsampler = DPTHead(
            **model_configs[cfg.monodepth_vit_type],
            downsample_factor=cfg.upsample_factor,
            return_feature=True,
            num_scales=cfg.num_scales,
        )
        feature_upsampler_channels = model_configs[cfg.monodepth_vit_type]["features"]

        # Triangle adapter
        self.triangle_adapter = TriangleAdapter(cfg.triangle_adapter)

        # concat(img, depth, match_prob, features)
        in_channels = 3 + 1 + 1 + feature_upsampler_channels
        channels = self.cfg.triangle_regressor_channels

        modules = [
            nn.Conv2d(in_channels, channels, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, 1, 1),
        ]
        self.triangle_regressor = nn.Sequential(*modules)

        # Predicted per-pixel parameters: SH + 2D offset + opacity + γ
        # = d_in + 2 + 1 + 1
        num_triangle_parameters = self.triangle_adapter.d_in + 2 + 1 + 1

        in_channels = 3 + feature_upsampler_channels + channels + 1
        self.triangle_head = nn.Sequential(
            nn.Conv2d(in_channels, num_triangle_parameters, 3, 1, 1, padding_mode='replicate'),
            nn.GELU(),
            nn.Conv2d(num_triangle_parameters, num_triangle_parameters, 3, 1, 1, padding_mode='replicate'),
        )

        # Index layout of the head's output channels (last conv):
        #   [0]            opacity logit
        #   [1]            γ logit  (NEW)
        #   [2:4]          sub-pixel offset xy
        #   [4:4+d_in]     SH (d_in = 3 * d_sh)
        OPACITY_CH = 0
        GAMMA_CH   = 1

        if self.cfg.init_sh_input_img:
            # Zero everything from offset xy onwards. The DC SH gets
            # initialised at runtime to RGB2SH(input_image) inside the
            # adapter; this just keeps the network's contribution zero
            # at init.
            nn.init.zeros_(self.triangle_head[-1].weight[2:])
            nn.init.zeros_(self.triangle_head[-1].bias[2:])

        if self.cfg.init_gamma_moderate:
            # Bias γ output toward γ ≈ 5 at init.
            # Sigmoid maps to [γ_min, γ_max] = [1, 20]:
            #   target γ = 5  ⇒  sigmoid(x) = (5-1)/(20-1) = 4/19 ≈ 0.21
            #   ⇒  x = logit(0.21) ≈ -1.32
            nn.init.zeros_(self.triangle_head[-1].weight[GAMMA_CH:GAMMA_CH + 1])
            nn.init.constant_(self.triangle_head[-1].bias[GAMMA_CH:GAMMA_CH + 1], -1.32)

    def forward(
        self,
        context: dict,
        global_step: int,
        deterministic: bool = False,
        visualization_dump: Optional[dict] = None,
        scene_names: Optional[list] = None,
    ):
        device = context["image"].device
        b, v, _, h, w = context["image"].shape

        if v > 3:
            with torch.no_grad():
                xyzs = context["extrinsics"][:, :, :3, -1].detach()
                cameras_dist_matrix = torch.cdist(xyzs, xyzs, p=2)
                cameras_dist_index = torch.argsort(cameras_dist_matrix)
                cameras_dist_index = cameras_dist_index[:, :, :(self.cfg.local_mv_match + 1)]
        else:
            cameras_dist_index = None

        # ---- Depth prediction
        results_dict = self.depth_predictor(
            context["image"],
            attn_splits_list=[2],
            min_depth=1. / context["far"],
            max_depth=1. / context["near"],
            intrinsics=context["intrinsics"],
            extrinsics=context["extrinsics"],
            nn_matrix=cameras_dist_index,
        )

        depth_preds = results_dict['depth_preds']
        depth = depth_preds[-1]

        if self.cfg.train_depth_only:
            depths = rearrange(depth, "b v h w -> b v (h w) () ()")
            if self.cfg.supervise_intermediate_depth and len(depth_preds) > 1:
                num_depths = len(depth_preds)
                intermediate_depths = torch.cat(depth_preds[:(num_depths - 1)], dim=0)
                intermediate_depths = rearrange(intermediate_depths, "b v h w -> b v (h w) () ()")
                depths = torch.cat((intermediate_depths, depths), dim=0)
                b *= num_depths
            depths = rearrange(depths, "b v (h w) srf s -> b v h w srf s", h=h, w=w).squeeze(-1).squeeze(-1)
            return {"triangles": None, "depths": depths}

        # ---- Features
        features = self.feature_upsampler(
            results_dict["features_mono_intermediate"],
            cnn_features=results_dict["features_cnn_all_scales"][::-1],
            mv_features=results_dict["features_mv"][0] if self.cfg.num_scales == 1
                        else results_dict["features_mv"][::-1],
        )

        match_prob = results_dict['match_probs'][-1]
        match_prob = torch.max(match_prob, dim=1, keepdim=True)[0]
        match_prob = F.interpolate(match_prob, size=depth.shape[-2:], mode='nearest')

        # ---- Regressor
        concat = torch.cat((
            rearrange(context["image"], "b v c h w -> (b v) c h w"),
            rearrange(depth, "b v h w -> (b v) () h w"),
            match_prob,
            features,
        ), dim=1)
        out = self.triangle_regressor(concat)

        # ---- Head input
        out = torch.cat([
            out,
            rearrange(context["image"], "b v c h w -> (b v) c h w"),
            features,
            match_prob,
        ], dim=1)

        raw_output = self.triangle_head(out)
        raw_output = rearrange(raw_output, "(b v) c h w -> b v c h w", b=b, v=v)
        depths = rearrange(depth, "b v h w -> b v (h w) () ()")
        raw_params = rearrange(raw_output, "b v c h w -> b v (h w) c")

        if self.cfg.supervise_intermediate_depth and len(depth_preds) > 1:
            num_depths = len(depth_preds)
            intermediate_depths = torch.cat(depth_preds[:(num_depths - 1)], dim=0)
            intermediate_depths = rearrange(intermediate_depths, "b v h w -> b v (h w) () ()")
            depths = torch.cat((intermediate_depths, depths), dim=0)
            raw_params = torch.cat([raw_params] * num_depths, dim=0)
            b *= num_depths

        # ---- Channel layout (matches the head init above):
        #   [0]            opacity logit
        #   [1]            γ logit
        #   [2:4]          sub-pixel offset xy
        #   [4:]           SH params
        opacities = raw_params[..., :1].sigmoid().unsqueeze(-1)   # [B, V, P, 1, 1]
        raw_gammas = raw_params[..., 1]                           # [B, V, P]   (raw logit, activation in adapter)
        raw_params = raw_params[..., 2:]                          # [B, V, P, 2 + d_in]

        # ---- Sub-pixel offset
        xy_ray, _ = sample_image_grid((h, w), device)
        xy_ray = rearrange(xy_ray, "h w xy -> (h w) () xy")
        params = rearrange(raw_params, "... (srf c) -> ... srf c", srf=self.cfg.num_surfaces)
        offset_xy = params[..., :2].sigmoid()
        pixel_size = 1 / torch.tensor((w, h), dtype=torch.float32, device=device)
        xy_ray = xy_ray + (offset_xy - 0.5) * pixel_size

        sh_input_images = context["image"]

        # γ broadcasting helper: the adapter expects raw_gammas to broadcast
        # over the (srf, spp) dims that the rest of the params use. Add a
        # surface dim so it lines up with opacities/depths.
        raw_gammas_expanded = rearrange(raw_gammas, "b v p -> b v p ()")

        if self.cfg.supervise_intermediate_depth and len(depth_preds) > 1:
            context_extrinsics = torch.cat([context["extrinsics"]] * len(depth_preds), dim=0)
            context_intrinsics = torch.cat([context["intrinsics"]] * len(depth_preds), dim=0)
            raw_gammas_expanded = torch.cat([raw_gammas_expanded] * len(depth_preds), dim=0)

            triangles = self.triangle_adapter.forward(
                rearrange(context_extrinsics, "b v i j -> b v () () () i j"),
                rearrange(context_intrinsics, "b v i j -> b v () () () i j"),
                rearrange(xy_ray, "b v r srf xy -> b v r srf () xy"),
                depths,
                opacities,
                rearrange(params[..., 2:], "b v r srf c -> b v r srf () c"),
                rearrange(raw_gammas_expanded, "b v r srf -> b v r srf ()"),
                (h, w),
                input_images=sh_input_images.repeat(len(depth_preds), 1, 1, 1, 1)
                              if self.cfg.init_sh_input_img else None,
            )
        else:
            triangles = self.triangle_adapter.forward(
                rearrange(context["extrinsics"], "b v i j -> b v () () () i j"),
                rearrange(context["intrinsics"], "b v i j -> b v () () () i j"),
                rearrange(xy_ray, "b v r srf xy -> b v r srf () xy"),
                depths,
                opacities,
                rearrange(params[..., 2:], "b v r srf c -> b v r srf () c"),
                rearrange(raw_gammas_expanded, "b v r srf -> b v r srf ()"),
                (h, w),
                input_images=sh_input_images if self.cfg.init_sh_input_img else None,
            )

        if visualization_dump is not None:
            visualization_dump["depth"] = rearrange(depths, "b v (h w) srf s -> b v h w srf s", h=h, w=w)

        # Flatten per-batch into a single primitive list
        triangles = Triangles(
            vertices=rearrange(triangles.vertices, "b v r srf spp xyz -> b (v r srf spp) xyz"),
            faces=triangles.faces,
            harmonics=rearrange(triangles.harmonics, "b v r srf spp c d_sh -> b (v r srf spp) c d_sh"),
            opacities=rearrange(triangles.opacities, "b v r srf spp -> b (v r srf spp)"),
            gammas=rearrange(triangles.gammas, "b v r srf spp -> b (v r srf spp)"),
        )

        if self.cfg.return_depth:
            depths = rearrange(depths, "b v (h w) srf s -> b v h w srf s", h=h, w=w).squeeze(-1).squeeze(-1)
            return {"triangles": triangles, "depths": depths}

        return triangles

    def get_data_shim(self) -> DataShim:
        def data_shim(batch: BatchedExample) -> BatchedExample:
            batch = apply_patch_shim(
                batch,
                patch_size=self.cfg.shim_patch_size * self.cfg.downscale_factor,
            )
            return batch
        return data_shim

    @property
    def sampler(self):
        return None
