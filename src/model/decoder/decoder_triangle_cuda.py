"""
CUDA-backed triangle decoder.

Calls the differentiable Triangle-RaySplat rasterizer for every (batch, view)
combination. The Python prototype `decoder_triangle.DecoderTriangle` is kept
alongside this for debugging — swap to it if you need to compare the CUDA
rasterizer against a slow but pure-PyTorch oracle.
"""

from dataclasses import dataclass
from typing import Literal

import torch
from einops import rearrange
from jaxtyping import Float
from torch import Tensor

from ...dataset import DatasetCfg
from ..encoder.common.gaussian_adapter import Triangles
from .decoder import Decoder, DecoderOutput, DepthRenderingMode

from triangle_raysplat import raysplat_triangles


@dataclass
class DecoderTriangleCUDACfg:
    name: Literal["triangle_cuda"]


class DecoderTriangleCUDA(Decoder[DecoderTriangleCUDACfg]):
    """Triangle rasterizer with bubble + 2DTS-style window function.

    The rasterizer takes per-vertex (positions, opacities, γ, SH) and a
    fixed face index buffer. We loop over (batch, view) calling the
    rasterizer once per camera; each call is independent and parallelises
    across pixels and triangles internally.

    Matrix convention: the rasterizer wants row-major flat float[16] for
    both viewmatrix (w2c) and inv_viewmatrix (c2w). DepthSplat passes
    extrinsics as c2w in [B, V, 4, 4]; we invert to get w2c.
    """

    background_color: Float[Tensor, "3"]

    def __init__(
        self,
        cfg: DecoderTriangleCUDACfg,
        dataset_cfg: DatasetCfg,
    ) -> None:
        super().__init__(cfg, dataset_cfg)
        self.register_buffer(
            "background_color",
            torch.tensor(dataset_cfg.background_color, dtype=torch.float32),
            persistent=False,
        )

    def forward(
        self,
        triangles: Triangles,
        extrinsics: Float[Tensor, "batch view 4 4"],
        intrinsics: Float[Tensor, "batch view 3 3"],
        near: Float[Tensor, "batch view"],
        far: Float[Tensor, "batch view"],
        image_shape: tuple[int, int],
        depth_mode: DepthRenderingMode | None = None,
    ) -> DecoderOutput:
        b, v, _, _ = extrinsics.shape
        h, w = image_shape
        device = extrinsics.device

        # ---- Convert intrinsics to pixel-space.
        # DepthSplat stores intrinsics in normalised [0, 1] coordinates;
        # the rasterizer expects pixel coordinates. Scale fx/fy by W/H
        # and cx/cy by W/H (the intrinsic matrix layout matches OpenCV).
        scale = torch.tensor([w, h], dtype=torch.float32, device=device)
        intr_pix = intrinsics.clone()
        intr_pix[..., 0, 0] *= w   # fx
        intr_pix[..., 1, 1] *= h   # fy
        intr_pix[..., 0, 2] *= w   # cx
        intr_pix[..., 1, 2] *= h   # cy

        # ---- Faces are int64 in the encoder; rasterizer wants int32.
        faces_i32 = triangles.faces.to(torch.int32)

        all_images = []

        for bi in range(b):
            # Per-batch tensors (these have gradient — we slice, not detach)
            verts_b = triangles.vertices[bi].contiguous()        # [V_total, 3]
            harms_b = triangles.harmonics[bi].contiguous()       # [V_total, 3, D_SH]
            opac_b  = triangles.opacities[bi].contiguous()       # [V_total]
            gam_b   = triangles.gammas[bi].contiguous()          # [V_total]

            for vi in range(v):
                ext_c2w = extrinsics[bi, vi]                     # [4, 4]   c2w
                ext_w2c = torch.inverse(ext_c2w)                 # [4, 4]   w2c
                intr    = intr_pix[bi, vi]                       # [3, 3]

                color, _radii = raysplat_triangles(
                    vertices       = verts_b,
                    faces          = faces_i32,
                    harmonics      = harms_b,
                    opacities      = opac_b,
                    gammas         = gam_b,
                    viewmatrix     = ext_w2c.contiguous(),
                    inv_viewmatrix = ext_c2w.contiguous(),
                    intrinsics     = intr.contiguous(),
                    bg_color       = self.background_color,
                    image_height   = h,
                    image_width    = w,
                )
                all_images.append(color)

        color = torch.stack(all_images).reshape(b, v, 3, h, w)

        # Depth rendering: not yet implemented in the CUDA kernel.
        # When we add it, we'll write a per-pixel weighted-mean-depth
        # alongside out_color in the forward kernel and expose it here.
        depth = None
        if depth_mode is not None:
            raise NotImplementedError(
                "Depth rendering not yet implemented in DecoderTriangleCUDA. "
                "Use DecoderTriangle (the Python prototype) for depth, or add "
                "a depth output to the CUDA forward kernel."
            )

        return DecoderOutput(color=color, depth=depth)
