from dataclasses import dataclass

import torch
from einops import einsum, rearrange
from jaxtyping import Float
from torch import Tensor, nn
import torch.nn.functional as F

from ....geometry.projection import get_world_rays
from ....misc.sh_rotation import rotate_sh
from .gaussians import build_covariance


def RGB2SH(rgb):
    C0 = 0.28209479177387814
    return (rgb - 0.5) / C0


@dataclass
class Triangles:
    vertices: Float[Tensor, "*batch 3"]
    faces: Tensor   # [num_faces, 3]
    harmonics: Float[Tensor, "*batch 3 _"]
    opacities: Float[Tensor, "*batch"]
    gammas: Float[Tensor, "*batch"]   # per-vertex γ, already activated (> 0)


@dataclass
class TriangleAdapterCfg:
    sh_degree: int
    gamma_min: float = 1.0     # lower bound after sigmoid scaling
    gamma_max: float = 20.0    # upper bound after sigmoid scaling


def build_faces(h: int, w: int, num_views: int, device: torch.device) -> Tensor:
    """Build triangle face indices from a pixel grid.
    Each 2x2 quad of adjacent pixels forms 2 triangles.
    """
    i, j = torch.meshgrid(
        torch.arange(h - 1, device=device),
        torch.arange(w - 1, device=device),
        indexing="ij",
    )
    i = i.reshape(-1)
    j = j.reshape(-1)

    top_left     = i * w + j
    top_right    = i * w + (j + 1)
    bottom_left  = (i + 1) * w + j
    bottom_right = (i + 1) * w + (j + 1)

    tri1 = torch.stack([top_left, top_right, bottom_right], dim=-1)
    tri2 = torch.stack([top_left, bottom_right, bottom_left], dim=-1)

    faces_single_view = torch.cat([tri1, tri2], dim=0)

    if num_views == 1:
        return faces_single_view.long()

    all_faces = []
    pixels_per_view = h * w
    for v in range(num_views):
        all_faces.append(faces_single_view + v * pixels_per_view)

    return torch.cat(all_faces, dim=0).long()


class TriangleAdapter(nn.Module):
    """Replaces GaussianAdapter — no scales, rotations, or covariance.
    Builds triangle face connectivity from the pixel grid and applies the
    γ activation that the rasterizer expects (positive scalar in
    [gamma_min, gamma_max]).
    """
    cfg: TriangleAdapterCfg

    def __init__(self, cfg: TriangleAdapterCfg):
        super().__init__()
        self.cfg = cfg

        # SH bias mask — degree-0 stays at 1.0, higher orders get suppressed
        self.register_buffer(
            "sh_mask",
            torch.ones((self.d_sh,), dtype=torch.float32),
            persistent=False,
        )
        for degree in range(1, self.cfg.sh_degree + 1):
            self.sh_mask[degree ** 2:(degree + 1) ** 2] = 0.1 * 0.25 ** degree

        # Cache for face indices (rebuilt only when shape changes)
        self._cached_faces = None
        self._cached_faces_key = None

    def forward(
        self,
        extrinsics: Float[Tensor, "*#batch 4 4"],
        intrinsics: Float[Tensor, "*#batch 3 3"] | None,
        coordinates: Float[Tensor, "*#batch 2"],
        depths: Float[Tensor, "*#batch"] | None,
        opacities: Float[Tensor, "*#batch"],
        raw_gaussians: Float[Tensor, "*#batch _"],   # only contains SH
        raw_gammas: Float[Tensor, "*#batch"],        # raw γ logits from encoder
        image_shape: tuple[int, int],
        eps: float = 1e-8,
        point_cloud: Float[Tensor, "*#batch 3"] | None = None,
        input_images: Tensor | None = None,
    ) -> Triangles:
        h, w = image_shape

        # ---- SH (DC + higher orders, with input-image init for DC)
        sh = raw_gaussians
        sh = rearrange(sh, "... (xyz d_sh) -> ... xyz d_sh", xyz=3)
        sh = sh.broadcast_to((*opacities.shape, 3, self.d_sh)) * self.sh_mask
        if input_images is not None:
            imgs = rearrange(input_images, "b v c h w -> b v (h w) () () c")
            sh[..., 0] = sh[..., 0] + RGB2SH(imgs)

        # ---- γ activation: sigmoid scaled to [gamma_min, gamma_max].
        # Bounded range avoids exploding γ (which would kill vertex
        # gradients near edges) and gives polarization losses a meaningful
        # upper limit.
        gamma_min = self.cfg.gamma_min
        gamma_max = self.cfg.gamma_max
        gammas = gamma_min + (gamma_max - gamma_min) * torch.sigmoid(raw_gammas)

        # ---- Vertex positions from depth unprojection
        origins, directions = get_world_rays(coordinates, extrinsics, intrinsics)
        vertices = origins + directions * depths[..., None]

        # ---- Rotate SH into world frame
        c2w_rotations = extrinsics[..., :3, :3]
        harmonics = rotate_sh(sh, c2w_rotations[..., None, :, :])

        num_views = vertices.shape[1]
        faces = self.get_faces(h, w, num_views, vertices.device)

        return Triangles(
            vertices=vertices,
            faces=faces,
            harmonics=harmonics,
            opacities=opacities,
            gammas=gammas,
        )

    def get_faces(self, h: int, w: int, num_views: int, device: torch.device) -> Tensor:
        """Get cached face indices, rebuilding if image shape changed."""
        key = (h, w, num_views, device)
        if self._cached_faces_key != key:
            self._cached_faces = build_faces(h, w, num_views, device)
            self._cached_faces_key = key
        return self._cached_faces

    @property
    def d_sh(self) -> int:
        return (self.cfg.sh_degree + 1) ** 2

    @property
    def d_in(self) -> int:
        # GaussianAdapter: 7 + 3 * d_sh  (3 scale + 4 quaternion + SH)
        # TriangleAdapter:  3 * d_sh      (just SH; γ comes via raw_gammas
        # argument, not packed into raw_gaussians)
        return 3 * self.d_sh


# ============================================================
# Gaussian variants kept below unchanged for compatibility
# ============================================================

@dataclass
class Gaussians:
    means: Float[Tensor, "*batch 3"]
    covariances: Float[Tensor, "*batch 3 3"]
    scales: Float[Tensor, "*batch 3"]
    rotations: Float[Tensor, "*batch 4"]
    harmonics: Float[Tensor, "*batch 3 _"]
    opacities: Float[Tensor, " *batch"]


@dataclass
class GaussianAdapterCfg:
    gaussian_scale_min: float
    gaussian_scale_max: float
    sh_degree: int


class GaussianAdapter(nn.Module):
    cfg: GaussianAdapterCfg

    def __init__(self, cfg: GaussianAdapterCfg):
        super().__init__()
        self.cfg = cfg
        self.register_buffer(
            "sh_mask",
            torch.ones((self.d_sh,), dtype=torch.float32),
            persistent=False,
        )
        for degree in range(1, self.cfg.sh_degree + 1):
            self.sh_mask[degree ** 2:(degree + 1) ** 2] = 0.1 * 0.25 ** degree

    def forward(
        self,
        extrinsics: Float[Tensor, "*#batch 4 4"],
        intrinsics: Float[Tensor, "*#batch 3 3"] | None,
        coordinates: Float[Tensor, "*#batch 2"],
        depths: Float[Tensor, "*#batch"] | None,
        opacities: Float[Tensor, "*#batch"],
        raw_gaussians: Float[Tensor, "*#batch _"],
        image_shape: tuple[int, int],
        eps: float = 1e-8,
        point_cloud: Float[Tensor, "*#batch 3"] | None = None,
        input_images: Tensor | None = None,
    ) -> Gaussians:
        scales, rotations, sh = raw_gaussians.split((3, 4, 3 * self.d_sh), dim=-1)

        scales = torch.clamp(F.softplus(scales - 4.),
                             min=self.cfg.gaussian_scale_min,
                             max=self.cfg.gaussian_scale_max)

        assert input_images is not None

        rotations = rotations / (rotations.norm(dim=-1, keepdim=True) + eps)

        sh = rearrange(sh, "... (xyz d_sh) -> ... xyz d_sh", xyz=3)
        sh = sh.broadcast_to((*opacities.shape, 3, self.d_sh)) * self.sh_mask

        if input_images is not None:
            imgs = rearrange(input_images, "b v c h w -> b v (h w) () () c")
            sh[..., 0] = sh[..., 0] + RGB2SH(imgs)

        covariances = build_covariance(scales, rotations)
        c2w_rotations = extrinsics[..., :3, :3]
        covariances = c2w_rotations @ covariances @ c2w_rotations.transpose(-1, -2)

        origins, directions = get_world_rays(coordinates, extrinsics, intrinsics)
        means = origins + directions * depths[..., None]

        return Gaussians(
            means=means,
            covariances=covariances,
            harmonics=rotate_sh(sh, c2w_rotations[..., None, :, :]),
            opacities=opacities,
            scales=scales,
            rotations=rotations.broadcast_to((*scales.shape[:-1], 4)),
        )

    def get_scale_multiplier(
        self,
        intrinsics: Float[Tensor, "*#batch 3 3"],
        pixel_size: Float[Tensor, "*#batch 2"],
        multiplier: float = 0.1,
    ) -> Float[Tensor, " *batch"]:
        xy_multipliers = multiplier * einsum(
            intrinsics[..., :2, :2].inverse(),
            pixel_size,
            "... i j, j -> ... i",
        )
        return xy_multipliers.sum(dim=-1)

    @property
    def d_sh(self) -> int:
        return (self.cfg.sh_degree + 1) ** 2

    @property
    def d_in(self) -> int:
        return 7 + 3 * self.d_sh

