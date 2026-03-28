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

@dataclass
class TriangleAdapterCfg:
    sh_degree: int

def build_faces(h:int, w: int, num_views: int, device: torch.device) -> Tensor:
    """ Build triangle face indices from a pixel grid.
        Each 2x2 quad of adjacent pixels forms 2 triangles:
    """
    i, j = torch.meshgrid(     # Build face indices for a single view. # i ranges over rows 0..h-2, j ranges over columns 0..w-2
        torch.arange(h - 1, device=device),
        torch.arange(w - 1, device=device),
        indexing="ij",
    )
    i = i.reshape(-1)
    j = j.reshape(-1)

    # Top four corners of each quad
    top_left = i * w + j
    top_right = i * w + (j + 1)
    bottom_left = (i + 1) * w + j
    bottom_right = (i + 1) * w + (j + 1)
    
    # Two triangles per quad
    tri1 = torch.stack([top_left, top_right, bottom_right], dim=-1)
    tri2 = torch.stack([top_left, bottom_right, bottom_left], dim=-1)

    # Interleave: [num_quads * 2, 3]
    faces_single_view = torch.cat([tri1, tri2], dim=0)

    # Replicate for each view with offset
    if num_views == 1:
        return faces_single_view.long()
 
    all_faces = []
    pixels_per_view = h * w
    for v in range(num_views):
        all_faces.append(faces_single_view + v * pixels_per_view)
 
    return torch.cat(all_faces, dim=0).long()

class TriangleAdapter(nn.Module):       
    """
    Replaces GaussianAdapter - No scales, rotations, or covariance
    Builds triangle face connectivity from the pixel grid instead 
    """
    cfg: TriangleAdapterCfg
    def __init__(self, cfg: TriangleAdapterCfg):
        super().__init__()
        self.cfg = cfg

        # Create a mask for the spherical harmonics coefficients. This ensures that at
        # initialization, the coefficients are biased towards having a large DC
        # component and small view-dependent components.
        self.register_buffer(
            "sh_mask",
            torch.ones((self.d_sh,), dtype=torch.float32),
            persistent=False,
        )
        for degree in range(1, self.cfg.sh_degree + 1):
            self.sh_mask[degree**2 : (degree + 1) ** 2] = 0.1 * 0.25**degree

        # Cache for face indices — rebuilt when image shape changes
        self._cached_faces = None
        self._cached_faces_key = None

    def forward(
        self,
        extrinsics: Float[Tensor, "*#batch 4 4"],
        intrinsics: Float[Tensor, "*#batch 3 3"] | None,
        coordinates: Float[Tensor, "*#batch 2"],
        depths: Float[Tensor, "*#batch"] | None,
        opacities: Float[Tensor, "*#batch"],
        raw_gaussians: Float[Tensor, "*#batch _"],  # now only contains SH
        image_shape: tuple[int, int],
        eps: float = 1e-8,
        point_cloud: Float[Tensor, "*#batch 3"] | None = None,
        input_images: Tensor | None = None,
    ) -> Triangles:
        h, w = image_shape
        sh = raw_gaussians
        sh = rearrange(sh, "... (xyz d_sh) -> ... xyz d_sh", xyz=3)
        sh = sh.broadcast_to((*opacities.shape, 3, self.d_sh)) * self.sh_mask
        if input_images is not None:
            imgs = rearrange(input_images, "b v c h w -> b v (h w) () () c")
            sh[..., 0] = sh[..., 0] + RGB2SH(imgs)

        # Computing each 3D point as a vertex
        origins, directions = get_world_rays(coordinates, extrinsics, intrinsics)
        vertices = origins + directions * depths[..., None]

        c2w_rotations = extrinsics[..., :3, :3]
        harmonics = rotate_sh(sh, c2w_rotations[..., None, :, :])

        # New Build triangle face connectivity from the pixel grid
        # Faces will be built after the encoder flattens the vertices.
        # For now, return a placeholder — the encoder will call build_faces() 
        # after flattening vertices to [B, V*H*W, 3].
        return Triangles(
            vertices=vertices,
            faces=None,  # built after flattening in the encoder
            harmonics=harmonics,
            opacities=opacities,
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
        # TriangleAdapter:  3 * d_sh      (just SH — no scale, no quaternion)
        return 3 * self.d_sh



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

        # Create a mask for the spherical harmonics coefficients. This ensures that at
        # initialization, the coefficients are biased towards having a large DC
        # component and small view-dependent components.
        self.register_buffer(
            "sh_mask",
            torch.ones((self.d_sh,), dtype=torch.float32),
            persistent=False,
        )
        for degree in range(1, self.cfg.sh_degree + 1):
            self.sh_mask[degree**2 : (degree + 1) ** 2] = 0.1 * 0.25**degree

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
            max=self.cfg.gaussian_scale_max,
            )

        assert input_images is not None

        # Normalize the quaternion features to yield a valid quaternion.
        rotations = rotations / (rotations.norm(dim=-1, keepdim=True) + eps)

        # [2, 2, 65536, 1, 1, 3, 25]
        sh = rearrange(sh, "... (xyz d_sh) -> ... xyz d_sh", xyz=3)
        sh = sh.broadcast_to((*opacities.shape, 3, self.d_sh)) * self.sh_mask

        if input_images is not None:
            # [B, V, H*W, 1, 1, 3]
            imgs = rearrange(input_images, "b v c h w -> b v (h w) () () c")
            # init sh with input images
            sh[..., 0] = sh[..., 0] + RGB2SH(imgs)

        # Create world-space covariance matrices.
        covariances = build_covariance(scales, rotations)
        c2w_rotations = extrinsics[..., :3, :3]
        covariances = c2w_rotations @ covariances @ c2w_rotations.transpose(-1, -2)

        # Compute Gaussian means.
        origins, directions = get_world_rays(coordinates, extrinsics, intrinsics)
        means = origins + directions * depths[..., None]

        return Gaussians(
            means=means,
            covariances=covariances,
            harmonics=rotate_sh(sh, c2w_rotations[..., None, :, :]),
            opacities=opacities,
            # NOTE: These aren't yet rotated into world space, but they're only used for
            # exporting Gaussians to ply files. This needs to be fixed...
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



