"""
Python prototype triangle renderer with ray-plane intersection and 3D window function.
 
WARNING: This is a PROTOTYPE for verifying the pipeline works end-to-end.
It is O(pixels × triangles) and only practical at small resolutions (≤64×64).
For real training, replace with the CUDA kernel version.
"""
 
from dataclasses import dataclass
from typing import Literal
from math import isqrt
 
import torch
from einops import rearrange, repeat
from jaxtyping import Float
from torch import Tensor
 
from ...dataset import DatasetCfg
from ..encoder.common.gaussian_adapter import Triangles
from .decoder import Decoder, DecoderOutput, DepthRenderingMode
 
 
SH_C0 = 0.28209479177387814
 
 
@dataclass
class DecoderTriangleCfg:
    name: Literal["triangle"]
    sigma: float = 10.0  # window function sharpness — higher = harder edges
 
 
def eval_sh_dc(harmonics: Float[Tensor, "batch num_verts 3 d_sh"]) -> Float[Tensor, "batch num_verts 3"]:
    """Evaluate spherical harmonics using only the DC (degree 0) component.
    Full SH evaluation will be in the CUDA version.
    """
    return harmonics[..., 0] * SH_C0 + 0.5
 
 
def ray_triangle_intersect(
    rays_o: Float[Tensor, "num_pixels 3"],
    rays_d: Float[Tensor, "num_pixels 3"],
    v0: Float[Tensor, "num_faces 3"],
    v1: Float[Tensor, "num_faces 3"],
    v2: Float[Tensor, "num_faces 3"],
    eps: float = 1e-8,
):
    """Möller-Trumbore ray-triangle intersection, vectorised over all pixels × all faces.
 
    This is the core perspective-correct operation — the intersection point
    is computed in 3D, so the window function evaluated at this point is
    undistorted by perspective projection.
 
    Args:
        rays_o: [P, 3] ray origins
        rays_d: [P, 3] ray directions
        v0, v1, v2: [F, 3] triangle vertices
 
    Returns:
        hit_t: [P, F] intersection distance along ray (inf if no hit)
        bary: [P, F, 3] barycentric coordinates (w, u, v) at hit point
        hit_mask: [P, F] bool mask of valid hits
    """
    P = rays_o.shape[0]
    F = v0.shape[0]
 
    # Expand for broadcasting: rays [P, 1, 3], triangles [1, F, 3]
    ro = rays_o[:, None, :]  # [P, 1, 3]
    rd = rays_d[:, None, :]  # [P, 1, 3]
    V0 = v0[None, :, :]     # [1, F, 3]
    V1 = v1[None, :, :]     # [1, F, 3]
    V2 = v2[None, :, :]     # [1, F, 3]
 
    # Möller-Trumbore algorithm
    edge1 = V1 - V0  # [1, F, 3]
    edge2 = V2 - V0  # [1, F, 3]
 
    h = torch.cross(rd.expand(P, F, 3), edge2.expand(P, F, 3), dim=-1)  # [P, F, 3]
    a = (edge1.expand(P, F, 3) * h).sum(dim=-1)  # [P, F]
 
    # Ray parallel to triangle — no hit
    parallel = a.abs() < eps  # [P, F]
 
    f = 1.0 / (a + eps * parallel.float())  # avoid div by zero
    s = ro.expand(P, F, 3) - V0.expand(P, F, 3)  # [P, F, 3]
    u = f * (s * h).sum(dim=-1)  # [P, F]
 
    q = torch.cross(s, edge1.expand(P, F, 3), dim=-1)  # [P, F, 3]
    v = f * (rd.expand(P, F, 3) * q).sum(dim=-1)  # [P, F]
 
    t = f * (edge2.expand(P, F, 3) * q).sum(dim=-1)  # [P, F]
 
    w = 1.0 - u - v  # [P, F]
 
    # Valid hit: u >= 0, v >= 0, u+v <= 1, t > 0
    hit_mask = (~parallel) & (u >= 0) & (v >= 0) & ((u + v) <= 1) & (t > 0)
 
    # Set non-hits to inf depth
    hit_t = torch.where(hit_mask, t, torch.tensor(float('inf'), device=t.device))
 
    # Barycentric coordinates: (w, u, v) corresponding to (v0, v1, v2)
    bary = torch.stack([w, u, v], dim=-1)  # [P, F, 3]
 
    return hit_t, bary, hit_mask
 
 
def compute_window_function(
    bary: Float[Tensor, "... 3"],
    sigma: float,
) -> Float[Tensor, "..."]:
    """Compute smooth window function from barycentric coordinates.
 
    The window function provides a smooth falloff from the triangle centre
    to its edges. Since barycentrics are computed from the 3D ray-plane
    intersection point (not projected to 2D), this is perspective-correct.
 
    At the centroid: min_bary ≈ 0.33 → window ≈ 1.0
    At an edge: min_bary → 0.0 → window → 0.0
    At a vertex: min_bary = 0.0 → window = 0.0
 
    Args:
        bary: [..., 3] barycentric coordinates
        sigma: sharpness parameter — higher means sharper edges
 
    Returns:
        window: [...] window function value in [0, 1]
    """
    min_bary = bary.min(dim=-1).values  # distance-like measure to nearest edge
    window = 1.0 - torch.exp(-sigma * min_bary * min_bary)
    return window
 
 
def render_triangles_single_view(
    vertices: Float[Tensor, "num_verts 3"],
    faces: Tensor,  # [num_faces, 3] int64
    vertex_colors: Float[Tensor, "num_verts 3"],
    vertex_opacities: Float[Tensor, "num_verts"],
    extrinsic: Float[Tensor, "4 4"],
    intrinsic: Float[Tensor, "3 3"],
    image_shape: tuple[int, int],
    background_color: Float[Tensor, "3"],
    sigma: float = 10.0,
    max_hits: int = 32,
) -> Float[Tensor, "3 height width"]:
    """Render a single view using ray-triangle intersection with alpha blending.
 
    This is the core rendering function that implements perspective-correct
    evaluation via ray-plane intersection in 3D space.
 
    Args:
        vertices: [V, 3] world-space vertex positions
        faces: [F, 3] triangle face indices
        vertex_colors: [V, 3] per-vertex RGB colors (from SH evaluation)
        vertex_opacities: [V] per-vertex opacity
        extrinsic: [4, 4] camera-to-world matrix
        intrinsic: [3, 3] camera intrinsic matrix
        image_shape: (height, width)
        background_color: [3] RGB background
        sigma: window function sharpness
        max_hits: maximum number of triangle hits to blend per pixel
 
    Returns:
        image: [3, H, W] rendered image
    """
    h, w = image_shape
    device = vertices.device
    num_pixels = h * w
 
    # =========================================================================
    # Step 1: Generate rays for every pixel
    # =========================================================================
    # Pixel grid [H, W, 2] — (x, y) coordinates
    y_coords, x_coords = torch.meshgrid(
        torch.arange(h, dtype=torch.float32, device=device),
        torch.arange(w, dtype=torch.float32, device=device),
        indexing="ij",
    )
    # Pixel centres
    pixels = torch.stack([x_coords + 0.5, y_coords + 0.5, torch.ones_like(x_coords)], dim=-1)  # [H, W, 3]
    pixels = pixels.reshape(-1, 3)  # [P, 3]
 
    # Camera ray directions in world space
    # intrinsic^-1 @ pixel → camera space direction
    # extrinsic[:3, :3] @ camera_dir → world space direction
    camera_dirs = (torch.inverse(intrinsic) @ pixels.T).T  # [P, 3]
    rotation = extrinsic[:3, :3]  # [3, 3]
    rays_d = (rotation @ camera_dirs.T).T  # [P, 3]
    rays_d = rays_d / rays_d.norm(dim=-1, keepdim=True)  # normalise
 
    # Ray origins = camera position in world space
    rays_o = extrinsic[:3, 3].unsqueeze(0).expand(num_pixels, -1)  # [P, 3]
 
    # =========================================================================
    # Step 2: Get triangle vertices
    # =========================================================================
    v0 = vertices[faces[:, 0]]  # [F, 3]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
 
    # =========================================================================
    # Step 3: Ray-triangle intersection (perspective-correct, in 3D)
    # This is where the key advantage over rasterisation lies —
    # the intersection point is computed in the triangle's 3D space
    # =========================================================================
    hit_t, bary, hit_mask = ray_triangle_intersect(rays_o, rays_d, v0, v1, v2)
    # hit_t: [P, F], bary: [P, F, 3], hit_mask: [P, F]
 
    # =========================================================================
    # Step 4: Keep only top-K closest hits per pixel (for memory/speed)
    # =========================================================================
    # Sort by depth, keep closest max_hits
    sorted_t, sort_idx = hit_t.topk(min(max_hits, hit_t.shape[1]), dim=1, largest=False)
    # sorted_t: [P, K], sort_idx: [P, K]
 
    K = sort_idx.shape[1]
 
    # Gather sorted barycentrics and mask
    sort_idx_expanded = sort_idx.unsqueeze(-1).expand(-1, -1, 3)
    sorted_bary = bary.gather(1, sort_idx_expanded)  # [P, K, 3]
    sorted_mask = hit_mask.gather(1, sort_idx)  # [P, K]
 
    # =========================================================================
    # Step 5: Window function in 3D (perspective-correct)
    # Evaluated at the ray-triangle intersection point using barycentrics
    # computed in the triangle's own 3D frame
    # =========================================================================
    window = compute_window_function(sorted_bary, sigma)  # [P, K]
    window = window * sorted_mask.float()
 
    # =========================================================================
    # Step 6: Interpolate per-vertex attributes via barycentrics
    # =========================================================================
    # Get face indices for sorted hits
    sorted_face_idx = sort_idx  # [P, K] — which face was hit
 
    # Per-face vertex colors: [F, 3_verts, 3_rgb]
    face_colors = vertex_colors[faces]  # [F, 3, 3]
    # Per-face vertex opacities: [F, 3_verts]
    face_opacities = vertex_opacities[faces]  # [F, 3]
 
    # Gather the face attributes for each hit
    # sorted_face_idx: [P, K]
    gathered_colors = face_colors[sorted_face_idx.reshape(-1)].reshape(num_pixels, K, 3, 3)  # [P, K, 3_verts, 3_rgb]
    gathered_opacities = face_opacities[sorted_face_idx.reshape(-1)].reshape(num_pixels, K, 3)  # [P, K, 3_verts]
 
    # Interpolate: weighted sum by barycentrics
    # color: sum over 3 vertices of (bary * vertex_color)
    interp_color = (sorted_bary.unsqueeze(-1) * gathered_colors).sum(dim=2)  # [P, K, 3_rgb]
    interp_opacity = (sorted_bary * gathered_opacities).sum(dim=2)  # [P, K]
 
    # =========================================================================
    # Step 7: Compute alpha = window × interpolated_opacity
    # =========================================================================
    alpha = (window * interp_opacity).clamp(min=0.0, max=0.99)  # [P, K]
 
    # =========================================================================
    # Step 8: Alpha blend front-to-back
    # Same formulation as 2DGS/3DGS: C += T * alpha * color; T *= (1 - alpha)
    # =========================================================================
    output_color = torch.zeros(num_pixels, 3, device=device)
    T = torch.ones(num_pixels, 1, device=device)
 
    for k in range(K):
        a = alpha[:, k:k + 1]            # [P, 1]
        c = interp_color[:, k, :]         # [P, 3]
        output_color = output_color + T * a * c
        T = T * (1 - a)
 
    # Add background
    output_color = output_color + T * background_color.unsqueeze(0)
 
    # Reshape to image: [H, W, 3] → [3, H, W]
    output_color = output_color.reshape(h, w, 3).permute(2, 0, 1)
 
    return output_color
 
 
class DecoderTriangle(Decoder[DecoderTriangleCfg]):
    """Triangle decoder using ray-plane intersection with 3D window function.
 
    Replaces DecoderSplattingCUDA. Uses perspective-correct ray-triangle
    intersection instead of EWA splatting.
 
    NOTE: This is a Python prototype. For real training, replace the inner
    rendering with a CUDA kernel based on the 2DGS tile infrastructure.
    """
    background_color: Float[Tensor, "3"]
 
    def __init__(
        self,
        cfg: DecoderTriangleCfg,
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
        device = extrinsics.device
 
        # Evaluate SH to get per-vertex RGB colors
        # Prototype: DC component only (view-independent)
        # Full SH evaluation will be in CUDA version
        vertex_colors = eval_sh_dc(triangles.harmonics)  # [B, V_total, 3]
        vertex_colors = vertex_colors.clamp(0, 1)
 
        all_images = []
 
        for bi in range(b):
            for vi in range(v):
                img = render_triangles_single_view(
                    vertices=triangles.vertices[bi],         # [V_total, 3]
                    faces=triangles.faces,                    # [F, 3]
                    vertex_colors=vertex_colors[bi],          # [V_total, 3]
                    vertex_opacities=triangles.opacities[bi], # [V_total]
                    extrinsic=extrinsics[bi, vi],              # [4, 4]
                    intrinsic=intrinsics[bi, vi],              # [3, 3]
                    image_shape=image_shape,
                    background_color=self.background_color,
                    sigma=self.cfg.sigma,
                )
                all_images.append(img)
 
        # Stack: [B*V, 3, H, W] → [B, V, 3, H, W]
        color = torch.stack(all_images).reshape(b, v, 3, *image_shape)
 
        return DecoderOutput(color=color, depth=None)
 