"""Compare CUDA forward kernel vs Python prototype on same input."""
import torch

# ============================================================
# Create test data — same as your local tests
# ============================================================
vertices = torch.tensor([
    [0.0, 0.0, 5.0],
    [1.0, 0.0, 5.0],
    [0.0, 1.0, 5.0],
    [1.0, 1.0, 5.0],
], dtype=torch.float32, device='cuda')

faces = torch.tensor([
    [0, 1, 3],
    [0, 3, 2],
], dtype=torch.int32, device='cuda')

# SH harmonics: [V, 3, 1] (DC only)
harmonics = torch.tensor([
    [[1.0], [0.0], [0.0]],  # red
    [[0.0], [1.0], [0.0]],  # green
    [[0.0], [0.0], [1.0]],  # blue
    [[1.0], [1.0], [0.0]],  # yellow
], dtype=torch.float32, device='cuda')

opacities = torch.ones(4, dtype=torch.float32, device='cuda')

# Camera at origin looking down +z
extrinsic = torch.eye(4, dtype=torch.float32, device='cuda')
viewmatrix = extrinsic.T.contiguous()  # column-major for CUDA
inv_viewmatrix = extrinsic.T.contiguous()

H, W = 64, 64
focal = 50.0
intrinsics = torch.tensor([
    [focal, 0, W/2],
    [0, focal, H/2],
    [0, 0, 1],
], dtype=torch.float32, device='cuda')

bg_color = torch.zeros(3, dtype=torch.float32, device='cuda')
sigma = 10000.0

# ============================================================
# Run CUDA kernel
# ============================================================
from triangle_raysplat import raysplat_triangles

cuda_color, cuda_radii = raysplat_triangles(
    vertices, faces, harmonics, opacities, sigma,
    viewmatrix, inv_viewmatrix, intrinsics, bg_color,
    H, W
)

print(f"CUDA output shape: {cuda_color.shape}")
print(f"CUDA non-zero pixels: {(cuda_color.sum(dim=0) > 0.01).sum().item()}")
print(f"CUDA max value: {cuda_color.max().item():.4f}")

# ============================================================
# Run Python prototype (same math, different implementation)
# ============================================================
from src.model.decoder.decoder_triangle import eval_sh_dc, ray_triangle_intersect

rays_d_list = []
rays_o_list = []
py, px = torch.meshgrid(
    torch.arange(H, dtype=torch.float32, device='cuda'),
    torch.arange(W, dtype=torch.float32, device='cuda'),
    indexing="ij",
)
pixels = torch.stack([px + 0.5, py + 0.5, torch.ones_like(px)], dim=-1).reshape(-1, 3)
camera_dirs = (torch.inverse(intrinsics) @ pixels.T).T
rays_d = camera_dirs / camera_dirs.norm(dim=-1, keepdim=True)
rays_o = torch.zeros_like(rays_d)

v0 = vertices[faces[:, 0].long()]
v1 = vertices[faces[:, 1].long()]
v2 = vertices[faces[:, 2].long()]

hit_t, bary, hit_mask = ray_triangle_intersect(rays_o, rays_d, v0, v1, v2)

closest_face = hit_t.argmin(dim=1)
closest_mask = hit_mask.gather(1, closest_face.unsqueeze(1)).squeeze(1)
closest_bary = bary.gather(1, closest_face.unsqueeze(1).unsqueeze(2).expand(-1, -1, 3)).squeeze(1)

min_bary = closest_bary.min(dim=-1).values
window = (1.0 - torch.exp(-sigma * min_bary * min_bary)) * closest_mask.float()

SH_C0 = 0.28209479177387814
vertex_colors = harmonics[:, :, 0] * SH_C0 + 0.5
vertex_colors = vertex_colors.clamp(0, 1)
face_colors = vertex_colors[faces.long()]
gathered_colors = face_colors[closest_face]
pixel_color = (closest_bary.unsqueeze(-1) * gathered_colors).sum(dim=1)
pixel_color = pixel_color * window.unsqueeze(-1)

python_color = pixel_color.reshape(H, W, 3).permute(2, 0, 1)

print(f"\nPython output shape: {python_color.shape}")
print(f"Python non-zero pixels: {(python_color.sum(dim=0) > 0.01).sum().item()}")
print(f"Python max value: {python_color.max().item():.4f}")

# ============================================================
# Compare
# ============================================================
diff = (cuda_color - python_color).abs()
print(f"\n=== COMPARISON ===")
print(f"Max absolute difference: {diff.max().item():.6f}")
print(f"Mean absolute difference: {diff.mean().item():.6f}")

if diff.max().item() < 0.01:
    print("\n✓ MATCH: CUDA kernel matches Python prototype!")
else:
    print(f"\n✗ MISMATCH: max diff = {diff.max().item():.4f}")
    print("Check viewmatrix convention (row vs column major)")