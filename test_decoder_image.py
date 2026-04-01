"""Compare 3D window vs 2D rasterisation on a real image at 64x64."""
import torch
from PIL import Image
import torchvision.transforms as T
import numpy as np

def ray_triangle_intersect(rays_o, rays_d, v0, v1, v2, eps=1e-8):
    P = rays_o.shape[0]
    F = v0.shape[0]
    ro = rays_o[:, None, :]
    rd = rays_d[:, None, :]
    V0 = v0[None, :, :]
    V1 = v1[None, :, :]
    V2 = v2[None, :, :]
    edge1 = V1 - V0
    edge2 = V2 - V0
    h = torch.cross(rd.expand(P, F, 3), edge2.expand(P, F, 3), dim=-1)
    a = (edge1.expand(P, F, 3) * h).sum(dim=-1)
    parallel = a.abs() < eps
    f = 1.0 / (a + eps * parallel.float())
    s = ro.expand(P, F, 3) - V0.expand(P, F, 3)
    u = f * (s * h).sum(dim=-1)
    q = torch.cross(s, edge1.expand(P, F, 3), dim=-1)
    v = f * (rd.expand(P, F, 3) * q).sum(dim=-1)
    t = f * (edge2.expand(P, F, 3) * q).sum(dim=-1)
    w = 1.0 - u - v
    hit_mask = (~parallel) & (u >= 0) & (v >= 0) & ((u + v) <= 1) & (t > 0)
    hit_t = torch.where(hit_mask, t, torch.tensor(float('inf')))
    bary = torch.stack([w, u, v], dim=-1)
    return hit_t, bary, hit_mask

def ray_triangle_intersect_batched(rays_o, rays_d, v0, v1, v2, batch_size=128):
    P = rays_o.shape[0]
    all_hit_t, all_bary, all_hit_mask = [], [], []
    for start in range(0, P, batch_size):
        end = min(start + batch_size, P)
        ht, ba, hm = ray_triangle_intersect(rays_o[start:end], rays_d[start:end], v0, v1, v2)
        all_hit_t.append(ht)
        all_bary.append(ba)
        all_hit_mask.append(hm)
    return torch.cat(all_hit_t, 0), torch.cat(all_bary, 0), torch.cat(all_hit_mask, 0)

def compute_2d_barycentrics(pixel_coords, v0_2d, v1_2d, v2_2d, eps=1e-8):
    P = pixel_coords.shape[0]
    F = v0_2d.shape[0]
    px = pixel_coords[:, None, :]
    a = v0_2d[None, :, :]
    b = v1_2d[None, :, :]
    c = v2_2d[None, :, :]
    v0v1 = b - a
    v0v2 = c - a
    v0p = px.expand(P, F, 2) - a.expand(P, F, 2)
    d00 = (v0v1 * v0v1).sum(dim=-1)
    d01 = (v0v1 * v0v2).sum(dim=-1)
    d11 = (v0v2 * v0v2).sum(dim=-1)
    d20 = (v0p * v0v1.expand(P, F, 2)).sum(dim=-1)
    d21 = (v0p * v0v2.expand(P, F, 2)).sum(dim=-1)
    denom = d00 * d11 - d01 * d01
    denom = denom + eps * (denom.abs() < eps).float()
    u = (d11 * d20 - d01 * d21) / denom
    v = (d00 * d21 - d01 * d20) / denom
    w = 1.0 - u - v
    return torch.stack([w, u, v], dim=-1)

def compute_2d_barycentrics_batched(pixel_coords, v0_2d, v1_2d, v2_2d, batch_size=128):
    P = pixel_coords.shape[0]
    all_bary = []
    for start in range(0, P, batch_size):
        end = min(start + batch_size, P)
        ba = compute_2d_barycentrics(pixel_coords[start:end], v0_2d, v1_2d, v2_2d)
        all_bary.append(ba)
    return torch.cat(all_bary, 0)

def project_to_screen(vertices_3d, intrinsic):
    projected = (intrinsic @ vertices_3d.T).T
    return projected[:, :2] / projected[:, 2:3]

def build_faces(h, w):
    i, j = torch.meshgrid(torch.arange(h - 1), torch.arange(w - 1), indexing="ij")
    i, j = i.reshape(-1), j.reshape(-1)
    tl = i * w + j
    tr = i * w + (j + 1)
    bl = (i + 1) * w + j
    br = (i + 1) * w + (j + 1)
    tri1 = torch.stack([tl, tr, br], dim=-1)
    tri2 = torch.stack([tl, br, bl], dim=-1)
    return torch.cat([tri1, tri2], dim=0).long()

# ============================================================
# Setup
# ============================================================
H, W = 64, 64
focal = 50.0
intrinsic = torch.tensor([[focal, 0, W/2], [0, focal, H/2], [0, 0, 1]])

img = Image.open("test.png").convert("RGB").resize((W, H))
image_tensor = T.ToTensor()(img)
print(f"Image shape: {image_tensor.shape}")

# Depth map — tilted so there's perspective distortion
y, x = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")
# TILTED depth: top is closer, bottom is further — creates perspective distortion
depth_map = 4.0 + 2.0 * ((y + 1) / 2)  # range 4.0 (top) to 6.0 (bottom)
print(f"Depth range: {depth_map.min():.2f} to {depth_map.max():.2f} (tilted — top closer)")

# Unproject to 3D
py, px = torch.meshgrid(
    torch.arange(H, dtype=torch.float32),
    torch.arange(W, dtype=torch.float32), indexing="ij")
pixels = torch.stack([px + 0.5, py + 0.5, torch.ones_like(px)], dim=-1)
camera_dirs = (torch.inverse(intrinsic) @ pixels.reshape(-1, 3).T).T.reshape(H, W, 3)
vertices = camera_dirs * depth_map.unsqueeze(-1)
vertices_flat = vertices.reshape(-1, 3)
vertex_colors = image_tensor.permute(1, 2, 0).reshape(-1, 3)
faces = build_faces(H, W)
print(f"Vertices: {vertices_flat.shape[0]}, Triangles: {faces.shape[0]}")

# Offset camera
camera_offset = torch.tensor([0.3, 0.2, 0.0])
rays_o = camera_offset.unsqueeze(0).expand(H * W, -1)
offset_dirs = (torch.inverse(intrinsic) @ pixels.reshape(-1, 3).T).T
offset_dirs = offset_dirs - camera_offset.unsqueeze(0)
rays_d = offset_dirs / offset_dirs.norm(dim=-1, keepdim=True)
pixel_coords = torch.stack([px + 0.5, py + 0.5], dim=-1).reshape(-1, 2)

v0 = vertices_flat[faces[:, 0]]
v1 = vertices_flat[faces[:, 1]]
v2 = vertices_flat[faces[:, 2]]

# ============================================================
# Ray-triangle intersection (shared by both methods)
# ============================================================
print("Running ray-triangle intersection...")
hit_t, bary_3d, hit_mask = ray_triangle_intersect_batched(rays_o, rays_d, v0, v1, v2)
closest_face = hit_t.argmin(dim=1)
closest_mask = hit_mask.gather(1, closest_face.unsqueeze(1)).squeeze(1)
closest_bary_3d = bary_3d.gather(1, closest_face.unsqueeze(1).unsqueeze(2).expand(-1, -1, 3)).squeeze(1)

face_colors = vertex_colors[faces]
gathered_colors = face_colors[closest_face]

print(f"Hits: {closest_mask.sum().item()} / {H*W}")

# ============================================================
# Compute 2D barycentrics (for rasterisation comparison)
# ============================================================
print("Computing 2D barycentrics...")
# Transform vertices into offset camera space first
v0_cam = v0 - camera_offset.unsqueeze(0)
v1_cam = v1 - camera_offset.unsqueeze(0)
v2_cam = v2 - camera_offset.unsqueeze(0)

v0_2d = project_to_screen(v0_cam, intrinsic)
v1_2d = project_to_screen(v1_cam, intrinsic)
v2_2d = project_to_screen(v2_cam, intrinsic)
bary_2d = compute_2d_barycentrics_batched(pixel_coords, v0_2d, v1_2d, v2_2d)
closest_bary_2d = bary_2d.gather(1, closest_face.unsqueeze(1).unsqueeze(2).expand(-1, -1, 3)).squeeze(1)

# ============================================================
# Render with both methods
# ============================================================
sigma = 10000

# METHOD 1: 3D window (ours — perspective correct)
min_bary_3d = closest_bary_3d.min(dim=-1).values
window_3d = (1.0 - torch.exp(-sigma * min_bary_3d * min_bary_3d)) * closest_mask.float()
color_3d = (closest_bary_3d.unsqueeze(-1) * gathered_colors).sum(dim=1) * window_3d.unsqueeze(-1)
rendered_3d = color_3d.reshape(H, W, 3)

# METHOD 2: 2D window (rasterisation — perspective distorted)
min_bary_2d = closest_bary_2d.min(dim=-1).values
window_2d = (1.0 - torch.exp(-sigma * min_bary_2d * min_bary_2d)) * closest_mask.float()
color_2d = (closest_bary_3d.unsqueeze(-1) * gathered_colors).sum(dim=1) * window_2d.unsqueeze(-1)
rendered_2d = color_2d.reshape(H, W, 3)

# METHOD 3: No window (FTSplat reference)
color_none = (closest_bary_3d.unsqueeze(-1) * gathered_colors).sum(dim=1) * closest_mask.unsqueeze(-1).float()
rendered_none = color_none.reshape(H, W, 3)

# ============================================================
# Compute difference map between 3D and 2D
# ============================================================
diff = (rendered_3d - rendered_2d).abs()
diff_amplified = (diff * 10).clamp(0, 1)  # amplify 10x for visibility

print(f"\n=== RENDERING RESULTS ===")
print(f"3D window: {(rendered_3d.sum(dim=-1) > 0.01).sum().item()} colored pixels")
print(f"2D window: {(rendered_2d.sum(dim=-1) > 0.01).sum().item()} colored pixels")
print(f"No window: {(rendered_none.sum(dim=-1) > 0.01).sum().item()} colored pixels")
print(f"Max |3D - 2D| difference: {diff.max().item():.4f}")
print(f"Mean |3D - 2D| difference: {diff[diff > 0].mean().item():.4f}")

# ============================================================
# Window function analysis
# ============================================================
valid = closest_mask.bool()
print(f"\n=== WINDOW FUNCTION ANALYSIS ===")
print(f"3D min_bary — mean: {min_bary_3d[valid].mean():.6f}, median: {min_bary_3d[valid].median():.6f}")
print(f"2D min_bary — mean: {min_bary_2d[valid].mean():.6f}, median: {min_bary_2d[valid].median():.6f}")
print(f"3D window   — mean: {window_3d[valid].mean():.4f}")
print(f"2D window   — mean: {window_2d[valid].mean():.4f}")
bary_diff = (min_bary_3d[valid] - min_bary_2d[valid]).abs()
print(f"|3D - 2D| bary diff — mean: {bary_diff.mean():.6f}, max: {bary_diff.max():.6f}")

# ============================================================
# Save images
# ============================================================
original_np = (image_tensor.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
rendered_3d_np = (rendered_3d.detach().clamp(0, 1).numpy() * 255).astype(np.uint8)
rendered_2d_np = (rendered_2d.detach().clamp(0, 1).numpy() * 255).astype(np.uint8)
rendered_none_np = (rendered_none.detach().clamp(0, 1).numpy() * 255).astype(np.uint8)
diff_np = (diff_amplified.detach().clamp(0, 1).numpy() * 255).astype(np.uint8)

# Row 1: Original | 3D window | 2D window | No window
row1 = np.concatenate([original_np, rendered_3d_np, rendered_2d_np, rendered_none_np], axis=1)
# Row 2: labels would go here but let's just save the diff
Image.fromarray(row1).save("comparison_all.png")
Image.fromarray(diff_np).save("diff_3d_vs_2d.png")

# Individual saves
Image.fromarray(rendered_3d_np).save("rendered_3d_window.png")
Image.fromarray(rendered_2d_np).save("rendered_2d_window.png")
Image.fromarray(rendered_none_np).save("rendered_no_window.png")

print(f"\nSaved:")
print(f"  comparison_all.png     — Original | 3D window | 2D window | No window")
print(f"  diff_3d_vs_2d.png      — |3D - 2D| difference (amplified 10x)")
print(f"  rendered_3d_window.png — ours (perspective correct)")
print(f"  rendered_2d_window.png — rasterisation (perspective distorted)")
print(f"  rendered_no_window.png — FTSplat (no window)")