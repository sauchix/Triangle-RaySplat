"""Compare: 3D ray-intersection window vs 2D rasterisation window across many viewing angles"""
import torch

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

def project_to_screen(vertices_3d, intrinsic):
    projected = (intrinsic @ vertices_3d.T).T
    return projected[:, :2] / projected[:, 2:3]

H, W = 64, 64
focal = 50.0
intrinsic = torch.tensor([[focal, 0, W/2], [0, focal, H/2], [0, 0, 1]])
y, x = torch.meshgrid(
    torch.arange(H, dtype=torch.float32),
    torch.arange(W, dtype=torch.float32), indexing="ij")
pixel_coords = torch.stack([x + 0.5, y + 0.5], dim=-1).reshape(-1, 2)
pixels_3d = torch.stack([x + 0.5, y + 0.5, torch.ones_like(x)], dim=-1).reshape(-1, 3)
camera_dirs = (torch.inverse(intrinsic) @ pixels_3d.T).T
rays_d = camera_dirs / camera_dirs.norm(dim=-1, keepdim=True)
rays_o = torch.zeros_like(rays_d)
faces = torch.tensor([[0, 1, 3], [0, 3, 2]], dtype=torch.long)
vertex_colors = torch.tensor([
    [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0], [1.0, 1.0, 0.0],
])

def render_3d_window(verts, sigma=10.0):
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    hit_t, bary, hit_mask = ray_triangle_intersect(rays_o, rays_d, v0, v1, v2)
    closest_face = hit_t.argmin(dim=1)
    closest_mask = hit_mask.gather(1, closest_face.unsqueeze(1)).squeeze(1)
    closest_bary = bary.gather(1, closest_face.unsqueeze(1).unsqueeze(2).expand(-1, -1, 3)).squeeze(1)
    min_bary = closest_bary.min(dim=-1).values
    window = (1.0 - torch.exp(-sigma * min_bary * min_bary)) * closest_mask.float()
    face_cols = vertex_colors[faces]
    closest_colors = face_cols[closest_face]
    pixel_color = (closest_bary.unsqueeze(-1) * closest_colors).sum(dim=1)
    pixel_color = pixel_color * window.unsqueeze(-1)
    return pixel_color.reshape(H, W, 3)

def render_2d_window(verts, sigma=10.0):
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    hit_t, bary_3d, hit_mask = ray_triangle_intersect(rays_o, rays_d, v0, v1, v2)
    closest_face = hit_t.argmin(dim=1)
    closest_mask = hit_mask.gather(1, closest_face.unsqueeze(1)).squeeze(1)
    v0_2d = project_to_screen(v0, intrinsic)
    v1_2d = project_to_screen(v1, intrinsic)
    v2_2d = project_to_screen(v2, intrinsic)
    bary_2d = compute_2d_barycentrics(pixel_coords, v0_2d, v1_2d, v2_2d)
    closest_bary_2d = bary_2d.gather(1, closest_face.unsqueeze(1).unsqueeze(2).expand(-1, -1, 3)).squeeze(1)
    min_bary = closest_bary_2d.min(dim=-1).values
    window = (1.0 - torch.exp(-sigma * min_bary * min_bary)) * closest_mask.float()
    closest_bary_3d = bary_3d.gather(1, closest_face.unsqueeze(1).unsqueeze(2).expand(-1, -1, 3)).squeeze(1)
    face_cols = vertex_colors[faces]
    closest_colors = face_cols[closest_face]
    pixel_color = (closest_bary_3d.unsqueeze(-1) * closest_colors).sum(dim=1)
    pixel_color = pixel_color * window.unsqueeze(-1)
    return pixel_color.reshape(H, W, 3)

def run_optimization(render_fn, init_verts, target_image, num_steps=50, lr=0.01):
    verts = init_verts.clone().detach().requires_grad_(True)
    optimizer = torch.optim.Adam([verts], lr=lr)
    losses = []
    for step in range(num_steps):
        optimizer.zero_grad()
        rendered = render_fn(verts)
        loss = ((rendered - target_image) ** 2).mean()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    vertex_error = (verts.detach() - target_verts).norm().item()
    return losses, vertex_error

# ============================================================
# Test across many viewing angles
# Near edge stays at z=near_z, far edge moves further away
# depth_ratio = far_z / near_z — higher = more perspective distortion
# ============================================================
print("=" * 70)
print("3D WINDOW vs 2D RASTERISATION across viewing angles")
print("=" * 70)
print(f"\n{'Depth Ratio':<14} {'3D Vertex Err':<16} {'2D Vertex Err':<16} {'3D/2D':<10} {'3D Better?'}")
print("-" * 70)

near_z = 3.0
depth_ratios = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0]

results_3d = []
results_2d = []

for ratio in depth_ratios:
    far_z = near_z * ratio

    target_verts = torch.tensor([
        [0.1, 0.1, near_z], [1.1, 0.1, near_z],
        [0.1, 1.1, far_z],  [1.1, 1.1, far_z],
    ])
    init_verts = torch.tensor([
        [0.0, 0.0, near_z], [1.0, 0.0, near_z],
        [0.0, 1.0, far_z],  [1.0, 1.0, far_z],
    ])

    with torch.no_grad():
        target_image = render_3d_window(target_verts)

    losses_3d, err_3d = run_optimization(render_3d_window, init_verts, target_image)
    losses_2d, err_2d = run_optimization(render_2d_window, init_verts, target_image)

    results_3d.append(err_3d)
    results_2d.append(err_2d)

    ratio_str = f"{ratio:.1f}x"
    advantage = err_2d / (err_3d + 1e-8)
    better = "YES" if err_3d < err_2d else "NO"

    print(f"{ratio_str:<14} {err_3d:<16.4f} {err_2d:<16.4f} {advantage:<10.2f} {better}")

print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
avg_3d = sum(results_3d) / len(results_3d)
avg_2d = sum(results_2d) / len(results_2d)
wins_3d = sum(1 for a, b in zip(results_3d, results_2d) if a < b)
print(f"Average vertex error — 3D: {avg_3d:.4f}, 2D: {avg_2d:.4f}")
print(f"3D window wins {wins_3d}/{len(depth_ratios)} viewing angles")
print(f"Overall advantage: {avg_2d/avg_3d:.2f}x more accurate vertex positions")