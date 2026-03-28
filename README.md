# Triangle-RaySplat

Encoder: Input images + camera params → predicts: depth (per pixel), opacity (per vertex), residual colour (per vertex, or SH)


TriangleAdapter:
1. Unproject depth to 3D points using camera params
2. Build triangle connectivity from pixel grid — each 2×2 quad → 2 triangles
3. Per-vertex colours from encoder predictions, input images added as base colour
4. Output: vertex positions, triangle indices, per-vertex colours, per-vertex opacities


Rendering (forward pass):
1. Project triangle centres (or bounding boxes) to 2D screen via projection matrix, assign to tiles, sort by depth within each tile
2. Per pixel: cast ray from camera through pixel. For each triangle in the tile front-to-back, compute ray-plane intersection using the triangle's three vertices. Check if hit point lies inside the triangle. If inside, transform hit point into the triangle's local 2D frame. Evaluate a smooth window function at the hit point in local 3D space — this provides perspective-correct alpha falloff from triangle centre to edges. Interpolate per-vertex colour and opacity at the hit point via barycentrics. Final alpha = window function value × interpolated opacity
3. Alpha blend front-to-back → rendered image


Loss: L1 + SSIM + LPIPS 
Backpropagation: Photometric loss → alpha blending → window function evaluation in 3D → ray-plane intersection → vertex positions → depth unprojection (vertices = origins + directions × depth) → encoder's depth prediction → update network weights
Also separately: → gradient through colour interpolation → encoder's colour prediction → update network weights → gradient through opacity blending → encoder's opacity prediction → update network weights