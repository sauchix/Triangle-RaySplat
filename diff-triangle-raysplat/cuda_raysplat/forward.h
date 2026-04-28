#ifndef TRIANGLE_FORWARD_H
#define TRIANGLE_FORWARD_H

#include <cuda.h>
#include <cuda_runtime.h>

/*
 * Triangle-RaySplat forward kernels.
 *
 * The pipeline has two kernels:
 *  1. preprocessTriangles: one thread per triangle. Projects vertices,
 *     computes screen-space bounding box, derives per-triangle γ (mean
 *     of three vertex γs) and opacity gate (min of three vertex opacities).
 *  2. renderTriangles: one block per tile, one thread per pixel. Casts
 *     a ray, intersects against the triangles in this tile front-to-back,
 *     applies the bubble+2DTS window function, alpha-blends.
 *
 * Window function:
 *     b = 27 · λ₁ · λ₂ · λ₃                       (bubble interiority)
 *     w = exp(-½ · (1 - b)^(2γ))                  (2DTS-style annealing)
 * with γ averaged over the three triangle vertices.
 *
 * Alpha:
 *     α = w · (λ₁·o₀ + λ₂·o₁ + λ₃·o₂) · min(o₀, o₁, o₂)
 * where the last factor is the silhouette gate.
 *
 * Convention: viewmatrix and inv_viewmatrix are stored row-major as flat
 * float[16]. Element (row i, col j) lives at index i*4 + j. For a c2w
 * inv_viewmatrix this means:
 *   - camera origin in world space: indices 3, 7, 11
 *   - rotation R^c2w: rows at indices 0..2, 4..6, 8..10
 */


/* Preprocess kernel launcher.
 *
 * Inputs (read-only, device memory):
 *   vertices       [V, 3] world-space positions
 *   faces          [F, 3] triangle vertex indices
 *   opacities      [V]    per-vertex opacities in [0, 1]
 *   gammas         [V]    per-vertex γ (already activated, > 0)
 *   viewmatrix     [16]   row-major world-to-camera
 *   intrinsics     [9]    row-major camera intrinsics
 *
 * Outputs (write-only, device memory, all sized [F]):
 *   tiles_touched   number of tiles each triangle covers (0 if culled)
 *   depths          mean camera-space z (used as sort key)
 *   radii           max half-extent of screen bbox in pixels (0 if culled)
 *   screen_v0/1/2   projected vertex positions in pixels
 *   tile_rects      tile-space bbox (min_x, min_y, max_x, max_y)
 *   tri_gamma       per-triangle γ = mean of vertex γs
 *   tri_gate        per-triangle gate = min of vertex opacities
 */
void preprocessTriangles(
    int num_triangles,
    const float* vertices,
    const int*   faces,
    const float* opacities,
    const float* gammas,
    const float* viewmatrix,
    const float* intrinsics,
    int W, int H,
    uint32_t* tiles_touched,
    float*  depths,
    int*    radii,
    float2* screen_v0,
    float2* screen_v1,
    float2* screen_v2,
    int4*   tile_rects,
    float*  tri_gamma,
    float*  tri_gate
);


/* Render kernel launcher.
 *
 * Inputs (read-only, device memory):
 *   viewmatrix     [16] row-major world-to-camera
 *   inv_viewmatrix [16] row-major camera-to-world
 *   intrinsics     [9]
 *   vertices       [V, 3]
 *   faces          [F, 3]
 *   harmonics      [V, 3, D_SH]   per-vertex SH coefficients
 *   opacities      [V]            per-vertex opacities, used for the
 *                                 spatial blend term inside each triangle
 *   tri_gamma      [F]            per-triangle γ from preprocess
 *   tri_gate       [F]            per-triangle gate from preprocess
 *   d_sh                          number of SH coefficients per channel (>=1)
 *   triangle_list                 sorted triangle indices (CUB output)
 *   tile_ranges    [num_tiles]    [start, end) into triangle_list per tile
 *   bg_color       [3]
 *
 * Outputs (write-only, device memory):
 *   out_color  [3, H, W]   rendered image
 *   final_T    [H, W]      final transmittance after all contributors;
 *                          backward needs this for the alpha-blend chain
 *                          rule (it lets backward reconstruct the "remaining
 *                          colour" term without a second forward pass).
 *   n_contrib  [H, W]      offset into the global sorted triangle_list of
 *                          the last contributor at this pixel. Backward
 *                          uses this to bound its replay loop.
 */
void renderTriangles(
    int W, int H,
    const float* viewmatrix,
    const float* inv_viewmatrix,
    const float* intrinsics,
    const float* vertices,
    const int*   faces,
    const float* harmonics,
    const float* opacities,
    const float* tri_gamma,
    const float* tri_gate,
    int   d_sh,
    const uint32_t* triangle_list,
    const uint2*    tile_ranges,
    const float* bg_color,
    float* out_color,
    float* final_T,
    int*   n_contrib
);

#endif
