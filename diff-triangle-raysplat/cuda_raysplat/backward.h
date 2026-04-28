#ifndef TRIANGLE_BACKWARD_H
#define TRIANGLE_BACKWARD_H

#include <cuda.h>
#include <cuda_runtime.h>

/*
 * Backward kernel launcher.
 *
 * Computes gradients with respect to:
 *   - per-vertex world-space positions (dL_dvertices)
 *   - per-vertex SH coefficients (dL_dharmonics)
 *   - per-vertex opacities (dL_dopacities)
 *   - per-vertex γ (dL_dgammas)
 *
 * Gradient flow:
 *   photometric loss
 *     -> alpha-blend (back-to-front, suffix-sum trick)
 *       -> α = window · opacity_interp · gate
 *         -> window = exp(-½·(1-b)^(2γ))
 *           -> b = 27·λ₁·λ₂·λ₃   (product rule on barycentrics)
 *             -> (u, v) via Möller-Trumbore Jacobian -> vertex positions
 *           -> γ_tri = mean(γ0, γ1, γ2)
 *         -> opacity_interp linear blend -> per-vertex opacity
 *         -> gate = min(op0, op1, op2) -> sub-gradient to min vertex
 *       -> color = max(0, SH_C0·interp_sh + 0.5)
 *         -> per-vertex SH (DC only) and barycentric paths
 *
 * The kernel walks the sorted triangle list for each tile in REVERSE order
 * (back-to-front), recomputing α and color from saved triangle params and
 * recovering the running transmittance T_i from the per-pixel final_T.
 *
 * The caller is expected to have zero-initialised all dL_d* output buffers.
 * All dL_d* writes are atomicAdd because multiple pixels and triangles can
 * touch the same vertex.
 */
void renderTrianglesBackward(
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
    const float* out_color,
    const float* final_T,
    const int*   n_contrib,
    const float* dL_dout_color,
    float* dL_dvertices,
    float* dL_dharmonics,
    float* dL_dopacities,
    float* dL_dgammas
);

#endif
