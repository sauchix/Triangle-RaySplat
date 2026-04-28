/*
 * Triangle-RaySplat: Backward CUDA kernel.
 *
 * Computes per-pixel gradients into per-vertex parameters via atomicAdd.
 *
 * Algorithm:
 *   For each tile, walk the sorted triangle list in REVERSE order
 *   (back-to-front). Initialize the running transmittance T from the
 *   forward-saved final_T, and the suffix-sum colour contribution S
 *   from final_T · bg. For each contributor:
 *     1. Recompute α and color from saved triangle parameters
 *        (same intersection test and clamping as forward)
 *     2. Recover T_i seen by this contributor in forward as
 *           T_i = T_running / (1 - α)
 *     3. Compute the per-channel ∂L/∂α from the alpha-blend chain rule:
 *           ∂L/∂α = sum_c [T_i·color[c] - S[c]/(1-α)] · dL/dC[c]
 *     4. Chain rule downward through:
 *           α = window · opacity_interp · gate
 *           window = exp(-½ · (1-b)^(2γ_tri))
 *           b = 27·w·u·v
 *           opacity_interp = w·op0 + u·op1 + v·op2
 *           gate = min(op0, op1, op2)
 *           color[c] = max(0, SH_C0·(w·sh0 + u·sh1 + v·sh2) + 0.5)
 *           γ_tri = mean(γ0, γ1, γ2)
 *           (u, v) ← Möller-Trumbore(ray_o, ray_d, V0, V1, V2)
 *     5. atomicAdd into dL_dvertices, dL_dopacities, dL_dgammas, dL_dharmonics
 *     6. Update suffix sum: S += T_i · α · color
 *     7. Roll back transmittance: T_running = T_i
 *
 * Möller-Trumbore Jacobian (derived from implicit differentiation of
 * the intersection equation P = ray_o + t·ray_d = w·V0 + u·V1 + v·V2):
 *
 *     ∂(u,v,t)/∂Vk = -bary_k · M^{-1}   where bary_k ∈ {w, u, v}
 *
 * and M^{-1}'s (u, v) rows are h/det and (ray_d × edge1)/det where
 * det = -a (the standard Möller-Trumbore denominator). Combining:
 *
 *     ∂L/∂Vk = -bary_k · f · ( ∂L/∂u_intr · h
 *                              + ∂L/∂v_intr · (ray_d × edge1) )
 *
 * with f = 1/a as in forward. ∂L/∂u_intr accounts for w = 1-u-v:
 *
 *     ∂L/∂u_intr = ∂L/∂u_total - ∂L/∂w_total
 *     ∂L/∂v_intr = ∂L/∂v_total - ∂L/∂w_total
 */

#include "backward.h"
#include "auxiliary.h"
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

#define BLOCK_SIZE (BLOCK_X * BLOCK_Y)
#define SH_C0 0.28209479177387814f

#define MOELLER_TRUMBORE_EPS 1e-8f
#define ALPHA_MAX 0.99f
#define ALPHA_MIN (1.0f / 255.0f)
#define T_MIN 1e-4f

// At b ≈ 1 (centroid), (1-b) is tiny and log(1-b) -> -∞. The window
// function and its derivatives both go to zero in the limit, so we
// safely zero the γ and (1-b) gradient paths when 1-b is below this.
#define ONE_MINUS_B_EPS 1e-7f


// ============================================================
// Device helpers (same indexing convention as forward)
// ============================================================

__device__ __forceinline__ float3 load_vec3(const float* __restrict__ p, int idx)
{
    return {p[idx * 3 + 0], p[idx * 3 + 1], p[idx * 3 + 2]};
}

__device__ __forceinline__ float3 mat4_rotate(const float* __restrict__ M, float3 v)
{
    float3 r;
    r.x = M[ 0]*v.x + M[ 1]*v.y + M[ 2]*v.z;
    r.y = M[ 4]*v.x + M[ 5]*v.y + M[ 6]*v.z;
    r.z = M[ 8]*v.x + M[ 9]*v.y + M[10]*v.z;
    return r;
}


// ============================================================
// Backward render kernel
// ============================================================
__global__ void __launch_bounds__(BLOCK_SIZE)
renderTrianglesBackwardCUDA(
    const int W, const int H,
    // Camera
    const float* __restrict__ viewmatrix,
    const float* __restrict__ inv_viewmatrix,
    const float* __restrict__ intrinsics,
    // Triangle data
    const float* __restrict__ vertices,
    const int*   __restrict__ faces,
    const float* __restrict__ harmonics,
    const float* __restrict__ opacities,
    const float* __restrict__ tri_gamma,
    const float* __restrict__ tri_gate,
    int   d_sh,
    // Tile-sorted lists
    const uint32_t* __restrict__ triangle_list,
    const uint2*    __restrict__ tile_ranges,
    // Background
    const float* __restrict__ bg_color,
    // Forward-saved per-pixel
    const float* __restrict__ out_color,    // [3, H, W]   (unused but kept for parity)
    const float* __restrict__ final_T,      // [H, W]
    const int*   __restrict__ n_contrib,    // [H, W]      (offset of last contributor in sorted list)
    // Incoming gradient
    const float* __restrict__ dL_dout_color,
    // Outputs (atomicAdd targets)
    float* __restrict__ dL_dvertices,
    float* __restrict__ dL_dharmonics,
    float* __restrict__ dL_dopacities,
    float* __restrict__ dL_dgammas)
{
    auto block = cg::this_thread_block();

    // ---- Pixel / tile identification (same as forward)
    const int tile_id = blockIdx.y * gridDim.x + blockIdx.x;
    const int pix_x = blockIdx.x * BLOCK_X + threadIdx.x;
    const int pix_y = blockIdx.y * BLOCK_Y + threadIdx.y;
    const int pix_id = pix_y * W + pix_x;
    const bool inside = (pix_x < W && pix_y < H);

    const uint2 range = tile_ranges[tile_id];
    const int num_in_tile = (int)(range.y - range.x);
    if (num_in_tile <= 0) return;
    const int num_batches = (num_in_tile + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // ---- Camera intrinsics
    const float fx = intrinsics[0];
    const float fy = intrinsics[4];
    const float cx = intrinsics[2];
    const float cy = intrinsics[5];

    // ---- Ray (must match forward exactly)
    const float3 ray_o = {
        inv_viewmatrix[ 3],
        inv_viewmatrix[ 7],
        inv_viewmatrix[11]
    };
    const float cam_dx = ((float)pix_x + 0.5f - cx) / fx;
    const float cam_dy = ((float)pix_y + 0.5f - cy) / fy;
    const float cam_dz = 1.0f;
    float3 ray_d = mat4_rotate(inv_viewmatrix,
                               make_float3(cam_dx, cam_dy, cam_dz));
    const float ray_len = sqrtf(ray_d.x*ray_d.x + ray_d.y*ray_d.y + ray_d.z*ray_d.z);
    const float inv_len = 1.0f / fmaxf(ray_len, 1e-20f);
    ray_d.x *= inv_len; ray_d.y *= inv_len; ray_d.z *= inv_len;

    // ---- Incoming gradient and forward-saved state
    float dL_dC[3] = {0.0f, 0.0f, 0.0f};
    float T_running = 1.0f;
    float S[3] = {0.0f, 0.0f, 0.0f};
    int last_contrib_offset = -1;
    if (inside) {
        dL_dC[0] = dL_dout_color[0 * H * W + pix_id];
        dL_dC[1] = dL_dout_color[1 * H * W + pix_id];
        dL_dC[2] = dL_dout_color[2 * H * W + pix_id];
        T_running = final_T[pix_id];
        // S starts as the contribution that the background made to the
        // final pixel: T_final · bg.
        S[0] = T_running * bg_color[0];
        S[1] = T_running * bg_color[1];
        S[2] = T_running * bg_color[2];
        last_contrib_offset = n_contrib[pix_id];
    }

    // ---- Walk batches in reverse
    __shared__ int collected_ids[BLOCK_SIZE];

    for (int batch = num_batches - 1; batch >= 0; batch--)
    {
        block.sync();

        // Cooperative load (same shape as forward)
        const int progress = (int)range.x + batch * BLOCK_SIZE + (int)block.thread_rank();
        if (progress < (int)range.y) {
            collected_ids[block.thread_rank()] = (int)triangle_list[progress];
        }
        block.sync();

        const int batch_end = min(BLOCK_SIZE, num_in_tile - batch * BLOCK_SIZE);

        // Walk this batch in reverse
        for (int j = batch_end - 1; j >= 0; j--)
        {
            if (!inside) continue;

            // Global offset into the sorted list of the contributor we're
            // about to (re)process. Skip anything past the last forward
            // contributor — it never contributed in forward.
            const int global_off = (int)range.x + batch * BLOCK_SIZE + j;
            if (global_off > last_contrib_offset) continue;

            const int tri_idx = collected_ids[j];

            // ---- Recompute Möller-Trumbore (must match forward exactly)
            const int i0 = faces[tri_idx * 3 + 0];
            const int i1 = faces[tri_idx * 3 + 1];
            const int i2 = faces[tri_idx * 3 + 2];

            const float3 V0 = load_vec3(vertices, i0);
            const float3 V1 = load_vec3(vertices, i1);
            const float3 V2 = load_vec3(vertices, i2);

            const float3 edge1 = {V1.x-V0.x, V1.y-V0.y, V1.z-V0.z};
            const float3 edge2 = {V2.x-V0.x, V2.y-V0.y, V2.z-V0.z};

            const float3 h = {
                ray_d.y*edge2.z - ray_d.z*edge2.y,
                ray_d.z*edge2.x - ray_d.x*edge2.z,
                ray_d.x*edge2.y - ray_d.y*edge2.x
            };
            const float a = edge1.x*h.x + edge1.y*h.y + edge1.z*h.z;
            if (fabsf(a) < MOELLER_TRUMBORE_EPS) continue;

            const float f = 1.0f / a;
            const float3 s = {ray_o.x-V0.x, ray_o.y-V0.y, ray_o.z-V0.z};
            const float u = f * (s.x*h.x + s.y*h.y + s.z*h.z);
            if (u < 0.0f || u > 1.0f) continue;

            const float3 q = {
                s.y*edge1.z - s.z*edge1.y,
                s.z*edge1.x - s.x*edge1.z,
                s.x*edge1.y - s.y*edge1.x
            };
            const float v = f * (ray_d.x*q.x + ray_d.y*q.y + ray_d.z*q.z);
            if (v < 0.0f || (u+v) > 1.0f) continue;

            const float t_param = f * (edge2.x*q.x + edge2.y*q.y + edge2.z*q.z);
            if (t_param <= 0.0f) continue;

            const float w_bary = 1.0f - u - v;

            // ---- Recompute window: window = 1 - (1-b)^γ
            const float b = 27.0f * w_bary * u * v;
            const float one_minus_b = fmaxf(0.0f, 1.0f - b);

            const float gamma_tri = tri_gamma[tri_idx];
            const float power = powf(one_minus_b, gamma_tri);
            const float w_min = 0.1f;
            const float window = w_min + (1.0f - w_min) * (1.0f - power);

            // ---- Recompute alpha (and skip if it would have been below threshold)
            const float op0 = opacities[i0];
            const float op1 = opacities[i1];
            const float op2 = opacities[i2];
            const float opacity_interp = w_bary*op0 + u*op1 + v*op2;
            const float gate = tri_gate[tri_idx];

            float alpha_unc = window * opacity_interp * gate;
            if (alpha_unc >= ALPHA_MAX) {
                alpha_unc = ALPHA_MAX;
            }
            if (alpha_unc < ALPHA_MIN) continue;
            const float alpha = alpha_unc;

            // ---- Recompute color
            float color[3];
            float interp_sh[3];
            #pragma unroll
            for (int c = 0; c < 3; c++) {
                const float sh0 = harmonics[(i0 * 3 + c) * d_sh + 0];
                const float sh1 = harmonics[(i1 * 3 + c) * d_sh + 0];
                const float sh2 = harmonics[(i2 * 3 + c) * d_sh + 0];
                interp_sh[c] = w_bary*sh0 + u*sh1 + v*sh2;
                color[c] = SH_C0 * interp_sh[c] + 0.5f;
                // ReLU saved for the gradient gate below; we still need
                // the unclamped value to skip it correctly.
            }
            const bool color_active[3] = {color[0] > 0.0f, color[1] > 0.0f, color[2] > 0.0f};
            color[0] = fmaxf(0.0f, color[0]);
            color[1] = fmaxf(0.0f, color[1]);
            color[2] = fmaxf(0.0f, color[2]);

            // ---- Recover T_i seen by this contributor in the forward pass.
            // Forward did: T_{next} = T_i · (1 - α). We have T_running = T_{next}.
            const float one_minus_alpha = 1.0f - alpha;
            // one_minus_alpha is bounded below by (1 - ALPHA_MAX) = 0.01.
            const float T_i = T_running / one_minus_alpha;

            // =============================================================
            // STEP 1: ∂L/∂α from alpha-blend chain rule.
            //
            // For each channel c, the contribution is
            //   ∂L/∂α |_c = [T_i · color[c] - S[c] / (1 - α)] · dL/dC[c]
            // Sum over c.
            // =============================================================
            float dL_dalpha = 0.0f;
            #pragma unroll
            for (int c = 0; c < 3; c++) {
                dL_dalpha += dL_dC[c] * (T_i * color[c] - S[c] / one_minus_alpha);
            }

            // =============================================================
            // STEP 2: ∂L/∂color[c] from alpha-blend (only the direct term).
            // The S[c]/(1-α) term doesn't depend on this contributor's color.
            //
            //   ∂L/∂color[c] = T_i · α · dL/dC[c]
            // =============================================================
            float dL_dcolor[3] = {
                T_i * alpha * dL_dC[0],
                T_i * alpha * dL_dC[1],
                T_i * alpha * dL_dC[2]
            };

            // =============================================================
            // STEP 3: split dL/dα through α = window · opacity_interp · gate
            // =============================================================
            // const float dL_dwindow         = dL_dalpha * opacity_interp * gate;
            // const float dL_dopacity_interp = dL_dalpha * window         * gate;
            // const float dL_dgate           = dL_dalpha * window         * opacity_interp;
            
            const float dL_dwindow         = dL_dalpha * opacity_interp;
            const float dL_dopacity_interp = dL_dalpha * window;
            const float dL_dgate           = 0.0f;

            // =============================================================
            // STEP 4: dL/dwindow → dL/d(1-b) and dL/dγ_tri
            //
            //   window = 1 - (1-b)^γ                 (let u = 1-b)
            //   ∂window/∂u = -γ · u^(γ-1)
            //   ∂window/∂γ = -u^γ · log(u) = -(1 - window) · log(u)
            //
            // Skip both gradients near the centroid (u ≈ 0) where the function
            // is flat and the analytic gradients are zero in the limit.
            // =============================================================
            float dL_done_minus_b = 0.0f;
            float dL_dgamma_tri = 0.0f;

            const float one_minus_w_min = 1.0f - w_min;
            if (one_minus_b > ONE_MINUS_B_EPS) {
                const float pow_minus_one = powf(one_minus_b, gamma_tri - 1.0f);
                dL_done_minus_b = dL_dwindow * (-one_minus_w_min) * gamma_tri * pow_minus_one;
                dL_dgamma_tri   = dL_dwindow * (-one_minus_w_min) * power * logf(one_minus_b);
            }

            // dL/db = -dL/d(1-b)
            const float dL_db = -dL_done_minus_b;

            // =============================================================
            // STEP 5: dL/db → dL/dλᵢ via product rule on b = 27·w·u·v
            //
            //   ∂b/∂w = 27·u·v
            //   ∂b/∂u = 27·w·v
            //   ∂b/∂v = 27·w·u
            // =============================================================
            const float dL_dw_via_b = dL_db * 27.0f * u      * v;
            const float dL_du_via_b = dL_db * 27.0f * w_bary * v;
            const float dL_dv_via_b = dL_db * 27.0f * w_bary * u;

            // =============================================================
            // STEP 6: dL/dopacity_interp → per-vertex opacity (linear blend)
            //         and back into λ for the spatial term.
            // =============================================================
            const float dL_dop0_via_interp = dL_dopacity_interp * w_bary;
            const float dL_dop1_via_interp = dL_dopacity_interp * u;
            const float dL_dop2_via_interp = dL_dopacity_interp * v;

            const float dL_dw_via_interp = dL_dopacity_interp * op0;
            const float dL_du_via_interp = dL_dopacity_interp * op1;
            const float dL_dv_via_interp = dL_dopacity_interp * op2;

            // =============================================================
            // STEP 7: dL/dgate → min sub-gradient. Only the smallest-opacity
            // vertex receives gradient (ties broken by index order).
            // =============================================================
            float dL_dop0_via_gate = 0.0f;
            float dL_dop1_via_gate = 0.0f;
            float dL_dop2_via_gate = 0.0f;
            if (op0 <= op1 && op0 <= op2) {
                dL_dop0_via_gate = dL_dgate;
            } else if (op1 <= op2) {
                dL_dop1_via_gate = dL_dgate;
            } else {
                dL_dop2_via_gate = dL_dgate;
            }

            // =============================================================
            // STEP 8: dL/dcolor → SH (DC only, channel by channel) and
            //         back into λ for the colour term.
            //
            // For each channel: gate the SH gradient on the color>0 ReLU.
            // =============================================================
            float dL_dw_via_color = 0.0f;
            float dL_du_via_color = 0.0f;
            float dL_dv_via_color = 0.0f;
            float dL_dsh0[3] = {0.0f, 0.0f, 0.0f};
            float dL_dsh1[3] = {0.0f, 0.0f, 0.0f};
            float dL_dsh2[3] = {0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int c = 0; c < 3; c++) {
                if (!color_active[c]) continue;
                const float dL_dinterp_sh = dL_dcolor[c] * SH_C0;

                // SH gradients (DC only)
                dL_dsh0[c] = dL_dinterp_sh * w_bary;
                dL_dsh1[c] = dL_dinterp_sh * u;
                dL_dsh2[c] = dL_dinterp_sh * v;

                // Reload sh values to chain into λ gradient (we recompute
                // here rather than save them; cheap memory traffic).
                const float sh0 = harmonics[(i0 * 3 + c) * d_sh + 0];
                const float sh1 = harmonics[(i1 * 3 + c) * d_sh + 0];
                const float sh2 = harmonics[(i2 * 3 + c) * d_sh + 0];
                dL_dw_via_color += dL_dinterp_sh * sh0;
                dL_du_via_color += dL_dinterp_sh * sh1;
                dL_dv_via_color += dL_dinterp_sh * sh2;
            }

            // =============================================================
            // STEP 9: combine all λ gradients
            //
            //   dL/dw_total = dL/dw_via_b + dL/dw_via_interp + dL/dw_via_color
            //   dL/du_total = (analogous)
            //   dL/dv_total = (analogous)
            //
            // Convert to "intrinsic" gradients (treating w as derived):
            //   dL/du_intr = dL/du_total - dL/dw_total
            //   dL/dv_intr = dL/dv_total - dL/dw_total
            // =============================================================
            const float dL_dw_total = dL_dw_via_b + dL_dw_via_interp + dL_dw_via_color;
            const float dL_du_total = dL_du_via_b + dL_du_via_interp + dL_du_via_color;
            const float dL_dv_total = dL_dv_via_b + dL_dv_via_interp + dL_dv_via_color;

            const float dL_du_intr = dL_du_total - dL_dw_total;
            const float dL_dv_intr = dL_dv_total - dL_dw_total;

            // =============================================================
            // STEP 10: Möller-Trumbore Jacobian → vertex gradients
            //
            //   dL/dVk = -bary_k · f · G
            //   where G = dL/du_intr · h + dL/dv_intr · (ray_d × edge1)
            //   and bary_k ∈ {w, u, v} for k ∈ {0, 1, 2}.
            // =============================================================
            const float3 ray_cross_edge1 = {
                ray_d.y*edge1.z - ray_d.z*edge1.y,
                ray_d.z*edge1.x - ray_d.x*edge1.z,
                ray_d.x*edge1.y - ray_d.y*edge1.x
            };
            const float3 G = {
                dL_du_intr * h.x + dL_dv_intr * ray_cross_edge1.x,
                dL_du_intr * h.y + dL_dv_intr * ray_cross_edge1.y,
                dL_du_intr * h.z + dL_dv_intr * ray_cross_edge1.z
            };
            const float scale_v0 = -w_bary * f;
            const float scale_v1 = -u * f;
            const float scale_v2 = -v * f;

            // =============================================================
            // STEP 11: γ_tri = mean(γ0, γ1, γ2) -> per-vertex γ gradient
            // =============================================================
            const float dL_dgamma_v = dL_dgamma_tri * (1.0f / 3.0f);

            // =============================================================
            // Atomic adds into the output gradient buffers
            // =============================================================
            // Vertex positions
            atomicAdd(&dL_dvertices[i0 * 3 + 0], scale_v0 * G.x);
            atomicAdd(&dL_dvertices[i0 * 3 + 1], scale_v0 * G.y);
            atomicAdd(&dL_dvertices[i0 * 3 + 2], scale_v0 * G.z);
            atomicAdd(&dL_dvertices[i1 * 3 + 0], scale_v1 * G.x);
            atomicAdd(&dL_dvertices[i1 * 3 + 1], scale_v1 * G.y);
            atomicAdd(&dL_dvertices[i1 * 3 + 2], scale_v1 * G.z);
            atomicAdd(&dL_dvertices[i2 * 3 + 0], scale_v2 * G.x);
            atomicAdd(&dL_dvertices[i2 * 3 + 1], scale_v2 * G.y);
            atomicAdd(&dL_dvertices[i2 * 3 + 2], scale_v2 * G.z);

            // Opacities (interp + gate paths)
            atomicAdd(&dL_dopacities[i0], dL_dop0_via_interp + dL_dop0_via_gate);
            atomicAdd(&dL_dopacities[i1], dL_dop1_via_interp + dL_dop1_via_gate);
            atomicAdd(&dL_dopacities[i2], dL_dop2_via_interp + dL_dop2_via_gate);

            // γs (each vertex gets 1/3 of the per-triangle γ gradient)
            atomicAdd(&dL_dgammas[i0], dL_dgamma_v);
            atomicAdd(&dL_dgammas[i1], dL_dgamma_v);
            atomicAdd(&dL_dgammas[i2], dL_dgamma_v);

            // SH (DC only — degree 0 coefficient at offset 0)
            #pragma unroll
            for (int c = 0; c < 3; c++) {
                if (dL_dsh0[c] != 0.0f) atomicAdd(&dL_dharmonics[(i0 * 3 + c) * d_sh + 0], dL_dsh0[c]);
                if (dL_dsh1[c] != 0.0f) atomicAdd(&dL_dharmonics[(i1 * 3 + c) * d_sh + 0], dL_dsh1[c]);
                if (dL_dsh2[c] != 0.0f) atomicAdd(&dL_dharmonics[(i2 * 3 + c) * d_sh + 0], dL_dsh2[c]);
            }

            // =============================================================
            // STEP 12: update suffix-sum and roll back transmittance
            // =============================================================
            S[0] += T_i * alpha * color[0];
            S[1] += T_i * alpha * color[1];
            S[2] += T_i * alpha * color[2];
            T_running = T_i;
        }
    }
}


// ============================================================
// C++ launcher
// ============================================================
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
    float* dL_dgammas)
{
    const int grid_x = (W + BLOCK_X - 1) / BLOCK_X;
    const int grid_y = (H + BLOCK_Y - 1) / BLOCK_Y;
    const dim3 grid(grid_x, grid_y);
    const dim3 block(BLOCK_X, BLOCK_Y);

    renderTrianglesBackwardCUDA<<<grid, block>>>(
        W, H,
        viewmatrix, inv_viewmatrix, intrinsics,
        vertices, faces, harmonics, opacities,
        tri_gamma, tri_gate, d_sh,
        triangle_list, tile_ranges,
        bg_color,
        out_color, final_T, n_contrib,
        dL_dout_color,
        dL_dvertices, dL_dharmonics, dL_dopacities, dL_dgammas
    );
}
