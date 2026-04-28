/*
 * Triangle-RaySplat: Forward CUDA kernels.
 *
 * Tile-based ray-triangle rasterization with the bubble + 2DTS-style
 * annealing window function. Heavily based on the 3DGS / 2DGS / Triangle
 * Splatting tile pipeline; the per-pixel work is replaced with
 * Möller-Trumbore intersection in 3D world space + a barycentric falloff.
 *
 * Pipeline:
 *   1. preprocessTriangles  (one thread per triangle):
 *        - transform vertices to camera space
 *        - cull behind near plane
 *        - project to screen
 *        - compute screen-space bounding box and tile coverage
 *        - derive per-triangle γ (mean) and opacity gate (min)
 *
 *   2. (sort by tile+depth via CUB radix sort, in raysplat_impl.cu)
 *
 *   3. renderTriangles  (one block per tile, one thread per pixel):
 *        - cast a ray
 *        - for each triangle in the tile front-to-back:
 *            * Möller-Trumbore intersection in world space
 *            * bubble interiority b = 27·λ₁·λ₂·λ₃
 *            * window w = exp(-½ · (1-b)^(2γ_tri))
 *            * α = w · (linear barycentric blend of vertex opacities) · gate
 *            * alpha-blend front-to-back, early-terminate when T < ε
 *
 * Indexing convention: viewmatrix and inv_viewmatrix are row-major float[16].
 * intrinsics is row-major float[9].
 */

#include "forward.h"
#include "auxiliary.h"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

// Tile size: 16x16 pixels per block (set in auxiliary.h)
#define BLOCK_SIZE (BLOCK_X * BLOCK_Y)

// SH DC coefficient
#define SH_C0 0.28209479177387814f

// Numerical safety thresholds
#define MOELLER_TRUMBORE_EPS 1e-8f
#define NEAR_PLANE 0.01f
#define ALPHA_MAX 0.99f
#define ALPHA_MIN (1.0f / 255.0f)
#define T_MIN 1e-4f


// ============================================================
// Device helpers
// ============================================================

__device__ __forceinline__ float3 load_vec3(const float* __restrict__ p, int idx)
{
    return {p[idx * 3 + 0], p[idx * 3 + 1], p[idx * 3 + 2]};
}

// Row-major 4x4 matrix * (vec3, 1). Translation lives at columns 3, 7, 11.
__device__ __forceinline__ float3 mat4_mul_point(const float* __restrict__ M, float3 v)
{
    float3 r;
    r.x = M[ 0]*v.x + M[ 1]*v.y + M[ 2]*v.z + M[ 3];
    r.y = M[ 4]*v.x + M[ 5]*v.y + M[ 6]*v.z + M[ 7];
    r.z = M[ 8]*v.x + M[ 9]*v.y + M[10]*v.z + M[11];
    return r;
}

// Row-major 4x4 matrix's upper-left 3x3 * vec3.
__device__ __forceinline__ float3 mat4_rotate(const float* __restrict__ M, float3 v)
{
    float3 r;
    r.x = M[ 0]*v.x + M[ 1]*v.y + M[ 2]*v.z;
    r.y = M[ 4]*v.x + M[ 5]*v.y + M[ 6]*v.z;
    r.z = M[ 8]*v.x + M[ 9]*v.y + M[10]*v.z;
    return r;
}


// ============================================================
// Preprocess kernel
// ============================================================
//
// One thread per triangle. Projects vertices, culls offscreen / behind
// camera triangles, computes tile coverage, and derives the per-triangle
// γ (mean of vertex γs) and gate (min of vertex opacities).
//
__global__ void preprocessTrianglesCUDA(
    int num_triangles,
    const float* __restrict__ vertices,
    const int*   __restrict__ faces,
    const float* __restrict__ opacities,
    const float* __restrict__ gammas,
    const float* __restrict__ viewmatrix,
    const float* __restrict__ intrinsics,
    int W, int H,
    uint32_t* __restrict__ tiles_touched,
    float*  __restrict__ depths,
    int*    __restrict__ radii,
    float2* __restrict__ screen_v0,
    float2* __restrict__ screen_v1,
    float2* __restrict__ screen_v2,
    int4*   __restrict__ tile_rects,
    float*  __restrict__ tri_gamma,
    float*  __restrict__ tri_gate)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_triangles) return;

    // ---- Load vertex indices and world-space positions
    int i0 = faces[idx * 3 + 0];
    int i1 = faces[idx * 3 + 1];
    int i2 = faces[idx * 3 + 2];

    float3 v0_w = load_vec3(vertices, i0);
    float3 v1_w = load_vec3(vertices, i1);
    float3 v2_w = load_vec3(vertices, i2);

    // ---- Transform to camera space (row-major w2c)
    float3 v0_c = mat4_mul_point(viewmatrix, v0_w);
    float3 v1_c = mat4_mul_point(viewmatrix, v1_w);
    float3 v2_c = mat4_mul_point(viewmatrix, v2_w);

    // ---- Per-triangle γ and gate. Compute these unconditionally; the cost
    // is negligible and even culled triangles need a defined value (the
    // backward kernel may still touch them through atomic adds if logic
    // changes).
    float g0 = gammas[i0];
    float g1 = gammas[i1];
    float g2 = gammas[i2];
    tri_gamma[idx] = (g0 + g1 + g2) * (1.0f / 3.0f);

    float o0 = opacities[i0];
    float o1 = opacities[i1];
    float o2 = opacities[i2];
    tri_gate[idx] = fminf(fminf(o0, o1), o2);

    // ---- Cull behind the near plane. We use the smallest z across the
    // three vertices. Conservative: a triangle that is partially in front
    // and partially behind would be incorrectly culled. For the pixel-grid
    // topology this is acceptable; any straddling triangle is a silhouette
    // spanner that we want suppressed anyway.
    float min_z = fminf(fminf(v0_c.z, v1_c.z), v2_c.z);
    if (min_z < NEAR_PLANE) {
        tiles_touched[idx] = 0;
        radii[idx] = 0;
        return;
    }

    // ---- Project to screen using intrinsics (row-major 3x3)
    float fx = intrinsics[0];
    float fy = intrinsics[4];
    float cx = intrinsics[2];
    float cy = intrinsics[5];

    float2 sv0 = {fx * v0_c.x / v0_c.z + cx, fy * v0_c.y / v0_c.z + cy};
    float2 sv1 = {fx * v1_c.x / v1_c.z + cx, fy * v1_c.y / v1_c.z + cy};
    float2 sv2 = {fx * v2_c.x / v2_c.z + cx, fy * v2_c.y / v2_c.z + cy};

    screen_v0[idx] = sv0;
    screen_v1[idx] = sv1;
    screen_v2[idx] = sv2;

    // Mean depth as the sort key. Mean depth is fine for the pixel-grid
    // topology since triangles are small.
    depths[idx] = (v0_c.z + v1_c.z + v2_c.z) * (1.0f / 3.0f);

    // ---- Screen-space bounding box, clamped to image bounds
    float min_x = fminf(fminf(sv0.x, sv1.x), sv2.x);
    float max_x = fmaxf(fmaxf(sv0.x, sv1.x), sv2.x);
    float min_y = fminf(fminf(sv0.y, sv1.y), sv2.y);
    float max_y = fmaxf(fmaxf(sv0.y, sv1.y), sv2.y);

    min_x = fmaxf(min_x, 0.0f);
    min_y = fmaxf(min_y, 0.0f);
    max_x = fminf(max_x, (float)W);
    max_y = fminf(max_y, (float)H);

    if (min_x >= max_x || min_y >= max_y) {
        tiles_touched[idx] = 0;
        radii[idx] = 0;
        return;
    }

    // Convert to tile coordinates
    int tile_min_x = (int)(min_x) / BLOCK_X;
    int tile_min_y = (int)(min_y) / BLOCK_Y;
    int tile_max_x = (int)ceilf(max_x / (float)BLOCK_X);
    int tile_max_y = (int)ceilf(max_y / (float)BLOCK_Y);

    int grid_x = (W + BLOCK_X - 1) / BLOCK_X;
    int grid_y = (H + BLOCK_Y - 1) / BLOCK_Y;
    tile_min_x = max(0, tile_min_x);
    tile_min_y = max(0, tile_min_y);
    tile_max_x = min(grid_x, tile_max_x);
    tile_max_y = min(grid_y, tile_max_y);

    tile_rects[idx] = {tile_min_x, tile_min_y, tile_max_x, tile_max_y};
    tiles_touched[idx] = (tile_max_y - tile_min_y) * (tile_max_x - tile_min_x);
    radii[idx] = (int)ceilf(fmaxf(max_x - min_x, max_y - min_y) * 0.5f);
}


// ============================================================
// Render kernel
// ============================================================
//
// One block per tile (16x16 pixels), one thread per pixel. The block
// cooperatively walks through the sorted triangle list for this tile,
// loading triangle indices into shared memory in batches of BLOCK_SIZE.
// Each thread tests its pixel against every triangle in the batch.
//
// Per-pixel inner loop:
//   - Möller-Trumbore intersection (world space)
//   - if hit:
//       λ₁ = 1 - u - v,  λ₂ = u,  λ₃ = v
//       b   = 27 · λ₁ · λ₂ · λ₃
//       win = exp(-½ · (1 - b)^(2 γ_tri))
//       α   = win · (λ·o)_blend · gate_tri,  clamped & gated
//       blend front-to-back
//       early exit when transmittance T drops below T_MIN
//
__global__ void __launch_bounds__(BLOCK_SIZE)
renderTrianglesCUDA(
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
    // Outputs
    float* __restrict__ out_color,   // [3, H, W]
    float* __restrict__ final_T,     // [H, W]
    int*   __restrict__ n_contrib    // [H, W]
)
{
    auto block = cg::this_thread_block();

    // ---- Pixel / tile identification
    const int tile_id = blockIdx.y * gridDim.x + blockIdx.x;
    const int pix_x = blockIdx.x * BLOCK_X + threadIdx.x;
    const int pix_y = blockIdx.y * BLOCK_Y + threadIdx.y;
    const int pix_id = pix_y * W + pix_x;
    const bool inside = (pix_x < W && pix_y < H);

    const uint2 range = tile_ranges[tile_id];
    const int num_in_tile = (int)(range.y - range.x);
    const int num_batches = (num_in_tile + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // ---- Camera intrinsics (row-major 3x3)
    const float fx = intrinsics[0];
    const float fy = intrinsics[4];
    const float cx = intrinsics[2];
    const float cy = intrinsics[5];

    // ---- Ray origin = inv_viewmatrix translation column (rows 0..2, col 3)
    const float3 ray_o = {
        inv_viewmatrix[ 3],
        inv_viewmatrix[ 7],
        inv_viewmatrix[11]
    };

    // ---- Ray direction in world space
    // Camera-space pixel direction (centred sample)
    const float cam_dx = ((float)pix_x + 0.5f - cx) / fx;
    const float cam_dy = ((float)pix_y + 0.5f - cy) / fy;
    const float cam_dz = 1.0f;
    float3 ray_d = mat4_rotate(inv_viewmatrix,
                               make_float3(cam_dx, cam_dy, cam_dz));
    const float ray_len = sqrtf(ray_d.x*ray_d.x + ray_d.y*ray_d.y + ray_d.z*ray_d.z);
    const float inv_len = 1.0f / fmaxf(ray_len, 1e-20f);
    ray_d.x *= inv_len; ray_d.y *= inv_len; ray_d.z *= inv_len;

    // ---- Compositing accumulators
    float T = 1.0f;
    float C[3] = {0.0f, 0.0f, 0.0f};
    int   last_contributor = 0;
    bool  done = false;

    // ---- Shared-memory cache of triangle indices for the current batch
    __shared__ int collected_ids[BLOCK_SIZE];

    for (int batch = 0; batch < num_batches; batch++)
    {
        // Early-out if every thread in the block is done.
        const int all_done = __syncthreads_count(done);
        if (all_done == BLOCK_SIZE) break;

        // Cooperative load of triangle indices
        const int progress = (int)range.x + batch * BLOCK_SIZE + (int)block.thread_rank();
        if (progress < (int)range.y) {
            collected_ids[block.thread_rank()] = (int)triangle_list[progress];
        }
        __syncthreads();

        const int batch_end = min(BLOCK_SIZE, num_in_tile - batch * BLOCK_SIZE);

        // Inner loop: walk this batch of triangles for this pixel
        for (int j = 0; j < batch_end; j++)
        {
            if (done || !inside) continue;

            const int tri_idx = collected_ids[j];

            // ---- Load vertex indices and positions
            const int i0 = faces[tri_idx * 3 + 0];
            const int i1 = faces[tri_idx * 3 + 1];
            const int i2 = faces[tri_idx * 3 + 2];

            const float3 v0 = load_vec3(vertices, i0);
            const float3 v1 = load_vec3(vertices, i1);
            const float3 v2 = load_vec3(vertices, i2);

            // ---- Möller-Trumbore intersection (world space)
            const float3 edge1 = {v1.x - v0.x, v1.y - v0.y, v1.z - v0.z};
            const float3 edge2 = {v2.x - v0.x, v2.y - v0.y, v2.z - v0.z};

            // h = ray_d × edge2
            const float3 h = {
                ray_d.y * edge2.z - ray_d.z * edge2.y,
                ray_d.z * edge2.x - ray_d.x * edge2.z,
                ray_d.x * edge2.y - ray_d.y * edge2.x
            };
            const float a = edge1.x * h.x + edge1.y * h.y + edge1.z * h.z;
            if (fabsf(a) < MOELLER_TRUMBORE_EPS) continue;  // ray parallel to triangle

            const float f = 1.0f / a;
            const float3 s = {ray_o.x - v0.x, ray_o.y - v0.y, ray_o.z - v0.z};
            const float u = f * (s.x * h.x + s.y * h.y + s.z * h.z);
            if (u < 0.0f || u > 1.0f) continue;

            // q = s × edge1
            const float3 q = {
                s.y * edge1.z - s.z * edge1.y,
                s.z * edge1.x - s.x * edge1.z,
                s.x * edge1.y - s.y * edge1.x
            };
            const float v = f * (ray_d.x * q.x + ray_d.y * q.y + ray_d.z * q.z);
            if (v < 0.0f || (u + v) > 1.0f) continue;

            const float t = f * (edge2.x * q.x + edge2.y * q.y + edge2.z * q.z);
            if (t <= 0.0f) continue;

            // ---- Barycentrics (w, u, v) for (v0, v1, v2)
            const float w_bary = 1.0f - u - v;

            // ---- Bubble interiority + 2DTS-style annealing
            // b ∈ [0, 1] inside the triangle: b = 0 on edges, b = 1 at centroid.
            const float b = 27.0f * w_bary * u * v;

            // Numerical guard: b can dip slightly below 0 or above 1 due to
            // floating-point noise right on edges/centroid. Clamp to keep
            // (1-b) in a safe range for powf.
            const float one_minus_b = fmaxf(0.0f, 1.0f - b);

            const float gamma = tri_gamma[tri_idx];

            // window = w_min + (1 - w_min) · (1 - (1-b)^γ)
            //   At edges (b=0): window = w_min  (small but nonzero — prevents edge bleed)
            //   At centroid (b=1): window = 1
            //   As γ → ∞: window converges to indicator scaled to [w_min, 1]
            const float w_min = 0.1f;
            const float power = powf(one_minus_b, gamma);
            const float window = w_min + (1.0f - w_min) * (1.0f - power);


            // ---- Linear barycentric blend of vertex opacities
            // (the spatial term — gives dense gradient to all three vertex
            // opacities through the triangle interior)
            const float op0 = opacities[i0];
            const float op1 = opacities[i1];
            const float op2 = opacities[i2];
            const float opacity_interp = w_bary * op0 + u * op1 + v * op2;

            // ---- Per-triangle gate (min of vertex opacities, precomputed)
            const float gate = tri_gate[tri_idx];

            // ---- Final alpha
            // float alpha = window * opacity_interp * gate;
            float alpha = window * opacity_interp;
            
            alpha = fminf(alpha, ALPHA_MAX);
            if (alpha < ALPHA_MIN) continue;

            // ---- Early-termination check
            const float test_T = T * (1.0f - alpha);
            if (test_T < T_MIN) {
                done = true;
                continue;
            }

            // ---- Colour: barycentric blend of per-vertex DC SH only
            // (higher-order SH would need view direction; left for later)
            float color[3];
            #pragma unroll
            for (int c = 0; c < 3; c++) {
                const float sh0 = harmonics[(i0 * 3 + c) * d_sh + 0];
                const float sh1 = harmonics[(i1 * 3 + c) * d_sh + 0];
                const float sh2 = harmonics[(i2 * 3 + c) * d_sh + 0];
                const float interp_sh = w_bary * sh0 + u * sh1 + v * sh2;
                color[c] = fmaxf(0.0f, SH_C0 * interp_sh + 0.5f);
            }

            // ---- Front-to-back composite
            C[0] += T * alpha * color[0];
            C[1] += T * alpha * color[1];
            C[2] += T * alpha * color[2];
            T = test_T;

            // Track the global sorted-list offset of the last contributor;
            // backward uses this to bound its replay loop.
            last_contributor = (int)range.x + batch * BLOCK_SIZE + j;
        }
    }

    // ---- Add background, write outputs
    if (inside) {
        out_color[0 * H * W + pix_id] = C[0] + T * bg_color[0];
        out_color[1 * H * W + pix_id] = C[1] + T * bg_color[1];
        out_color[2 * H * W + pix_id] = C[2] + T * bg_color[2];
        final_T[pix_id] = T;
        n_contrib[pix_id] = last_contributor;
    }
}


// ============================================================
// C++ launchers
// ============================================================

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
    float*  tri_gate)
{
    const int blocks = (num_triangles + 255) / 256;
    preprocessTrianglesCUDA<<<blocks, 256>>>(
        num_triangles, vertices, faces, opacities, gammas,
        viewmatrix, intrinsics, W, H,
        tiles_touched, depths, radii,
        screen_v0, screen_v1, screen_v2,
        tile_rects, tri_gamma, tri_gate
    );
}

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
    int*   n_contrib)
{
    const int grid_x = (W + BLOCK_X - 1) / BLOCK_X;
    const int grid_y = (H + BLOCK_Y - 1) / BLOCK_Y;
    const dim3 grid(grid_x, grid_y);
    const dim3 block(BLOCK_X, BLOCK_Y);

    renderTrianglesCUDA<<<grid, block>>>(
        W, H,
        viewmatrix, inv_viewmatrix, intrinsics,
        vertices, faces, harmonics, opacities,
        tri_gamma, tri_gate, d_sh,
        triangle_list, tile_ranges,
        bg_color,
        out_color, final_T, n_contrib
    );
}