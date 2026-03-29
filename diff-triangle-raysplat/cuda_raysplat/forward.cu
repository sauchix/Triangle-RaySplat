/*
 * Triangle-RaySplat: Forward CUDA Kernel
 * 
 * Tile-based ray-triangle intersection with perspective-correct 3D window function.
 * Based on the 3DGS/2DGS tile infrastructure, but replaces Gaussian evaluation
 * with Möller-Trumbore ray-triangle intersection + barycentric window function.
 *
 * Pipeline:
 *   1. preprocessTriangles: project vertices to screen, compute tile coverage
 *   2. [sort by tile+depth via CUB radix sort — handled in rasterizer_impl.cu]
 *   3. renderTriangles: per-pixel ray-triangle intersection + alpha blend
 */

#include "forward.h"
#include "auxiliary.h"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

// Tile size: 16x16 pixels per block
#define BLOCK_SIZE (BLOCK_X * BLOCK_Y)

// SH coefficient for DC (degree 0)
#define SH_C0 0.28209479177387814f


/**
 * Preprocess kernel: one thread per triangle.
 * Projects triangle vertices to screen space, computes bounding box,
 * determines which tiles the triangle overlaps.
 */
__global__ void preprocessTrianglesCUDA(
    int num_triangles,
    const float* __restrict__ vertices,      // [V, 3] world-space vertices
    const int* __restrict__ faces,           // [F, 3] face indices
    const float* __restrict__ viewmatrix,    // [4, 4] world-to-camera
    const float* __restrict__ projmatrix,    // [4, 4] full projection (unused, we use intrinsics)
    const float* __restrict__ intrinsics,    // [3, 3] camera intrinsics
    int W, int H,
    // Outputs:
    int* __restrict__ tiles_touched,         // [F] number of tiles this triangle covers
    float* __restrict__ depths,              // [F] mean depth for sorting
    int* __restrict__ radii,                 // [F] "radius" (max extent) for culling
    float2* __restrict__ screen_v0,          // [F] projected vertex 0
    float2* __restrict__ screen_v1,          // [F] projected vertex 1
    float2* __restrict__ screen_v2,          // [F] projected vertex 2
    int4* __restrict__ tile_rects            // [F] tile bounding rect (min_x, min_y, max_x, max_y)
)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_triangles) return;

    // Get face vertex indices
    int i0 = faces[idx * 3 + 0];
    int i1 = faces[idx * 3 + 1];
    int i2 = faces[idx * 3 + 2];

    // Load world-space vertices
    float3 v0_world = {vertices[i0 * 3], vertices[i0 * 3 + 1], vertices[i0 * 3 + 2]};
    float3 v1_world = {vertices[i1 * 3], vertices[i1 * 3 + 1], vertices[i1 * 3 + 2]};
    float3 v2_world = {vertices[i2 * 3], vertices[i2 * 3 + 1], vertices[i2 * 3 + 2]};

    // Transform to camera space
    // viewmatrix is row-major [4x4]
    float3 v0_cam, v1_cam, v2_cam;

    // v_cam = R * v_world + t  (viewmatrix rows)
    v0_cam.x = viewmatrix[0] * v0_world.x + viewmatrix[1] * v0_world.y + viewmatrix[2]  * v0_world.z + viewmatrix[3];
    v0_cam.y = viewmatrix[4] * v0_world.x + viewmatrix[5] * v0_world.y + viewmatrix[6]  * v0_world.z + viewmatrix[7];
    v0_cam.z = viewmatrix[8] * v0_world.x + viewmatrix[9] * v0_world.y + viewmatrix[10] * v0_world.z + viewmatrix[11];

    v1_cam.x = viewmatrix[0] * v1_world.x + viewmatrix[1] * v1_world.y + viewmatrix[2]  * v1_world.z + viewmatrix[3];
    v1_cam.y = viewmatrix[4] * v1_world.x + viewmatrix[5] * v1_world.y + viewmatrix[6]  * v1_world.z + viewmatrix[7];
    v1_cam.z = viewmatrix[8] * v1_world.x + viewmatrix[9] * v1_world.y + viewmatrix[10] * v1_world.z + viewmatrix[11];

    v2_cam.x = viewmatrix[0] * v2_world.x + viewmatrix[1] * v2_world.y + viewmatrix[2]  * v2_world.z + viewmatrix[3];
    v2_cam.y = viewmatrix[4] * v2_world.x + viewmatrix[5] * v2_world.y + viewmatrix[6]  * v2_world.z + viewmatrix[7];
    v2_cam.z = viewmatrix[8] * v2_world.x + viewmatrix[9] * v2_world.y + viewmatrix[10] * v2_world.z + viewmatrix[11];

    // Cull triangles behind camera
    float min_z = fminf(fminf(v0_cam.z, v1_cam.z), v2_cam.z);
    if (min_z < 0.01f) {
        tiles_touched[idx] = 0;
        radii[idx] = 0;
        return;
    }

    // Project to screen using intrinsics
    // pixel = K * v_cam / v_cam.z
    float fx = intrinsics[0];  // intrinsics[0][0]
    float fy = intrinsics[4];  // intrinsics[1][1]
    float cx = intrinsics[2];  // intrinsics[0][2]
    float cy = intrinsics[5];  // intrinsics[1][2]

    float2 sv0 = {fx * v0_cam.x / v0_cam.z + cx, fy * v0_cam.y / v0_cam.z + cy};
    float2 sv1 = {fx * v1_cam.x / v1_cam.z + cx, fy * v1_cam.y / v1_cam.z + cy};
    float2 sv2 = {fx * v2_cam.x / v2_cam.z + cx, fy * v2_cam.y / v2_cam.z + cy};

    screen_v0[idx] = sv0;
    screen_v1[idx] = sv1;
    screen_v2[idx] = sv2;

    // Mean depth for sorting
    depths[idx] = (v0_cam.z + v1_cam.z + v2_cam.z) / 3.0f;

    // Compute screen-space bounding box
    float min_x = fminf(fminf(sv0.x, sv1.x), sv2.x);
    float max_x = fmaxf(fmaxf(sv0.x, sv1.x), sv2.x);
    float min_y = fminf(fminf(sv0.y, sv1.y), sv2.y);
    float max_y = fmaxf(fmaxf(sv0.y, sv1.y), sv2.y);

    // Clamp to image bounds
    min_x = fmaxf(min_x, 0.0f);
    min_y = fmaxf(min_y, 0.0f);
    max_x = fminf(max_x, (float)W);
    max_y = fminf(max_y, (float)H);

    // Check if triangle is visible
    if (min_x >= max_x || min_y >= max_y) {
        tiles_touched[idx] = 0;
        radii[idx] = 0;
        return;
    }

    // Convert to tile coordinates
    int tile_min_x = (int)(min_x) / BLOCK_X;
    int tile_min_y = (int)(min_y) / BLOCK_Y;
    int tile_max_x = ((int)(max_x) + BLOCK_X - 1) / BLOCK_X;
    int tile_max_y = ((int)(max_y) + BLOCK_Y - 1) / BLOCK_Y;

    // Clamp to tile grid
    int grid_x = (W + BLOCK_X - 1) / BLOCK_X;
    int grid_y = (H + BLOCK_Y - 1) / BLOCK_Y;
    tile_min_x = max(0, tile_min_x);
    tile_min_y = max(0, tile_min_y);
    tile_max_x = min(grid_x, tile_max_x);
    tile_max_y = min(grid_y, tile_max_y);

    tile_rects[idx] = {tile_min_x, tile_min_y, tile_max_x, tile_max_y};
    tiles_touched[idx] = (tile_max_y - tile_min_y) * (tile_max_x - tile_min_x);
    radii[idx] = (int)ceilf(fmaxf(max_x - min_x, max_y - min_y) / 2.0f);
}


/**
 * Duplicate triangles into per-tile lists with (tile_id | depth) keys for sorting.
 * Same pattern as 3DGS duplicateWithKeys.
 */
__global__ void duplicateWithKeysCUDA(
    int num_triangles,
    const float* __restrict__ depths,
    const int* __restrict__ offsets,          // prefix sum of tiles_touched
    const int4* __restrict__ tile_rects,
    uint64_t* __restrict__ triangle_keys_unsorted,
    uint32_t* __restrict__ triangle_values_unsorted,
    int grid_x
)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_triangles) return;

    int4 rect = tile_rects[idx];
    if (rect.z <= rect.x || rect.w <= rect.y) return;

    int off = (idx == 0) ? 0 : offsets[idx - 1];
    uint32_t depth_bits = *((uint32_t*)&depths[idx]);

    for (int ty = rect.y; ty < rect.w; ty++) {
        for (int tx = rect.x; tx < rect.z; tx++) {
            uint64_t tile_id = (uint64_t)(ty * grid_x + tx);
            triangle_keys_unsorted[off] = (tile_id << 32) | (uint64_t)depth_bits;
            triangle_values_unsorted[off] = (uint32_t)idx;
            off++;
        }
    }
}


/**
 * Main rendering kernel: one block per tile, one thread per pixel.
 * 
 * For each pixel:
 *   1. Generate ray from camera through pixel
 *   2. For each triangle in this tile (sorted front-to-back):
 *      a. Möller-Trumbore ray-triangle intersection
 *      b. If hit: compute window function from 3D barycentrics
 *      c. Interpolate color and opacity via barycentrics
 *      d. Alpha-blend into pixel color
 *      e. Early termination when transmittance < threshold
 */
__global__ void __launch_bounds__(BLOCK_SIZE)
renderTrianglesCUDA(
    const int W, const int H,
    // Camera
    const float* __restrict__ viewmatrix,    // [4, 4] world-to-camera
    const float* __restrict__ inv_viewmatrix, // [4, 4] camera-to-world
    const float* __restrict__ intrinsics,    // [3, 3]
    // Triangle data
    const float* __restrict__ vertices,      // [V, 3] world space
    const int* __restrict__ faces,           // [F, 3]
    const float* __restrict__ harmonics,     // [V, 3, D_SH] per-vertex SH
    const float* __restrict__ opacities,     // [V] per-vertex opacity
    int d_sh,                                 // number of SH coefficients per channel
    float sigma,                              // window function sharpness
    // Tile sorting results
    const uint32_t* __restrict__ triangle_list,  // sorted triangle indices
    const uint2* __restrict__ tile_ranges,       // [num_tiles] start/end in triangle_list
    // Background
    const float* __restrict__ bg_color,          // [3]
    // Output
    float* __restrict__ out_color,               // [3, H, W]
    int* __restrict__ n_contrib                   // [H, W] number of contributing triangles per pixel
)
{
    // Identify tile and pixel
    auto block = cg::this_thread_block();
    int tile_id = blockIdx.y * gridDim.x + blockIdx.x;
    int pix_x = blockIdx.x * BLOCK_X + threadIdx.x;
    int pix_y = blockIdx.y * BLOCK_Y + threadIdx.y;
    int pix_id = pix_y * W + pix_x;
    bool inside = (pix_x < W && pix_y < H);

    // Get range of triangles for this tile
    uint2 range = tile_ranges[tile_id];
    int num_batches = (range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // Camera parameters
    float fx = intrinsics[0];
    float fy = intrinsics[4];
    float cx = intrinsics[2];
    float cy = intrinsics[5];

    // Generate ray for this pixel (in world space)
    // Camera origin = inv_viewmatrix translation column
    float3 ray_o = {inv_viewmatrix[3], inv_viewmatrix[7], inv_viewmatrix[11]};

    // Camera-space direction: K^-1 * pixel
    float cam_dx = ((float)pix_x + 0.5f - cx) / fx;
    float cam_dy = ((float)pix_y + 0.5f - cy) / fy;
    float cam_dz = 1.0f;

    // Rotate to world space: R^T * cam_dir (inv_viewmatrix upper-left 3x3)
    float3 ray_d;
    ray_d.x = inv_viewmatrix[0] * cam_dx + inv_viewmatrix[1] * cam_dy + inv_viewmatrix[2]  * cam_dz;
    ray_d.y = inv_viewmatrix[4] * cam_dx + inv_viewmatrix[5] * cam_dy + inv_viewmatrix[6]  * cam_dz;
    ray_d.z = inv_viewmatrix[8] * cam_dx + inv_viewmatrix[9] * cam_dy + inv_viewmatrix[10] * cam_dz;

    // Normalize ray direction
    float ray_len = sqrtf(ray_d.x * ray_d.x + ray_d.y * ray_d.y + ray_d.z * ray_d.z);
    ray_d.x /= ray_len;
    ray_d.y /= ray_len;
    ray_d.z /= ray_len;

    // Alpha blending accumulators
    float T = 1.0f;
    float C[3] = {0.0f, 0.0f, 0.0f};
    int last_contributor = 0;
    bool done = false;

    // Shared memory for collaborative loading (same pattern as 3DGS)
    __shared__ int collected_ids[BLOCK_SIZE];

    // Process triangles in batches
    for (int batch = 0; batch < num_batches; batch++) {
        // Collaboratively load triangle indices into shared memory
        int all_done = __syncthreads_count(done);
        if (all_done == BLOCK_SIZE) break;

        int progress = range.x + batch * BLOCK_SIZE + block.thread_rank();
        if (progress < range.y) {
            collected_ids[block.thread_rank()] = triangle_list[progress];
        }
        __syncthreads();

        // Each thread processes its pixel against the loaded triangles
        int batch_end = min(BLOCK_SIZE, (int)(range.y - range.x) - batch * BLOCK_SIZE);
        for (int j = 0; j < batch_end; j++) {
            if (done || !inside) continue;
    
            int tri_idx = collected_ids[j];

            // Load triangle vertices (world space)
            int i0 = faces[tri_idx * 3 + 0];
            int i1 = faces[tri_idx * 3 + 1];
            int i2 = faces[tri_idx * 3 + 2];

            float3 v0 = {vertices[i0 * 3], vertices[i0 * 3 + 1], vertices[i0 * 3 + 2]};
            float3 v1 = {vertices[i1 * 3], vertices[i1 * 3 + 1], vertices[i1 * 3 + 2]};
            float3 v2 = {vertices[i2 * 3], vertices[i2 * 3 + 1], vertices[i2 * 3 + 2]};

            // ============================================================
            // Möller-Trumbore ray-triangle intersection
            // This is the PERSPECTIVE-CORRECT operation — the intersection
            // point and barycentrics are computed in 3D world space
            // ============================================================
            float3 edge1 = {v1.x - v0.x, v1.y - v0.y, v1.z - v0.z};
            float3 edge2 = {v2.x - v0.x, v2.y - v0.y, v2.z - v0.z};

            // h = ray_d × edge2
            float3 h;
            h.x = ray_d.y * edge2.z - ray_d.z * edge2.y;
            h.y = ray_d.z * edge2.x - ray_d.x * edge2.z;
            h.z = ray_d.x * edge2.y - ray_d.y * edge2.x;

            float a = edge1.x * h.x + edge1.y * h.y + edge1.z * h.z;

            // Ray parallel to triangle — skip
            if (fabsf(a) < 1e-8f) continue;

            float f = 1.0f / a;
            float3 s = {ray_o.x - v0.x, ray_o.y - v0.y, ray_o.z - v0.z};
            float u = f * (s.x * h.x + s.y * h.y + s.z * h.z);

            if (u < 0.0f || u > 1.0f) continue;

            // q = s × edge1
            float3 q;
            q.x = s.y * edge1.z - s.z * edge1.y;
            q.y = s.z * edge1.x - s.x * edge1.z;
            q.z = s.x * edge1.y - s.y * edge1.x;

            float v = f * (ray_d.x * q.x + ray_d.y * q.y + ray_d.z * q.z);

            if (v < 0.0f || (u + v) > 1.0f) continue;

            float t = f * (edge2.x * q.x + edge2.y * q.y + edge2.z * q.z);
            if (t <= 0.0f) continue;

            // HIT! Barycentric coordinates: (w, u, v) for (v0, v1, v2)
            float w_bary = 1.0f - u - v;

            // ============================================================
            // 3D window function: 1 - exp(-σ × min_bary²)
            // Evaluated using barycentrics from the 3D intersection point
            // This is the PERSPECTIVE-CORRECT advantage over 2D rasterisation
            // ============================================================
            float min_bary = fminf(fminf(w_bary, u), v);
            float window = 1.0f - expf(-sigma * min_bary * min_bary);

            // ============================================================
            // Interpolate per-vertex opacity
            // ============================================================
            float op0 = opacities[i0];
            float op1 = opacities[i1];
            float op2 = opacities[i2];
            float interp_opacity = w_bary * op0 + u * op1 + v * op2;

            // Final alpha
            float alpha = window * interp_opacity;
            alpha = fminf(alpha, 0.99f);
            if (alpha < 1.0f / 255.0f) continue;

            // Early termination
            float test_T = T * (1.0f - alpha);
            if (test_T < 0.0001f) {
                done = true;
                continue;
            }

            // ============================================================
            // Interpolate color: barycentric interpolation of vertex SH
            // For prototype: DC (degree 0) only
            // ============================================================
            float color[3];
            for (int c = 0; c < 3; c++) {
                float sh0 = harmonics[(i0 * 3 + c) * d_sh + 0];  // DC coefficient
                float sh1 = harmonics[(i1 * 3 + c) * d_sh + 0];
                float sh2 = harmonics[(i2 * 3 + c) * d_sh + 0];
                float interp_sh = w_bary * sh0 + u * sh1 + v * sh2;
                color[c] = fmaxf(0.0f, SH_C0 * interp_sh + 0.5f);
            }

            // ============================================================
            // Alpha blend: C += T × α × color; T *= (1 - α)
            // Same formulation as 3DGS/2DGS
            // ============================================================
            C[0] += T * alpha * color[0];
            C[1] += T * alpha * color[1];
            C[2] += T * alpha * color[2];
            T = test_T;
            last_contributor = range.x + batch * BLOCK_SIZE + j;    // offset into sorted list
        }
    }

    // Add background color
    if (inside) {
        C[0] += T * bg_color[0];
        C[1] += T * bg_color[1];
        C[2] += T * bg_color[2];

        out_color[0 * H * W + pix_id] = C[0];
        out_color[1 * H * W + pix_id] = C[1];
        out_color[2 * H * W + pix_id] = C[2];
        n_contrib[pix_id] = last_contributor;
    }
}


// C++ wrapper functions called from raysplat_impl.cu
void preprocessTriangles(
    int num_triangles,
    const float* vertices,
    const int* faces,
    const float* viewmatrix,
    const float* projmatrix,
    const float* intrinsics,
    int W, int H,
    int* tiles_touched,
    float* depths,
    int* radii,
    float2* screen_v0,
    float2* screen_v1,
    float2* screen_v2,
    int4* tile_rects
)
{
    int blocks = (num_triangles + 255) / 256;
    preprocessTrianglesCUDA<<<blocks, 256>>>(
        num_triangles, vertices, faces,
        viewmatrix, projmatrix, intrinsics,
        W, H,
        tiles_touched, depths, radii,
        screen_v0, screen_v1, screen_v2,
        tile_rects
    );
}

void duplicateWithKeys(
    int num_triangles,
    const float* depths,
    const int* offsets,
    const int4* tile_rects,
    uint64_t* keys_unsorted,
    uint32_t* values_unsorted,
    int grid_x
)
{
    int blocks = (num_triangles + 255) / 256;
    duplicateWithKeysCUDA<<<blocks, 256>>>(
        num_triangles, depths, offsets, tile_rects,
        keys_unsorted, values_unsorted, grid_x
    );
}

void renderTriangles(
    int W, int H,
    const float* viewmatrix,
    const float* inv_viewmatrix,
    const float* intrinsics,
    const float* vertices,
    const int* faces,
    const float* harmonics,
    const float* opacities,
    int d_sh,
    float sigma,
    const uint32_t* triangle_list,
    const uint2* tile_ranges,
    const float* bg_color,
    float* out_color,
    int* n_contrib
)
{
    int grid_x = (W + BLOCK_X - 1) / BLOCK_X;
    int grid_y = (H + BLOCK_Y - 1) / BLOCK_Y;
    dim3 grid(grid_x, grid_y);
    dim3 block(BLOCK_X, BLOCK_Y);

    renderTrianglesCUDA<<<grid, block>>>(
        W, H,
        viewmatrix, inv_viewmatrix, intrinsics,
        vertices, faces, harmonics, opacities,
        d_sh, sigma,
        triangle_list, tile_ranges,
        bg_color,
        out_color, n_contrib
    );
}