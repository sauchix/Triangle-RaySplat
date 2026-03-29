/*
 * Rasterizer implementation: orchestrates preprocess → sort → render.
 * Uses CUB radix sort (same as 3DGS) for tile-based sorting.
 */

#include "raysplat_impl.h"
#include "forward.h"
#include "backward.h"
#include "auxiliary.h"
#include <cub/cub.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cuda_runtime.h>
#include <vector>

// Identify tile ranges after sorting
__global__ void identifyTileRanges(
    int num_rendered,
    const uint64_t* __restrict__ keys,
    uint2* __restrict__ ranges
)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_rendered) return;

    uint32_t tile_id = (uint32_t)(keys[idx] >> 32);

    if (idx == 0) {
        ranges[tile_id].x = 0;
    } else {
        uint32_t prev_tile = (uint32_t)(keys[idx - 1] >> 32);
        if (tile_id != prev_tile) {
            ranges[prev_tile].y = idx;
            ranges[tile_id].x = idx;
        }
    }
    if (idx == num_rendered - 1) {
        ranges[tile_id].y = num_rendered;
    }
}


int TriangleRaysplat::forward(
    int num_vertices,
    int num_triangles,
    const float* vertices,
    const int* faces,
    const float* harmonics,
    const float* opacities,
    int d_sh,
    float sigma,
    const float* viewmatrix,
    const float* inv_viewmatrix,
    const float* intrinsics,
    const float* bg_color,
    int W, int H,
    // Outputs
    float* out_color,
    int* radii,
    // Intermediate buffers (stored for backward)
    uint32_t*& triangle_list,
    uint2*& tile_ranges,
    int* n_contrib
)
{
    int grid_x = divRoundUp(W, BLOCK_X);
    int grid_y = divRoundUp(H, BLOCK_Y);
    int num_tiles = grid_x * grid_y;

    // ============================================================
    // Step 1: Preprocess triangles
    // ============================================================
    int* tiles_touched;
    float* depths;
    float2 *sv0, *sv1, *sv2;
    int4* tile_rects;

    cudaMalloc(&tiles_touched, num_triangles * sizeof(int));
    cudaMalloc(&depths, num_triangles * sizeof(float));
    cudaMalloc(&sv0, num_triangles * sizeof(float2));
    cudaMalloc(&sv1, num_triangles * sizeof(float2));
    cudaMalloc(&sv2, num_triangles * sizeof(float2));
    cudaMalloc(&tile_rects, num_triangles * sizeof(int4));

    preprocessTriangles(
        num_triangles, vertices, faces,
        viewmatrix, nullptr, intrinsics,
        W, H,
        tiles_touched, depths, radii,
        sv0, sv1, sv2, tile_rects
    );

    // ============================================================
    // Step 2: Compute prefix sum of tiles_touched → offsets
    // ============================================================
    int* offsets;
    cudaMalloc(&offsets, num_triangles * sizeof(int));

    void* d_temp_storage = nullptr;
    size_t temp_storage_bytes = 0;
    cub::DeviceScan::InclusiveSum(d_temp_storage, temp_storage_bytes,
                                   tiles_touched, offsets, num_triangles);
    cudaMalloc(&d_temp_storage, temp_storage_bytes);
    cub::DeviceScan::InclusiveSum(d_temp_storage, temp_storage_bytes,
                                   tiles_touched, offsets, num_triangles);
    cudaFree(d_temp_storage);

    // Get total number of tile-triangle pairs
    int num_rendered;
    cudaMemcpy(&num_rendered, offsets + num_triangles - 1, sizeof(int), cudaMemcpyDeviceToHost);

    if (num_rendered == 0) {
        // No visible triangles — fill with background
        // (handle this edge case)
        cudaFree(tiles_touched);
        cudaFree(depths);
        cudaFree(sv0); cudaFree(sv1); cudaFree(sv2);
        cudaFree(tile_rects);
        cudaFree(offsets);
        return 0;
    }

    // ============================================================
    // Step 3: Duplicate triangles into per-tile lists
    // ============================================================
    uint64_t* keys_unsorted;
    uint32_t* values_unsorted;
    cudaMalloc(&keys_unsorted, num_rendered * sizeof(uint64_t));
    cudaMalloc(&values_unsorted, num_rendered * sizeof(uint32_t));

    duplicateWithKeys(
        num_triangles, depths, offsets, tile_rects,
        keys_unsorted, values_unsorted, grid_x
    );

    // ============================================================
    // Step 4: Sort by (tile_id, depth) using CUB radix sort
    // ============================================================
    uint64_t* keys_sorted;
    uint32_t* values_sorted;
    cudaMalloc(&keys_sorted, num_rendered * sizeof(uint64_t));
    cudaMalloc(&values_sorted, num_rendered * sizeof(uint32_t));

    d_temp_storage = nullptr;
    temp_storage_bytes = 0;
    cub::DeviceRadixSort::SortPairs(d_temp_storage, temp_storage_bytes,
                                     keys_unsorted, keys_sorted,
                                     values_unsorted, values_sorted,
                                     num_rendered);
    cudaMalloc(&d_temp_storage, temp_storage_bytes);
    cub::DeviceRadixSort::SortPairs(d_temp_storage, temp_storage_bytes,
                                     keys_unsorted, keys_sorted,
                                     values_unsorted, values_sorted,
                                     num_rendered);
    cudaFree(d_temp_storage);

    // Store sorted list for backward pass
    triangle_list = values_sorted;

    // ============================================================
    // Step 5: Identify tile ranges in sorted list
    // ============================================================
    cudaMalloc(&tile_ranges, num_tiles * sizeof(uint2));
    cudaMemset(tile_ranges, 0, num_tiles * sizeof(uint2));

    int blocks = divRoundUp(num_rendered, 256);
    identifyTileRanges<<<blocks, 256>>>(num_rendered, keys_sorted, tile_ranges);

    // ============================================================
    // Step 6: Render
    // ============================================================
    renderTriangles(
        W, H,
        viewmatrix, inv_viewmatrix, intrinsics,
        vertices, faces, harmonics, opacities,
        d_sh, sigma,
        triangle_list, tile_ranges,
        bg_color,
        out_color, n_contrib
    );

    // Cleanup intermediate buffers (keep triangle_list and tile_ranges for backward)
    cudaFree(tiles_touched);
    cudaFree(depths);
    cudaFree(sv0); cudaFree(sv1); cudaFree(sv2);
    cudaFree(tile_rects);
    cudaFree(offsets);
    cudaFree(keys_unsorted);
    cudaFree(values_unsorted);
    cudaFree(keys_sorted);
    // values_sorted = triangle_list, kept for backward

    return num_rendered;
}


void TriangleRaysplat::backward(
    int num_vertices,
    int num_triangles,
    const float* vertices,
    const int* faces,
    const float* harmonics,
    const float* opacities,
    int d_sh,
    float sigma,
    const float* viewmatrix,
    const float* inv_viewmatrix,
    const float* intrinsics,
    const float* bg_color,
    int W, int H,
    const uint32_t* triangle_list,
    const uint2* tile_ranges,
    const float* out_color,
    const int* n_contrib,
    const float* dL_dout_color,
    float* dL_dvertices,
    float* dL_dharmonics,
    float* dL_dopacities
)
{
    // Zero output gradients
    cudaMemset(dL_dvertices, 0, num_vertices * 3 * sizeof(float));
    cudaMemset(dL_dharmonics, 0, num_vertices * 3 * d_sh * sizeof(float));
    cudaMemset(dL_dopacities, 0, num_vertices * sizeof(float));

    renderTrianglesBackward(
        W, H,
        viewmatrix, inv_viewmatrix, intrinsics,
        vertices, faces, harmonics, opacities,
        d_sh, sigma,
        triangle_list, tile_ranges,
        bg_color, out_color, n_contrib,
        dL_dout_color,
        dL_dvertices, dL_dharmonics, dL_dopacities
    );
}