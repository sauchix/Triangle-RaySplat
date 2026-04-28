/*
 * Triangle-RaySplat: Rasterizer Implementation.
 *
 * Orchestrates the full forward / backward pipeline. Owns the chunk
 * allocators, the two utility kernels (duplicateWithKeys,
 * identifyTileRanges), and the calls into forward.cu / backward.cu.
 *
 * Original Inria 3DGS rasterizer copyright applies to the structural
 * pattern (chunk allocation, radix-sort by (tile, depth) keys).
 */

#include "raysplat_impl.h"
#include "forward.h"
#include "backward.h"
#include "auxiliary.h"

#include <cstdio>
#include <cstring>
#include <algorithm>

#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include <cub/cub.cuh>
#include <cub/device/device_radix_sort.cuh>

#include <cooperative_groups.h>
namespace cg = cooperative_groups;


// ============================================================
// State chunk allocators
// ============================================================
//
// Each State::fromChunk runs through the same `obtain` calls in two
// passes: once with chunk = nullptr (to size the buffer) and once with
// the real chunk pointer (to populate the State struct).
//

TriangleRaysplat::GeometryState
TriangleRaysplat::GeometryState::fromChunk(char*& chunk, std::size_t P)
{
    GeometryState g;
    obtain(chunk, g.depths,         P, 128);
    obtain(chunk, g.internal_radii, P, 128);
    obtain(chunk, g.tiles_touched,  P, 128);

    // Ask CUB how much workspace InclusiveSum needs for this P
    cub::DeviceScan::InclusiveSum(nullptr, g.scan_size,
                                  g.tiles_touched, g.tiles_touched, (int)P);

    obtain(chunk, g.scanning_space, g.scan_size, 128);
    obtain(chunk, g.point_offsets,  P, 128);
    obtain(chunk, g.screen_v0,      P, 128);
    obtain(chunk, g.screen_v1,      P, 128);
    obtain(chunk, g.screen_v2,      P, 128);
    obtain(chunk, g.tile_rects,     P, 128);
    obtain(chunk, g.tri_gamma,      P, 128);
    obtain(chunk, g.tri_gate,       P, 128);
    return g;
}


TriangleRaysplat::BinningState
TriangleRaysplat::BinningState::fromChunk(char*& chunk, std::size_t P)
{
    BinningState b;
    obtain(chunk, b.point_list,              P, 128);
    obtain(chunk, b.point_list_unsorted,     P, 128);
    obtain(chunk, b.point_list_keys,         P, 128);
    obtain(chunk, b.point_list_keys_unsorted, P, 128);

    cub::DeviceRadixSort::SortPairs(
        nullptr, b.sorting_size,
        b.point_list_keys_unsorted, b.point_list_keys,
        b.point_list_unsorted,      b.point_list,
        (int)P);

    obtain(chunk, b.list_sorting_space, b.sorting_size, 128);
    return b;
}


TriangleRaysplat::ImageState
TriangleRaysplat::ImageState::fromChunk(char*& chunk,
                                        std::size_t N,
                                        std::size_t num_tiles)
{
    ImageState img;
    obtain(chunk, img.ranges,    num_tiles, 128);
    obtain(chunk, img.n_contrib, N,         128);
    obtain(chunk, img.final_T,   N,         128);
    return img;
}


// ============================================================
// Helpers
// ============================================================

// Highest-bit-set helper used to set the radix-sort `end_bit` parameter.
// Lets CUB skip the high bits that contain no tile-id information.
static uint32_t getHigherMsb(uint32_t n)
{
    uint32_t msb = sizeof(n) * 4;
    uint32_t step = msb;
    while (step > 1) {
        step /= 2;
        if (n >> msb) msb += step;
        else          msb -= step;
    }
    if (n >> msb) msb++;
    return msb;
}


// ============================================================
// Utility kernels
// ============================================================
//
// `duplicateWithKeys`: for every (triangle, tile) pair, write a
//   (tile_id << 32 | depth_bits) key and the triangle index.
// One thread per triangle; emits zero or more pairs depending on tile
// coverage.
//
__global__ void duplicateWithKeysCUDA(
    int P,
    const float*    __restrict__ depths,
    const uint32_t* __restrict__ offsets,
    const int4*     __restrict__ tile_rects,
    const int*      __restrict__ radii,
    uint64_t*       __restrict__ keys_unsorted,
    uint32_t*       __restrict__ values_unsorted,
    int grid_x)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P) return;
    if (radii[idx] <= 0) return;

    // Where in the unsorted arrays does this triangle's data go?
    uint32_t off = (idx == 0) ? 0 : offsets[idx - 1];

    const int4 rect = tile_rects[idx];   // (min_x, min_y, max_x, max_y)
    const int min_x = rect.x;
    const int min_y = rect.y;
    const int max_x = rect.z;
    const int max_y = rect.w;

    // Re-interpret the depth float as bits so it sorts correctly with the
    // tile id in the high half of the key. Negative depths would break
    // the bit ordering, but we cull these in preprocess.
    const uint32_t depth_bits = *((const uint32_t*)&depths[idx]);

    for (int y = min_y; y < max_y; y++) {
        for (int x = min_x; x < max_x; x++) {
            uint64_t key = (uint64_t)(y * grid_x + x);
            key <<= 32;
            key |= depth_bits;
            keys_unsorted[off]   = key;
            values_unsorted[off] = (uint32_t)idx;
            off++;
        }
    }
}


// `identifyTileRanges`: walk the sorted key array and write per-tile
// [start, end) ranges into the ImageState ranges buffer. One thread per
// entry of the sorted list.
__global__ void identifyTileRangesCUDA(
    int L,
    const uint64_t* __restrict__ point_list_keys,
    uint2*          __restrict__ ranges)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L) return;

    const uint64_t key = point_list_keys[idx];
    const uint32_t curr_tile = (uint32_t)(key >> 32);

    if (idx == 0) {
        ranges[curr_tile].x = 0;
    } else {
        const uint32_t prev_tile = (uint32_t)(point_list_keys[idx - 1] >> 32);
        if (curr_tile != prev_tile) {
            ranges[prev_tile].y = idx;
            ranges[curr_tile].x = idx;
        }
    }
    if (idx == L - 1) {
        ranges[curr_tile].y = L;
    }
}


// ============================================================
// Forward orchestrator
// ============================================================

int TriangleRaysplat::forward(
    std::function<char*(std::size_t)> geometryBuffer,
    std::function<char*(std::size_t)> binningBuffer,
    std::function<char*(std::size_t)> imageBuffer,
    int num_vertices,
    int num_triangles,
    const float* vertices,
    const int*   faces,
    const float* harmonics,
    const float* opacities,
    const float* gammas,
    int   d_sh,
    const float* viewmatrix,
    const float* inv_viewmatrix,
    const float* intrinsics,
    const float* bg_color,
    int W, int H,
    float* out_color,
    float* final_T,
    int*   n_contrib,
    int*   radii,
    bool   debug)
{
    const dim3 tile_grid(divRoundUp(W, BLOCK_X), divRoundUp(H, BLOCK_Y), 1);
    const int  num_tiles = tile_grid.x * tile_grid.y;
    const int  num_pixels = W * H;

    // ---- GeometryState
    const std::size_t geom_chunk_size = required<GeometryState>(num_triangles);
    char* geom_chunkptr = geometryBuffer(geom_chunk_size);
    GeometryState geom = GeometryState::fromChunk(geom_chunkptr, num_triangles);

    if (radii == nullptr) {
        radii = geom.internal_radii;
    }

    // ---- ImageState (asymmetric: per-pixel + per-tile fields)
    // ImageState::fromChunk takes two sizes so we can't use the
    // generic `required<T>(P)`; inline the size-probe pass instead.
    std::size_t img_chunk_size;
    {
        char* size_probe = nullptr;
        ImageState::fromChunk(size_probe, num_pixels, num_tiles);
        img_chunk_size = (std::size_t)size_probe + 128;  // alignment slack
    }
    char* img_chunkptr = imageBuffer(img_chunk_size);
    ImageState img = ImageState::fromChunk(img_chunkptr, num_pixels, num_tiles);

    // Zero the per-tile ranges (untouched tiles must read as [0, 0))
    cudaMemset(img.ranges, 0, num_tiles * sizeof(uint2));

    // ============================================================
    // 1. Preprocess: project, compute γ/gate, compute tile coverage
    // ============================================================
    preprocessTriangles(
        num_triangles, vertices, faces, opacities, gammas,
        viewmatrix, intrinsics, W, H,
        geom.tiles_touched,
        geom.depths, radii,
        geom.screen_v0, geom.screen_v1, geom.screen_v2,
        geom.tile_rects,
        geom.tri_gamma, geom.tri_gate
    );
    if (debug) cudaDeviceSynchronize();

    // ============================================================
    // 2. Prefix-sum tile counts -> per-triangle offsets
    // ============================================================
    cub::DeviceScan::InclusiveSum(
        geom.scanning_space, geom.scan_size,
        geom.tiles_touched, geom.point_offsets,
        num_triangles);
    if (debug) cudaDeviceSynchronize();

    // Copy the last point_offset back to the host to learn the total
    // number of (tile, triangle) instances we need to sort.
    int num_rendered = 0;
    cudaMemcpy(&num_rendered,
               geom.point_offsets + num_triangles - 1,
               sizeof(int), cudaMemcpyDeviceToHost);

    if (num_rendered == 0) {
        // Nothing to render — clear the output to background and bail.
        // (We could memset out_color to bg_color but that's per-channel;
        // simpler to zero T and then it's the caller's job.)
        cudaMemset(out_color, 0, sizeof(float) * 3 * num_pixels);
        cudaMemset(final_T, 0, sizeof(float) * num_pixels);
        cudaMemset(n_contrib, 0, sizeof(int) * num_pixels);
        return 0;
    }

    // ============================================================
    // 3. BinningState (now we know num_rendered)
    // ============================================================
    const std::size_t binning_chunk_size = required<BinningState>(num_rendered);
    char* binning_chunkptr = binningBuffer(binning_chunk_size);
    BinningState bin = BinningState::fromChunk(binning_chunkptr, num_rendered);

    // ============================================================
    // 4. Duplicate triangle indices once per tile they cover
    // ============================================================
    duplicateWithKeysCUDA<<<divRoundUp(num_triangles, 256), 256>>>(
        num_triangles,
        geom.depths,
        geom.point_offsets,
        geom.tile_rects,
        radii,
        bin.point_list_keys_unsorted,
        bin.point_list_unsorted,
        tile_grid.x);
    if (debug) cudaDeviceSynchronize();

    // ============================================================
    // 5. Radix sort by (tile_id, depth) — high bits = tile, low = depth
    // ============================================================
    const int sort_end_bit = 32 + (int)getHigherMsb((uint32_t)num_tiles);
    cub::DeviceRadixSort::SortPairs(
        bin.list_sorting_space, bin.sorting_size,
        bin.point_list_keys_unsorted, bin.point_list_keys,
        bin.point_list_unsorted,      bin.point_list,
        num_rendered, 0, sort_end_bit);
    if (debug) cudaDeviceSynchronize();

    // ============================================================
    // 6. Identify per-tile [start, end) in the sorted list
    // ============================================================
    identifyTileRangesCUDA<<<divRoundUp(num_rendered, 256), 256>>>(
        num_rendered,
        bin.point_list_keys,
        img.ranges);
    if (debug) cudaDeviceSynchronize();

    // ============================================================
    // 7. Render
    // ============================================================
    renderTriangles(
        W, H,
        viewmatrix, inv_viewmatrix, intrinsics,
        vertices, faces, harmonics, opacities,
        geom.tri_gamma, geom.tri_gate,
        d_sh,
        bin.point_list,
        img.ranges,
        bg_color,
        out_color, final_T, n_contrib
    );
    if (debug) cudaDeviceSynchronize();

    return num_rendered;
}


// ============================================================
// Backward orchestrator
// ============================================================
//
// The autograd Function passes back the saved scratch buffers from the
// forward pass. We reconstruct the State structs with `fromChunk` (this
// just refills the pointers; nothing is reallocated) and then call the
// backward render kernel.
//
// The caller is expected to have zero-initialised dL_d* output buffers.
//
void TriangleRaysplat::backward(
    int num_vertices,
    int num_triangles,
    int num_rendered,
    const float* vertices,
    const int*   faces,
    const float* harmonics,
    const float* opacities,
    const float* gammas,
    int   d_sh,
    const float* viewmatrix,
    const float* inv_viewmatrix,
    const float* intrinsics,
    const float* bg_color,
    int W, int H,
    char* geom_buffer,
    char* binning_buffer,
    char* img_buffer,
    const float* out_color,
    const float* final_T,
    const int*   n_contrib,
    const float* dL_dout_color,
    float* dL_dvertices,
    float* dL_dharmonics,
    float* dL_dopacities,
    float* dL_dgammas,
    bool   debug)
{
    const dim3 tile_grid(divRoundUp(W, BLOCK_X), divRoundUp(H, BLOCK_Y), 1);
    const int  num_tiles = tile_grid.x * tile_grid.y;
    const int  num_pixels = W * H;

    // Reconstruct State views over the saved scratch buffers
    GeometryState geom = GeometryState::fromChunk(geom_buffer,    num_triangles);
    BinningState  bin  = BinningState ::fromChunk(binning_buffer, num_rendered);
    ImageState    img  = ImageState   ::fromChunk(img_buffer,     num_pixels, num_tiles);

    renderTrianglesBackward(
        W, H,
        viewmatrix, inv_viewmatrix, intrinsics,
        vertices, faces, harmonics, opacities,
        geom.tri_gamma, geom.tri_gate,
        d_sh,
        bin.point_list,
        img.ranges,
        bg_color,
        out_color, final_T, n_contrib,
        dL_dout_color,
        dL_dvertices, dL_dharmonics, dL_dopacities, dL_dgammas
    );
    if (debug) cudaDeviceSynchronize();
}
