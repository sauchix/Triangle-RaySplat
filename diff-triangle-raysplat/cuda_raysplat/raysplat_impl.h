/*
 * Triangle-RaySplat: Rasterizer Implementation Header.
 *
 * Defines the GeometryState / BinningState / ImageState scratch buffers
 * (allocated via the chunk-allocator pattern from 3DGS) and declares the
 * forward / backward orchestrator entry points.
 *
 * The orchestrator does the full pipeline:
 *   preprocess -> prefix-sum -> duplicate-with-keys -> radix-sort
 *   -> identify-tile-ranges -> render
 *
 * For backward, the same scratch buffers are passed in (the autograd
 * Function saves them as ctx tensors during forward) so we can replay
 * the exact same triangle/tile mapping and walk the same hits in the
 * same order.
 *
 * Original Inria 3DGS rasterizer copyright applies to the structural
 * pattern (chunk allocator, tile sort).
 */
#ifndef RAYSPLAT_IMPL_H
#define RAYSPLAT_IMPL_H

#include <cuda.h>
#include <cuda_runtime.h>
#include <vector>
#include <functional>
#include <cstdint>

#include "auxiliary.h"

namespace TriangleRaysplat
{

// ============================================================
// Per-triangle scratch state (size P = num_triangles)
// ============================================================
struct GeometryState
{
    // Sort key (mean camera-space z)
    float* depths;

    // Fallback radius (bounding-box half-extent in pixels)
    int* internal_radii;

    // Input to prefix-sum: how many tiles each triangle covers
    uint32_t* tiles_touched;

    // Prefix-sum output: cumulative tile counts (used by duplicateWithKeys
    // as the write offset into the unsorted key/value arrays)
    uint32_t* point_offsets;

    // CUB temporary workspace for InclusiveSum
    char*  scanning_space;
    size_t scan_size;

    // Projected vertex positions (kept for future tighter culling)
    float2* screen_v0;
    float2* screen_v1;
    float2* screen_v2;

    // Tile-space bounding rect: (min_x, min_y, max_x, max_y)
    int4* tile_rects;

    // Per-triangle γ = mean of vertex γs
    float* tri_gamma;

    // Per-triangle gate = min of vertex opacities
    float* tri_gate;

    // Two-pass chunk allocator entry point. Pass nullptr to compute size,
    // then again with a real chunk pointer to populate.
    static GeometryState fromChunk(char*& chunk, std::size_t P);
};


// ============================================================
// Per-instance binning state (size P = num_rendered, the total
// number of (tile, triangle) pairs)
// ============================================================
struct BinningState
{
    // Sorted output: triangle indices grouped by tile, then by depth
    uint32_t* point_list;

    // Unsorted input to the radix sort
    uint32_t* point_list_unsorted;

    // Sort keys: high 32 bits = tile id, low 32 bits = depth bits
    uint64_t* point_list_keys;
    uint64_t* point_list_keys_unsorted;

    // CUB workspace for SortPairs
    char*  list_sorting_space;
    size_t sorting_size;

    static BinningState fromChunk(char*& chunk, std::size_t P);
};


// ============================================================
// Per-pixel + per-tile image state
// ============================================================
//
// Note the asymmetric sizing: `ranges` is per-tile (one uint2 per tile)
// while `n_contrib` and `final_T` are per-pixel. We allocate them in the
// same chunk but pass two sizes to fromChunk.
//
struct ImageState
{
    // Per-tile [num_tiles]: [start, end) into the sorted triangle list
    uint2* ranges;

    // Per-pixel [N = H*W]: offset of last contributor in the sorted list
    int* n_contrib;

    // Per-pixel [N = H*W]: final transmittance, saved for backward chain rule
    float* final_T;

    static ImageState fromChunk(char*& chunk, std::size_t N, std::size_t num_tiles);
};


// ============================================================
// Orchestrator entry points
// ============================================================
//
// Forward returns num_rendered (total tile-triangle pairs). The caller
// must keep the three buffer-allocation lambdas alive until backward is
// done (in practice this means stashing the underlying torch tensors as
// ctx-saved tensors in the autograd Function).
//
int forward(
    std::function<char*(std::size_t)> geometryBuffer,
    std::function<char*(std::size_t)> binningBuffer,
    std::function<char*(std::size_t)> imageBuffer,
    int num_vertices,
    int num_triangles,
    const float* vertices,
    const int*   faces,
    const float* harmonics,
    const float* opacities,
    const float* gammas,                // [V] per-vertex γ
    int   d_sh,
    const float* viewmatrix,
    const float* inv_viewmatrix,
    const float* intrinsics,
    const float* bg_color,
    int W, int H,
    float* out_color,                   // [3, H, W]
    float* final_T,                     // [H, W]
    int*   n_contrib,                   // [H, W]
    int*   radii,                       // [F] (optional, may be nullptr)
    bool   debug = false
);


void backward(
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
    char* geom_buffer,                  // saved scratch from forward
    char* binning_buffer,
    char* img_buffer,
    const float* out_color,
    const float* final_T,
    const int*   n_contrib,
    const float* dL_dout_color,         // upstream gradient
    // Output gradient buffers (zeroed by caller)
    float* dL_dvertices,                // [V, 3]
    float* dL_dharmonics,               // [V, 3, D_SH]
    float* dL_dopacities,               // [V]
    float* dL_dgammas,                  // [V]
    bool   debug = false
);

} // namespace TriangleRaysplat

#endif
