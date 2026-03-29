#ifndef TRIANGLE_FORWARD_H
#define TRIANGLE_FORWARD_H

#include <cuda.h>
#include <cuda_runtime.h>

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
);

void duplicateWithKeys(
    int num_triangles,
    const float* depths,
    const int* offsets,
    const int4* tile_rects,
    uint64_t* keys_unsorted,
    uint32_t* values_unsorted,
    int grid_x
);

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
);

#endif
