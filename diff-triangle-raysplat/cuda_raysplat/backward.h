#ifndef TRIANGLE_BACKWARD_H
#define TRIANGLE_BACKWARD_H

#include <cuda.h>
#include <cuda_runtime.h>

void renderTrianglesBackward(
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
    const float* out_color,
    const int* n_contrib,
    const float* dL_dout_color,
    float* dL_dvertices,
    float* dL_dharmonics,
    float* dL_dopacities
);

#endif
