#ifndef TRIANGLE_RAYSPLAT_IMPL_H
#define TRIANGLE_RAYSPLAT_IMPL_H

#include <cuda.h>
#include <cuda_runtime.h>

struct TriangleRaysplat {
    static int forward(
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
        float* out_color,
        int* radii,
        uint32_t*& triangle_list,
        uint2*& tile_ranges,
        int* n_contrib
    );

    static void backward(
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
    );
};

#endif
