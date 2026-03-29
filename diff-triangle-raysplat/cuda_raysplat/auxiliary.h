#ifndef TRIANGLE_AUXILIARY_H
#define TRIANGLE_AUXILIARY_H

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>

#define CHECK_CUDA(A) \
    if (A != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(A)); \
        abort(); \
    }

#define BLOCK_X 16
#define BLOCK_Y 16

inline int divRoundUp(int a, int b) { return (a + b - 1) / b; }

#endif
