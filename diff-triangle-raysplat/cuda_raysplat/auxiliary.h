#ifndef TRIANGLE_AUXILIARY_H
#define TRIANGLE_AUXILIARY_H

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>

// ============================================================
// Error checking
// ============================================================
//
// CHECK_CUDA wraps a CUDA call. We keep the 3DGS-style two-form macro
// where you can either pass an expression (the kernel launch) or pass
// nothing and it just checks the last error. The optional `debug` flag
// triggers a synchronous check.
//
#define CHECK_CUDA(A, debug) \
    A; if(debug) { \
        auto err = cudaDeviceSynchronize(); \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            abort(); \
        } \
    } else { \
        auto err = cudaGetLastError(); \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            abort(); \
        } \
    }


// ============================================================
// Tile size
// ============================================================
//
// 16x16 tiles match 3DGS / 2DGS / Triangle Splatting. BLOCK_SIZE = 256 fits
// on every GPU we care about and gives full warps (8 of them per block).
//
#define BLOCK_X 16
#define BLOCK_Y 16


// ============================================================
// Misc
// ============================================================
inline int divRoundUp(int a, int b) { return (a + b - 1) / b; }


// ============================================================
// Chunk allocator helpers (3DGS pattern)
// ============================================================
//
// We allocate one big char* buffer per call and "obtain" sub-buffers from it
// with proper alignment. This avoids dozens of separate cudaMalloc calls and
// lets the autograd Function save the underlying torch tensor as a single
// piece of context. The two-pass pattern is:
//
//   1. Call <State>::fromChunk(nullptr_chunk, P) to learn how big P needs
//      to be (sizes accumulate via the `obtain` calls).
//   2. Allocate that many bytes.
//   3. Call <State>::fromChunk(real_chunk, P) again, now with a real pointer,
//      to populate the State struct's fields with sub-buffer pointers.
//
// `obtain` advances the chunk pointer by enough to satisfy the requested
// size and the alignment, returning a pointer of type T*.
//
template <typename T>
static void obtain(char*& chunk, T*& ptr, std::size_t count, std::size_t alignment)
{
    std::size_t offset = (reinterpret_cast<std::uintptr_t>(chunk) - 1 + alignment) & ~(alignment - 1);
    ptr = reinterpret_cast<T*>(offset);
    chunk = reinterpret_cast<char*>(ptr + count);
}

// `required` runs `fromChunk` against a fake (size_t-counter) pointer to find
// out how many bytes the state would consume for `P` items, plus a small
// padding buffer for alignment slack.
template <typename T>
std::size_t required(std::size_t P)
{
    char* size_ptr = nullptr;
    T::fromChunk(size_ptr, P);
    return reinterpret_cast<std::size_t>(size_ptr) + 128;  // alignment slack
}


#endif
