/*
 * Triangle-RaySplat: PyTorch C++ binding.
 *
 * Translates between PyTorch tensors and the CUDA orchestrator. The
 * forward function allocates three resizable scratch tensors and
 * passes them to the orchestrator via lambdas; those tensors are
 * returned to Python so the autograd Function can save them in ctx
 * for use by backward.
 *
 * The orchestrator's required<State>() pattern probes how many bytes
 * each State needs by passing a nullptr_t pointer through fromChunk;
 * the lambda then resizes the underlying torch::Tensor and returns
 * its raw data_ptr<char>().
 */

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <tuple>
#include <functional>
#include <cstring>

#include "cuda_raysplat/raysplat_impl.h"


// ============================================================
// Forward
// ============================================================
//
// Returns:
//   out_color       [3, H, W] float
//   final_T         [H, W]    float
//   n_contrib       [H, W]    int32
//   radii           [F]       int32
//   geom_buffer     [bytes]   uint8  (saved for backward)
//   binning_buffer  [bytes]   uint8  (saved for backward)
//   image_buffer    [bytes]   uint8  (saved for backward)
//   num_rendered             int    (saved for backward; we wrap it as
//                                    a 1-element tensor so it routes
//                                    through ctx.save_for_backward)
//
std::tuple<
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor, torch::Tensor,
    int>
raysplat_triangles_forward(
    torch::Tensor vertices,        // [V, 3]    float
    torch::Tensor faces,           // [F, 3]    int32
    torch::Tensor harmonics,       // [V, 3, D_SH] float
    torch::Tensor opacities,       // [V]       float
    torch::Tensor gammas,          // [V]       float — per-vertex γ (already activated)
    torch::Tensor viewmatrix,      // [4, 4]    float — row-major w2c
    torch::Tensor inv_viewmatrix,  // [4, 4]    float — row-major c2w
    torch::Tensor intrinsics,      // [3, 3]    float
    torch::Tensor bg_color,        // [3]       float
    int image_height,
    int image_width)
{
    const int num_vertices  = vertices.size(0);
    const int num_triangles = faces.size(0);
    const int d_sh          = harmonics.size(2);

    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(vertices.device());
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(vertices.device());
    auto opts_u8  = torch::TensorOptions().dtype(torch::kUInt8).device(vertices.device());

    // Per-pixel and per-triangle outputs
    auto out_color = torch::zeros({3, image_height, image_width}, opts_f32);
    auto final_T   = torch::zeros({image_height, image_width},    opts_f32);
    auto n_contrib = torch::zeros({image_height, image_width},    opts_i32);
    auto radii     = torch::zeros({num_triangles},                opts_i32);

    // Scratch buffers (resized inside the lambdas during the orchestrator
    // call). We start them at zero size so the lambda can grow them.
    auto geom_buffer    = torch::empty({0}, opts_u8);
    auto binning_buffer = torch::empty({0}, opts_u8);
    auto image_buffer   = torch::empty({0}, opts_u8);

    // Lambdas that resize the tensors and return raw char* pointers.
    // The orchestrator calls each lambda once with the size it needs.
    auto geomBufferFn = [&geom_buffer](size_t N) -> char* {
        geom_buffer.resize_({(int64_t)N});
        return reinterpret_cast<char*>(geom_buffer.data_ptr<uint8_t>());
    };
    auto binningBufferFn = [&binning_buffer](size_t N) -> char* {
        binning_buffer.resize_({(int64_t)N});
        return reinterpret_cast<char*>(binning_buffer.data_ptr<uint8_t>());
    };
    auto imageBufferFn = [&image_buffer](size_t N) -> char* {
        image_buffer.resize_({(int64_t)N});
        return reinterpret_cast<char*>(image_buffer.data_ptr<uint8_t>());
    };

    // Run the orchestrator.
    const int num_rendered = TriangleRaysplat::forward(
        geomBufferFn, binningBufferFn, imageBufferFn,
        num_vertices, num_triangles,
        vertices.contiguous().data_ptr<float>(),
        faces.contiguous().data_ptr<int>(),
        harmonics.contiguous().data_ptr<float>(),
        opacities.contiguous().data_ptr<float>(),
        gammas.contiguous().data_ptr<float>(),
        d_sh,
        viewmatrix.contiguous().data_ptr<float>(),
        inv_viewmatrix.contiguous().data_ptr<float>(),
        intrinsics.contiguous().data_ptr<float>(),
        bg_color.contiguous().data_ptr<float>(),
        image_width, image_height,
        out_color.data_ptr<float>(),
        final_T.data_ptr<float>(),
        n_contrib.data_ptr<int>(),
        radii.data_ptr<int>(),
        false  // debug
    );

    return std::make_tuple(
        out_color, final_T, n_contrib, radii,
        geom_buffer, binning_buffer, image_buffer,
        num_rendered
    );
}


// ============================================================
// Backward
// ============================================================
//
// Returns gradients in the same order as the forward inputs that have
// gradient. faces, viewmatrix, inv_viewmatrix, intrinsics, bg_color,
// image_height, image_width all have None gradient.
//
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
raysplat_triangles_backward(
    // Forward inputs (re-passed so we can recompute α/color in backward)
    torch::Tensor vertices,
    torch::Tensor faces,
    torch::Tensor harmonics,
    torch::Tensor opacities,
    torch::Tensor gammas,
    torch::Tensor viewmatrix,
    torch::Tensor inv_viewmatrix,
    torch::Tensor intrinsics,
    torch::Tensor bg_color,
    int image_height,
    int image_width,
    // Forward outputs needed for backward
    torch::Tensor out_color,
    torch::Tensor final_T,
    torch::Tensor n_contrib,
    int num_rendered,
    // Saved scratch buffers
    torch::Tensor geom_buffer,
    torch::Tensor binning_buffer,
    torch::Tensor image_buffer,
    // Upstream gradient
    torch::Tensor dL_dout_color)
{
    const int num_vertices  = vertices.size(0);
    const int num_triangles = faces.size(0);
    const int d_sh          = harmonics.size(2);

    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(vertices.device());

    // Allocate output gradient tensors (zero-initialized; the kernel
    // accumulates via atomicAdd).
    auto dL_dvertices  = torch::zeros({num_vertices, 3},        opts_f32);
    auto dL_dharmonics = torch::zeros_like(harmonics);
    auto dL_dopacities = torch::zeros({num_vertices},           opts_f32);
    auto dL_dgammas    = torch::zeros({num_vertices},           opts_f32);

    // num_rendered == 0 means forward had nothing to render; skip the
    // backward kernel entirely (gradients are all zero).
    if (num_rendered == 0) {
        return std::make_tuple(dL_dvertices, dL_dharmonics, dL_dopacities, dL_dgammas);
    }

    TriangleRaysplat::backward(
        num_vertices, num_triangles, num_rendered,
        vertices.contiguous().data_ptr<float>(),
        faces.contiguous().data_ptr<int>(),
        harmonics.contiguous().data_ptr<float>(),
        opacities.contiguous().data_ptr<float>(),
        gammas.contiguous().data_ptr<float>(),
        d_sh,
        viewmatrix.contiguous().data_ptr<float>(),
        inv_viewmatrix.contiguous().data_ptr<float>(),
        intrinsics.contiguous().data_ptr<float>(),
        bg_color.contiguous().data_ptr<float>(),
        image_width, image_height,
        reinterpret_cast<char*>(geom_buffer.data_ptr<uint8_t>()),
        reinterpret_cast<char*>(binning_buffer.data_ptr<uint8_t>()),
        reinterpret_cast<char*>(image_buffer.data_ptr<uint8_t>()),
        out_color.contiguous().data_ptr<float>(),
        final_T.contiguous().data_ptr<float>(),
        n_contrib.contiguous().data_ptr<int>(),
        dL_dout_color.contiguous().data_ptr<float>(),
        dL_dvertices.data_ptr<float>(),
        dL_dharmonics.data_ptr<float>(),
        dL_dopacities.data_ptr<float>(),
        dL_dgammas.data_ptr<float>(),
        false  // debug
    );

    return std::make_tuple(dL_dvertices, dL_dharmonics, dL_dopacities, dL_dgammas);
}


// ============================================================
// pybind11 module
// ============================================================
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("raysplat_triangles_forward",  &raysplat_triangles_forward,
          "Triangle-RaySplat forward (CUDA)");
    m.def("raysplat_triangles_backward", &raysplat_triangles_backward,
          "Triangle-RaySplat backward (CUDA)");
}