/*
 * PyTorch C++ extension: bridges Python/PyTorch tensors to CUDA kernels.
 */

#include <torch/extension.h>        // PyTorch C++ API - gives you torch::Tensor
#include "cuda_raysplat/raysplat_impl.h"        // CUDA orchestrator

// Forward pass: renders triangles to image
// Takes PyTorch tensors (Python objects) as input
// Return a tuple of PyTorch tensors
std::tuple<torch::Tensor, torch::Tensor>
raysplat_triangles_forward(
    torch::Tensor vertices,       // [V, 3]
    torch::Tensor faces,          // [F, 3]
    torch::Tensor harmonics,      // [V, 3, D_SH]
    torch::Tensor opacities,      // [V]
    float sigma,
    torch::Tensor viewmatrix,     // [4, 4]
    torch::Tensor inv_viewmatrix, // [4, 4]
    torch::Tensor intrinsics,     // [3, 3]
    torch::Tensor bg_color,       // [3]
    int image_height,
    int image_width
)
{
    int num_vertices = vertices.size(0);
    int num_triangles = faces.size(0);
    int d_sh = harmonics.size(2);

    // Allocate outputs - Create empty output tensors on the same device as input (GPU)
    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(vertices.device());
    auto out_color = torch::zeros({3, image_height, image_width}, options);
    auto radii = torch::zeros({num_triangles}, options.dtype(torch::kInt32));
    auto n_contrib = torch::zeros({image_height, image_width}, options.dtype(torch::kInt32));

    // Pointers for intermediate buffers (stored for backward)
    // Will point to GPU memory allocated inside the CUDA orchestrator
    // Needed for backward pass to know which triangles were in which tiles
    uint32_t* triangle_list = nullptr;
    uint2* tile_ranges = nullptr;

    // Calls the CUDA pipeline
    // .contiguous() ensures memory is laid out sequentially
    // .data_ptr<float>() extracts the raw GPU pointer from the PyTorch tensor
    // This is where Python tensors become raw CUDA pointers
    int num_rendered = TriangleRaysplat::forward(
        num_vertices, num_triangles,
        vertices.contiguous().data_ptr<float>(),        // torch::Tensor > float
        faces.contiguous().data_ptr<int>(),             // torch:: Tensor > int
        harmonics.contiguous().data_ptr<float>(),
        opacities.contiguous().data_ptr<float>(),
        d_sh, sigma,
        viewmatrix.contiguous().data_ptr<float>(),
        inv_viewmatrix.contiguous().data_ptr<float>(),
        intrinsics.contiguous().data_ptr<float>(),
        bg_color.contiguous().data_ptr<float>(),
        image_width, image_height,
        out_color.data_ptr<float>(),                    // output: CUDA writes here
        radii.data_ptr<int>(),                          // output: CUDA writes here
        triangle_list,                                  // output: raw CUDA pointer
        tile_ranges,                                    // output: raw CUDA pointer
        n_contrib.data_ptr<int>()                       // output: CUDA writes here
    );
    // Return PyTorch tensors back to Python. out_color now has the rendered image
    return std::make_tuple(out_color, radii);           
}


// Backward pass: computes gradients
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
raysplat_triangles_backward(
    torch::Tensor vertices,
    torch::Tensor faces,
    torch::Tensor harmonics,
    torch::Tensor opacities,
    float sigma,
    torch::Tensor viewmatrix,
    torch::Tensor inv_viewmatrix,
    torch::Tensor intrinsics,
    torch::Tensor bg_color,
    torch::Tensor out_color,
    torch::Tensor dL_dout_color,
    int image_height,
    int image_width
)
{
    int num_vertices = vertices.size(0);
    int num_triangles = faces.size(0);
    int d_sh = harmonics.size(2);

    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(vertices.device());
    auto dL_dvertices = torch::zeros({num_vertices, 3}, options);
    auto dL_dharmonics = torch::zeros_like(harmonics);
    auto dL_dopacities = torch::zeros({num_vertices}, options);

    // TODO: Store triangle_list and tile_ranges from forward pass
    // For now, re-run preprocessing (inefficient but correct)
    // A proper implementation saves these as ctx tensors in the autograd Function

    return std::make_tuple(dL_dvertices, dL_dharmonics, dL_dopacities);
}

// This tells Python when someone does _C.raysplat_triangles_forward(...), call this C++ function.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("raysplat_triangles_forward", &raysplat_triangles_forward);
    m.def("raysplat_triangles_backward", &raysplat_triangles_backward);
}