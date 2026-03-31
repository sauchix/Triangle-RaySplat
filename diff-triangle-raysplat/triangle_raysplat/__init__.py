"""
Python interface for the CUDA triangle raysplat.

Usage:
    from triangle_raysplat import raysplat_triangles

    color, radii = raysplat_triangles(
        vertices=vertices,       # [V, 3]
        faces=faces,             # [F, 3]
        harmonics=harmonics,     # [V, 3, D_SH]
        opacities=opacities,     # [V]
        sigma=10000.0,
        viewmatrix=viewmatrix,   # [4, 4]
        inv_viewmatrix=inv_viewmatrix,  # [4, 4]
        intrinsics=intrinsics,   # [3, 3]
        bg_color=bg_color,       # [3]
        image_height=256,
        image_width=256,
    )
"""

import torch
from torch.autograd import Function


# _C is the complied CUDA binary. When we run pip install -e. the setup.py
# complies all the .cu files into a single shared library file called 
# _C.cpython-312-x86_64-linux-gnu.so This file lives inside triangle_raysplat/ folder
# Loads the compiled binary into Python. After this import, you can call the C++ function
# registered in raysplat_triangles.cu
try:
    from triangle_raysplat import _C       
except ImportError:
    print("WARNING: diff_triangle_raysplat CUDA extension not compiled.")
    print("Run: cd diff-triangle-raysplat && pip install -e .")
    _C = None


class _RaysplatTriangles(Function):
    @staticmethod
    def forward(ctx, vertices, faces, harmonics, opacities, sigma,
                viewmatrix, inv_viewmatrix, intrinsics, bg_color,
                image_height, image_width):

        color, radii = _C.raysplat_triangles_forward(
            vertices, faces, harmonics, opacities, sigma,
            viewmatrix, inv_viewmatrix, intrinsics, bg_color,
            image_height, image_width
        )

        # Save for backward
        ctx.save_for_backward(      # ctx short for context, a storage bag that carries data from forward to backward
            vertices, faces, harmonics, opacities,      # saving tensors
            viewmatrix, inv_viewmatrix, intrinsics, bg_color, color
        )
        ctx.sigma = sigma       # Save non-tensors
        ctx.image_height = image_height
        ctx.image_width = image_width

        # radii is the screen-space radius (in pixels) of each triangle's bounding box
        return color, radii

    @staticmethod
    def backward(ctx, dL_dcolor, dL_dradii):
        (vertices, faces, harmonics, opacities,
         viewmatrix, inv_viewmatrix, intrinsics, bg_color, color) = ctx.saved_tensors

        dL_dvertices, dL_dharmonics, dL_dopacities = _C.raysplat_triangles_backward(
            vertices, faces, harmonics, opacities, ctx.sigma,
            viewmatrix, inv_viewmatrix, intrinsics, bg_color,
            color, dL_dcolor.contiguous(),
            ctx.image_height, ctx.image_width
        )

        return (
            dL_dvertices,    # vertices
            None,            # faces (int, no gradient)
            dL_dharmonics,   # harmonics
            dL_dopacities,   # opacities
            None,            # sigma
            None,            # viewmatrix
            None,            # inv_viewmatrix
            None,            # intrinsics
            None,            # bg_color
            None,            # image_height
            None,            # image_width
        )


def raysplat_triangles(vertices, faces, harmonics, opacities, sigma,
                         viewmatrix, inv_viewmatrix, intrinsics, bg_color,
                         image_height, image_width):
    """Raysplat triangles using CUDA ray-triangle intersection + 3D window function.

    Args:
        vertices: [V, 3] float32, world-space vertex positions
        faces: [F, 3] int32, triangle face indices
        harmonics: [V, 3, D_SH] float32, per-vertex spherical harmonics
        opacities: [V] float32, per-vertex opacity
        sigma: float, window function sharpness
        viewmatrix: [4, 4] float32, world-to-camera
        inv_viewmatrix: [4, 4] float32, camera-to-world
        intrinsics: [3, 3] float32, camera intrinsics
        bg_color: [3] float32, background RGB
        image_height: int
        image_width: int

    Returns:
        color: [3, H, W] float32, rendered image
        radii: [F] int32, screen-space radius per triangle
    """
    return _RaysplatTriangles.apply(
        vertices, faces, harmonics, opacities, sigma,
        viewmatrix, inv_viewmatrix, intrinsics, bg_color,
        image_height, image_width
    )
