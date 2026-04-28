"""
Triangle-RaySplat: Python interface.

Provides a single autograd-compatible function `raysplat_triangles` that
takes per-vertex parameters (positions, opacities, γ, SH) and produces
a rendered image.

The autograd Function handles three things:
  1. Calls the CUDA forward, which allocates and populates three scratch
     buffers in addition to producing the rendered image.
  2. Saves the scratch buffers in ctx so backward can reconstruct the
     same triangle/tile mapping without re-running preprocessing.
  3. Routes the upstream image gradient through CUDA backward and returns
     gradients in the standard autograd order.

Usage:
    from triangle_raysplat import raysplat_triangles

    color, radii = raysplat_triangles(
        vertices=vertices,        # [V, 3]    float32, requires_grad
        faces=faces,              # [F, 3]    int32 (no grad)
        harmonics=harmonics,      # [V, 3, D] float32, requires_grad
        opacities=opacities,      # [V]       float32, requires_grad, in [0, 1]
        gammas=gammas,            # [V]       float32, requires_grad, > 0
        viewmatrix=view,          # [4, 4]    float32, row-major w2c
        inv_viewmatrix=inv_view,  # [4, 4]    float32, row-major c2w
        intrinsics=intr,          # [3, 3]    float32
        bg_color=bg,              # [3]       float32
        image_height=H,
        image_width=W,
    )
"""

import torch
from torch.autograd import Function


# Load the compiled CUDA extension. _C is produced by `pip install -e .`
# from setup.py, which builds raysplat_triangles.cu, forward.cu,
# backward.cu, and raysplat_impl.cu into a single shared library.
try:
    from triangle_raysplat import _C
except ImportError:
    print("WARNING: triangle_raysplat CUDA extension not compiled.")
    print("Run: cd diff-triangle-raysplat && pip install -e .")
    _C = None


class _RaysplatTriangles(Function):
    """Autograd Function for the differentiable triangle rasterizer.

    Forward inputs that receive gradients: vertices, harmonics, opacities,
    gammas. Everything else is non-differentiable (faces, view/projection
    matrices, intrinsics, background, image dimensions).
    """

    @staticmethod
    def forward(ctx,
                vertices, faces, harmonics, opacities, gammas,
                viewmatrix, inv_viewmatrix, intrinsics, bg_color,
                image_height, image_width):

        # CUDA forward returns:
        #   out_color, final_T, n_contrib, radii,
        #   geom_buffer, binning_buffer, image_buffer,
        #   num_rendered
        (out_color, final_T, n_contrib, radii,
         geom_buffer, binning_buffer, image_buffer,
         num_rendered) = _C.raysplat_triangles_forward(
            vertices, faces, harmonics, opacities, gammas,
            viewmatrix, inv_viewmatrix, intrinsics, bg_color,
            image_height, image_width
        )

        # Save the input tensors and forward-pass intermediates needed by
        # backward. Tensors saved via save_for_backward stay alive (and
        # have version-counter checks); ints/non-tensors go on ctx
        # directly.
        ctx.save_for_backward(
            vertices, faces, harmonics, opacities, gammas,
            viewmatrix, inv_viewmatrix, intrinsics, bg_color,
            out_color, final_T, n_contrib,
            geom_buffer, binning_buffer, image_buffer,
        )
        ctx.image_height = image_height
        ctx.image_width  = image_width
        ctx.num_rendered = num_rendered

        # Return only the user-facing outputs. radii is non-differentiable;
        # final_T and n_contrib are internal.
        return out_color, radii

    @staticmethod
    def backward(ctx, dL_dout_color, dL_dradii):
        # dL_dradii is ignored (radii is non-differentiable).
        del dL_dradii

        (vertices, faces, harmonics, opacities, gammas,
         viewmatrix, inv_viewmatrix, intrinsics, bg_color,
         out_color, final_T, n_contrib,
         geom_buffer, binning_buffer, image_buffer) = ctx.saved_tensors

        # CUDA backward returns gradients only for the four parameters
        # that have gradient: vertices, harmonics, opacities, gammas.
        (dL_dvertices, dL_dharmonics,
         dL_dopacities, dL_dgammas) = _C.raysplat_triangles_backward(
            vertices, faces, harmonics, opacities, gammas,
            viewmatrix, inv_viewmatrix, intrinsics, bg_color,
            ctx.image_height, ctx.image_width,
            out_color, final_T, n_contrib,
            ctx.num_rendered,
            geom_buffer, binning_buffer, image_buffer,
            dL_dout_color.contiguous(),
        )

        # Return gradients in the same order as forward inputs. None for
        # non-differentiable tensors and scalars.
        return (
            dL_dvertices,    # vertices
            None,            # faces
            dL_dharmonics,   # harmonics
            dL_dopacities,   # opacities
            dL_dgammas,      # gammas
            None,            # viewmatrix
            None,            # inv_viewmatrix
            None,            # intrinsics
            None,            # bg_color
            None,            # image_height
            None,            # image_width
        )


def raysplat_triangles(vertices, faces, harmonics, opacities, gammas,
                       viewmatrix, inv_viewmatrix, intrinsics, bg_color,
                       image_height, image_width):
    """Differentiable triangle rasterizer with bubble + 2DTS-style annealing.

    Each triangle's contribution to a pixel is:

        b      = 27 · λ₁ · λ₂ · λ₃                  (bubble interiority)
        window = exp(-½ · (1 - b)^(2γ_tri))         (2DTS-style falloff)
        α      = window · (λ₁·o₀ + λ₂·o₁ + λ₃·o₂) · min(o₀, o₁, o₂)

    where γ_tri is the mean of the three vertex γs. Front-to-back alpha
    blending follows the standard splat formulation.

    Args:
        vertices:       [V, 3]      float32, world-space, requires_grad.
        faces:          [F, 3]      int32, vertex indices.
        harmonics:      [V, 3, D]   float32, per-vertex SH (DC currently
                                    used; higher orders allocated but
                                    not gradient-pathed yet).
        opacities:      [V]         float32, in [0, 1], requires_grad.
        gammas:         [V]         float32, > 0, requires_grad. Already
                                    activated; the rasterizer takes γ
                                    as-is (no sigmoid/softplus inside).
        viewmatrix:     [4, 4]      float32, row-major world-to-camera.
        inv_viewmatrix: [4, 4]      float32, row-major camera-to-world.
        intrinsics:     [3, 3]      float32, row-major.
        bg_color:       [3]         float32.
        image_height:   int.
        image_width:    int.

    Returns:
        color: [3, H, W] float32 rendered image.
        radii: [F] int32 per-triangle screen-space radii (non-differentiable;
               useful for debug visualizations and culling stats).
    """
    return _RaysplatTriangles.apply(
        vertices, faces, harmonics, opacities, gammas,
        viewmatrix, inv_viewmatrix, intrinsics, bg_color,
        image_height, image_width,
    )
