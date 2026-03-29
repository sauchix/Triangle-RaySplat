from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension
import os

setup(
    name="diff_triangle_raysplat",
    packages=["triangle_raysplat"],
    ext_modules=[
        CUDAExtension(
            name="diff_triangle_raysplat._C",
            sources=[
                "raysplat_triangles.cu",
                "cuda_raysplat/forward.cu",
                "cuda_raysplat/backward.cu",
                "cuda_raysplat/raysplat_impl.cu",
            ],
            extra_compile_args={
                "nvcc": [
                    "-O3",
                    "-std=c++17",
                    "--expt-relaxed-constexpr",
                ]
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
