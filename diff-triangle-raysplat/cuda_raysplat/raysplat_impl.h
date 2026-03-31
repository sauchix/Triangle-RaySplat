/*
 * The original code is under the following copyright:
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 * 
 * The modifications of the code are under the following copyright:
 * 
 * Triangle-RaySplat: Rasterizer Implementation Header
 *
 * State structs and forward/backward declarations following the
 * 3DGS / Triangle Splatting memory management pattern.
 */

#ifndef RAYSPLAT_IMPL_H
#define RAYSPLAT_IMPL_H
 
#include <vector>
#include <functional>
 
namespace TriangleRaysplat
{
	int forward(
		std::function<char* (size_t)> geometryBuffer,
		std::function<char* (size_t)> binningBuffer,
		std::function<char* (size_t)> imageBuffer,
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
		bool debug = false);
 
	void backward(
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
		const int* radii,
		char* geom_buffer,
		char* binning_buffer,
		char* img_buffer,
		const float* out_color,
		const float* dL_dout_color,
		float* dL_dvertices,
		float* dL_dharmonics,
		float* dL_dopacities,
		bool debug = false);
};
 
#endif