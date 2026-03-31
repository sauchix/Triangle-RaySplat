/*
 * The original code is under the following copyright:
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 * 
 * Triangle-RaySplat: Rasterizer Implementation
 * 
 * Orchestrates preprocess → sort → render pipeline.
 * Shared tile infrastructure (getHigherMsb, duplicateWithKeys, 
 * identifyTileRanges) and memory management pattern from 
 * 3DGS / Triangle Splatting.
 *
 * The modifications of the code are under the following copyright:
 *
 */

#include "raysplat_impl.h"
#include "forward.h"
#include "backward.h"
#include "auxiliary.h"

#include <iostream>
#include <algorithm>
#include <cuda.h>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <cub/cub.cuh>
#include <cub/device/device_radix_sort.cuh>

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;


// ============================================================
// Shared infrastructure from 3DGS / Triangle Splatting
// ============================================================

// Helper function to find the next-highest bit of the MSB
// on the CPU.
// A CPU function that finds how many bits you need to represent the number n.
// Does a binary search for the position of the highest set bit.
// Used to optimise the radix sort
uint32_t getHigherMsb(uint32_t n)
{
	uint32_t msb = sizeof(n) * 4;
	uint32_t step = msb;
	while (step > 1)
	{
		step /= 2;
		if (n >> msb)
			msb += step;
		else
			msb -= step;
	}
	if (n >> msb)
		msb++;
	return msb;
}

// Generates one key/value pair for all triangle / tile overlaps.
// Run once per triangle (1:N mapping).
__global__ void duplicateWithKeys(
	int P,
	const float* depths,
	const uint32_t* offsets,
	uint2* rect_min,
	uint2* rect_max,
	uint64_t* triangle_keys_unsorted,
	uint32_t* triangle_values_unsorted,
	int* radii,
	dim3 grid)
{
	auto idx = cg::this_grid().thread_rank();		// global thread ID = triangle index, each thread handles one triangle
	if (idx >= P)
		return;

	// Generate no key/value pair for invisible triangles
	if (radii[idx] > 0)
	{
		uint32_t off = (idx == 0) ? 0 : offsets[idx - 1];
		uint2 rect_min_val = rect_min[idx];
		uint2 rect_max_val = rect_max[idx];

		// For each tile that the bounding rect overlaps, emit a 
		// key/value pair. The key is |  tile ID  |      depth      |,
		// and the value is the ID of the triangle. Sorting the values 
		// with this key yields triangle IDs in a list, such that they
		// are first sorted by tile and then by depth.
		for (uint32_t y = rect_min_val.y; y < rect_max_val.y; y++)
		{
			for (uint32_t x = rect_min_val.x; x < rect_max_val.x; x++)
			{
				uint64_t key = y * grid.x + x;
				key <<= 32;
				key |= *((uint32_t*)&depths[idx]);
				triangle_keys_unsorted[off] = key;
				triangle_values_unsorted[off] = idx;
				off++;
			}
		}
	}
}

// Check keys to see if it is at the start/end of one tile's range in 
// the full sorted list. If yes, write start/end of this tile. 
// Run once per instanced (duplicated) triangle ID.
__global__ void identifyTileRanges(int L, uint64_t* point_list_keys, uint2* ranges)
{
	auto idx = cg::this_grid().thread_rank();		// One thread per entry in the sorted list
	if (idx >= L)
		return;

	// Read tile ID from key. Update start/end of tile range if at limit.
	uint64_t key = point_list_keys[idx];
	uint32_t currtile = key >> 32;
	if (idx == 0)
		ranges[currtile].x = 0;
	else
	{
		uint32_t prevtile = point_list_keys[idx - 1] >> 32;
		if (currtile != prevtile)
		{
			ranges[prevtile].y = idx;
			ranges[currtile].x = idx;
		}
	}
	if (idx == L - 1)
		ranges[currtile].y = L;
}


// ============================================================
// State chunk allocation — same pattern as 3DGS
// ============================================================

// Device scan passes nullptr as the temp storage makes CUB report how much temp storage it needs
// The size is stored in geom.scan_size, obtain allocates that much space in the chunk for scanning_space
// Prefix sum's workspace is pre-allocated in the same chunk as everything else
// Geometry state stores: per-triangle depths, radii, tiles_touched counts, prefix sum results(point_offsets),
// projected screen vertices, and tile bounding rectangles.
TriangleRaysplat::GeometryState TriangleRaysplat::GeometryState::fromChunk(char*& chunk, size_t P)
{
	GeometryState geom;
	obtain(chunk, geom.depths, P, 128);
	obtain(chunk, geom.internal_radii, P, 128);
	obtain(chunk, geom.tiles_touched, P, 128);
	cub::DeviceScan::InclusiveSum(nullptr, geom.scan_size, geom.tiles_touched, geom.tiles_touched, P);
	obtain(chunk, geom.scanning_space, geom.scan_size, 128);
	obtain(chunk, geom.point_offsets, P, 128);
	obtain(chunk, geom.screen_v0, P, 128);
	obtain(chunk, geom.screen_v1, P, 128);
	obtain(chunk, geom.screen_v2, P, 128);
	obtain(chunk, geom.rect_min, P, 128);
	obtain(chunk, geom.rect_max, P, 128);
	return geom;
}

// Same pattern, but for the sorted/unsorted key-value lists. P is num_rendered (total tile-triangle pairs)
// It allocates the unsorted and sorted arrays for both keys and values, plus the workspace CUB needs for 
// radix sort
TriangleRaysplat::BinningState TriangleRaysplat::BinningState::fromChunk(char*& chunk, size_t P)
{
	BinningState binning;
	obtain(chunk, binning.point_list, P, 128);
	obtain(chunk, binning.point_list_unsorted, P, 128);
	obtain(chunk, binning.point_list_keys, P, 128);
	obtain(chunk, binning.point_list_keys_unsorted, P, 128);
	cub::DeviceRadixSort::SortPairs(
		nullptr, binning.sorting_size,
		binning.point_list_keys_unsorted, binning.point_list_keys,
		binning.point_list_unsorted, binning.point_list, P);
	obtain(chunk, binning.list_sorting_space, binning.sorting_size, 128);
	return binning;
}

// Per pixel data, N is H*W. It stores ranges (tile start/end indices) - one uint2 per tile
// n_contrib is the last sorted list offset per pixel, used by backward pass to know where
// each pixel stopped blending.
TriangleRaysplat::ImageState TriangleRaysplat::ImageState::fromChunk(char*& chunk, size_t N)
{
	ImageState img;
	obtain(chunk, img.ranges, N, 128);
	obtain(chunk, img.n_contrib, N, 128);
	return img;
}


// ============================================================
// Forward rendering procedure for differentiable rasterization
// of triangles via ray-triangle intersection.
// ============================================================

int TriangleRaysplat::forward(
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
	bool debug)
{
	// Computes how many 16x16 tiles cover the image
	dim3 tile_grid((W + BLOCK_X - 1) / BLOCK_X, (H + BLOCK_Y - 1) / BLOCK_Y, 1);
	dim3 block(BLOCK_X, BLOCK_Y, 1);
	int num_tiles = tile_grid.x * tile_grid.y;		// Total number of tiles, use later for tile_ranges and getHigherMsb for radix sort

	// Dynamically resize geometry auxiliary buffers
	size_t chunk_size = required<GeometryState>(num_triangles);	//calculates how many bytes needed to store all geometry fields for num_triangles
	char* chunkptr = geometryBuffer(chunk_size);
	GeometryState geomState = GeometryState::fromChunk(chunkptr, num_triangles);

	if (radii == nullptr)
	{
		radii = geomState.internal_radii;
	}

	// Dynamically resize image-based auxiliary buffers
	size_t img_chunk_size = required<ImageState>(W * H);	// for per-pixel data, each needding a uint2 range entry and an int n_contrib entry
	char* img_chunkptr = imageBuffer(img_chunk_size);
	ImageState imgState = ImageState::fromChunk(img_chunkptr, W * H);

	// ============================================================
	// Step 1: Run preprocessing per-triangle (transformation,
	// bounding, tile coverage)
	// ============================================================
	// Calls preprocessTriangles kernel in forward.cu. One thread per triangles - 
	// transform vertices to camera space, projects to screen, computes bounding box,
	// determines tile coverage
	CHECK_CUDA(preprocessTriangles(
		num_triangles, vertices, faces,
		viewmatrix, nullptr, intrinsics,
		W, H,
		geomState.tiles_touched,
		geomState.depths,
		radii,
		geomState.screen_v0,
		geomState.screen_v1,
		geomState.screen_v2,
		geomState.rect_min,
		geomState.rect_max
	), debug)

	// ============================================================
	// Step 2: Compute prefix sum over full list of touched tile
	// counts by triangles
	// E.g., [2, 3, 0, 2, 1] -> [2, 5, 5, 7, 8]
	// ============================================================
	// Converts per-triangle tile counts into global write offsets for the duplication step
	CHECK_CUDA(cub::DeviceScan::InclusiveSum(
		geomState.scanning_space, geomState.scan_size,
		geomState.tiles_touched, geomState.point_offsets,
		num_triangles), debug)

	// Retrieve total number of triangle instances to launch and
	// resize aux buffers
	int num_rendered;
	CHECK_CUDA(cudaMemcpy(&num_rendered,
		geomState.point_offsets + num_triangles - 1,
		sizeof(int), cudaMemcpyDeviceToHost), debug);

	if (num_rendered == 0)
		return 0;

	// ============================================================
	// Step 3: For each instance to be rendered, produce adequate
	// [ tile | depth ] key and corresponding duplicated triangle
	// indices to be sorted
	// ============================================================
	// Calls duplicateWithKeys to create the unsorted key-value pairs
	size_t binning_chunk_size = required<BinningState>(num_rendered);
	char* binning_chunkptr = binningBuffer(binning_chunk_size);
	BinningState binningState = BinningState::fromChunk(binning_chunkptr, num_rendered);

	duplicateWithKeys<<<(num_triangles + 255) / 256, 256>>>(
		num_triangles,
		geomState.depths,
		geomState.point_offsets,
		geomState.rect_min,
		geomState.rect_max,
		binningState.point_list_keys_unsorted,
		binningState.point_list_unsorted,
		radii,
		tile_grid);
	CHECK_CUDA(, debug)

	// ============================================================
	// Step 4: Run CUB radix Sort to sort by tile then depth complete list of (duplicated) triangle indices
	// by keys
	// ============================================================
	int bit = getHigherMsb(num_tiles);

	CHECK_CUDA(cub::DeviceRadixSort::SortPairs(
		binningState.list_sorting_space,
		binningState.sorting_size,
		binningState.point_list_keys_unsorted, binningState.point_list_keys,
		binningState.point_list_unsorted, binningState.point_list,
		num_rendered, 0, 32 + bit), debug)

	// ============================================================
	// Step 5: Identify start and end of per-tile workloads in
	// sorted list
	// ============================================================
	CHECK_CUDA(cudaMemset(imgState.ranges, 0, num_tiles * sizeof(uint2)), debug);

	if (num_rendered > 0)
		identifyTileRanges<<<(num_rendered + 255) / 256, 256>>>(
			num_rendered,
			binningState.point_list_keys,
			imgState.ranges);
	CHECK_CUDA(, debug)

	// ============================================================
	// Step 6: Let each tile blend its range of triangles
	// independently in parallel via ray-triangle intersection
	// ============================================================
	// Calls renderTriangles kernel in forward.cu. One block per tile, one
	// thread per pixel. Each thread casts a ray and tests it against the tile's
	// triangles front-to-back using Moller-Trumbore - ray-triangle intersection 
	// with 3D window function.
	CHECK_CUDA(renderTriangles(
		W, H,
		viewmatrix, inv_viewmatrix, intrinsics,
		vertices, faces, harmonics, opacities,
		d_sh, sigma,
		binningState.point_list,
		imgState.ranges,
		bg_color,
		out_color,
		imgState.n_contrib
	), debug)

	return num_rendered;
}


// ============================================================
// Backward pass: produce necessary gradients for optimization,
// corresponding to forward render pass
// ============================================================

void TriangleRaysplat::backward(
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
	bool debug)
{
	// Reconstruct states from stored buffers
	GeometryState geomState = GeometryState::fromChunk(geom_buffer, num_triangles);
	// We need num_rendered for BinningState — get it from the last prefix sum entry
	int num_rendered;
	cudaMemcpy(&num_rendered, geomState.point_offsets + num_triangles - 1,
		sizeof(int), cudaMemcpyDeviceToHost);
	BinningState binningState = BinningState::fromChunk(binning_buffer, num_rendered);
	ImageState imgState = ImageState::fromChunk(img_buffer, W * H);

	if (radii == nullptr)
	{
		radii = geomState.internal_radii;
	}

	const dim3 tile_grid((W + BLOCK_X - 1) / BLOCK_X, (H + BLOCK_Y - 1) / BLOCK_Y, 1);
	const dim3 block(BLOCK_X, BLOCK_Y, 1);

	// Zero output gradients
	cudaMemset(dL_dvertices, 0, num_vertices * 3 * sizeof(float));
	cudaMemset(dL_dharmonics, 0, num_vertices * 3 * d_sh * sizeof(float));
	cudaMemset(dL_dopacities, 0, num_vertices * sizeof(float));

	// Compute loss gradients w.r.t. vertex positions, SH coefficients,
	// and opacities from per-pixel loss gradients via ray-triangle
	// intersection backward
	CHECK_CUDA(renderTrianglesBackward(
		W, H,
		viewmatrix, inv_viewmatrix, intrinsics,
		vertices, faces, harmonics, opacities,
		d_sh, sigma,
		binningState.point_list,
		imgState.ranges,
		bg_color,
		out_color,
		imgState.n_contrib,
		dL_dout_color,
		dL_dvertices, dL_dharmonics, dL_dopacities
	), debug)
}
