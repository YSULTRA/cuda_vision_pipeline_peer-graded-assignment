// Copyright 2024 CUDA Vision Pipeline
// 3x3 box-filter denoising kernel using shared-memory tiling.
// Loads a (kBlockDim+2) x (kBlockDim+2) tile into shared memory so
// each thread reads only once from global memory.
#include <cuda_runtime.h>
#include <cstdint>
#include "../core/core_utils.cuh"

__global__ void DenoiseBox3x3(const uint8_t* __restrict__ src,
                               uint8_t* __restrict__       dst,
                               int width, int height) {
  __shared__ float smem[kTileDim][kTileDim];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int gx = blockIdx.x * kBlockDim + tx - kHalo;
  const int gy = blockIdx.y * kBlockDim + ty - kHalo;
  const int cx = max(0, min(gx, width  - 1));
  const int cy = max(0, min(gy, height - 1));
  smem[ty][tx] = static_cast<float>(src[cy * width + cx]);
  __syncthreads();
  // Only compute-region threads (no halo padding) write output.
  if (tx < kHalo || tx >= kTileDim - kHalo ||
      ty < kHalo || ty >= kTileDim - kHalo) return;
  if (gx < 0 || gx >= width || gy < 0 || gy >= height) return;
  float sum = 0.0f;
  for (int ky = -kHalo; ky <= kHalo; ++ky)
    for (int kx = -kHalo; kx <= kHalo; ++kx)
      sum += smem[ty + ky][tx + kx];
  dst[gy * width + gx] = static_cast<uint8_t>(sum / 9.0f);
}
