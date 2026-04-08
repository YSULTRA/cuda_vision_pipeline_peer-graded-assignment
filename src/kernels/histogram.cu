// Copyright 2024 CUDA Vision Pipeline
// 256-bin histogram using per-block shared memory to reduce atomic contention.
#include <cuda_runtime.h>
#include <cstdint>

__global__ void HistogramU8(const uint8_t* __restrict__ image,
                             int num_pixels,
                             unsigned int* __restrict__ histogram) {
  __shared__ unsigned int s_hist[256];
  const int tid = threadIdx.x;
  for (int i = tid; i < 256; i += blockDim.x) s_hist[i] = 0u;
  __syncthreads();
  for (int i = tid + blockIdx.x * blockDim.x;
       i < num_pixels;
       i += blockDim.x * gridDim.x) {
    atomicAdd(&s_hist[image[i]], 1u);
  }
  __syncthreads();
  for (int i = tid; i < 256; i += blockDim.x)
    atomicAdd(&histogram[i], s_hist[i]);
}
