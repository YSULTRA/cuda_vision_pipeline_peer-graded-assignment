// Copyright 2024 CUDA Vision Pipeline
// GPU kernels for computing image quality statistics (mean, variance, PSNR).
#include <cuda_runtime.h>
#include <cstdint>

// Accumulates sum and sum-of-squares for mean/variance computation.
__global__ void ComputeStats(const uint8_t* __restrict__ image,
                              int num_pixels,
                              float* global_sum, float* global_sq) {
  __shared__ float s_sum[256];
  __shared__ float s_sq [256];
  const int tid = threadIdx.x;
  float local_sum = 0.0f, local_sq = 0.0f;
  for (int i = tid + blockIdx.x * blockDim.x;
       i < num_pixels;
       i += blockDim.x * gridDim.x) {
    const float v = static_cast<float>(image[i]);
    local_sum += v;
    local_sq  += v * v;
  }
  s_sum[tid] = local_sum;
  s_sq [tid] = local_sq;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) { s_sum[tid] += s_sum[tid + s]; s_sq[tid] += s_sq[tid + s]; }
    __syncthreads();
  }
  if (tid == 0) { atomicAdd(global_sum, s_sum[0]); atomicAdd(global_sq, s_sq[0]); }
}

// Accumulates mean-squared error between two images.
__global__ void ComputePsnr(const uint8_t* __restrict__ a,
                             const uint8_t* __restrict__ b,
                             int num_pixels, float* global_mse) {
  __shared__ float s_mse[256];
  const int tid = threadIdx.x;
  float local_mse = 0.0f;
  for (int i = tid + blockIdx.x * blockDim.x;
       i < num_pixels;
       i += blockDim.x * gridDim.x) {
    const float d = static_cast<float>(a[i]) - static_cast<float>(b[i]);
    local_mse += d * d;
  }
  s_mse[tid] = local_mse;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) s_mse[tid] += s_mse[tid + s];
    __syncthreads();
  }
  if (tid == 0) atomicAdd(global_mse, s_mse[0]);
}
