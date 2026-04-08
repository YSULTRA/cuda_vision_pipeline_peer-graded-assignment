// Copyright 2024 CUDA Vision Pipeline
// GPU kernels for contrast normalization via parallel min/max reduction.
#include <cuda_runtime.h>
#include <cstdint>
#include <cfloat>

// Atomic float minimum helper (no native atomicMinf before CUDA 12).
__device__ float AtomicMinF(float* address, float value) {
  int* addr_as_int = reinterpret_cast<int*>(address);
  int old = *addr_as_int;
  int assumed;
  do {
    assumed = old;
    old = atomicCAS(addr_as_int, assumed,
                    __float_as_int(fminf(value, __int_as_float(assumed))));
  } while (assumed != old);
  return __int_as_float(old);
}

// Atomic float maximum helper.
__device__ float AtomicMaxF(float* address, float value) {
  int* addr_as_int = reinterpret_cast<int*>(address);
  int old = *addr_as_int;
  int assumed;
  do {
    assumed = old;
    old = atomicCAS(addr_as_int, assumed,
                    __float_as_int(fmaxf(value, __int_as_float(assumed))));
  } while (assumed != old);
  return __int_as_float(old);
}

// Parallel reduction to find global min/max of an 8-bit image.
// Launches multiple blocks; each block reduces its chunk via shared memory
// then updates global accumulators with atomic operations.
__global__ void MinMaxReduce(const uint8_t* image, int num_pixels,
                              float* global_min, float* global_max) {
  __shared__ float s_min[256];
  __shared__ float s_max[256];
  const int tid = threadIdx.x;
  float local_min = FLT_MAX;
  float local_max = -FLT_MAX;
  for (int i = tid + blockIdx.x * blockDim.x;
       i < num_pixels;
       i += blockDim.x * gridDim.x) {
    float v = static_cast<float>(image[i]);
    local_min = fminf(local_min, v);
    local_max = fmaxf(local_max, v);
  }
  s_min[tid] = local_min;
  s_max[tid] = local_max;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) {
      if (s_min[tid + s] < s_min[tid]) s_min[tid] = s_min[tid + s];
      if (s_max[tid + s] > s_max[tid]) s_max[tid] = s_max[tid + s];
    }
    __syncthreads();
  }
  if (tid == 0) {
    AtomicMinF(global_min, s_min[0]);
    AtomicMaxF(global_max, s_max[0]);
  }
}

// Applies the min/max stretch: dst = (src - min) / (max - min) * 255.
__global__ void NormalizeApply(const uint8_t* src, uint8_t* dst,
                                int num_pixels, float min_val, float max_val) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_pixels) return;
  const float range = max_val - min_val;
  if (range < 1e-6f) {
    dst[i] = src[i];
    return;
  }
  dst[i] = static_cast<uint8_t>(
      fminf(255.0f, fmaxf(0.0f,
            (static_cast<float>(src[i]) - min_val) / range * 255.0f)));
}
