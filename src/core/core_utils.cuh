// Copyright 2024 CUDA Vision Pipeline
// CUDA Vision Pipeline — core utilities: CUDA_CHECK, GpuTimer, grid helpers.
// Usage: include this header in any .cu file that needs timing or error checks.
#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

// Block / halo sizes for shared-memory tiling kernels.
constexpr int kBlockDim = 16;
constexpr int kHalo     = 1;
constexpr int kTileDim  = kBlockDim + 2 * kHalo;

// Abort on CUDA error with file/line context.
#define CUDA_CHECK(call)                                                   \
  do {                                                                     \
    cudaError_t err = (call);                                              \
    if (err != cudaSuccess) {                                              \
      fprintf(stderr, "CUDA error '%s' at %s:%d\n",                       \
              cudaGetErrorString(err), __FILE__, __LINE__);                \
      exit(EXIT_FAILURE);                                                  \
    }                                                                      \
  } while (0)

// RAII GPU timer using CUDA events.
struct GpuTimer {
  cudaEvent_t start;
  cudaEvent_t end;
  GpuTimer()  { cudaEventCreate(&start); cudaEventCreate(&end); }
  ~GpuTimer() { cudaEventDestroy(start); cudaEventDestroy(end); }
  void Begin(cudaStream_t stream = 0) { cudaEventRecord(start, stream); }
  void End  (cudaStream_t stream = 0) { cudaEventRecord(end,   stream); }
  float Milliseconds() {
    float ms = 0.0f;
    cudaEventSynchronize(end);
    cudaEventElapsedTime(&ms, start, end);
    return ms;
  }
};

// Returns a 2-D grid covering (width x height) with (bx x by) threads/block.
inline dim3 MakeGrid(int width, int height, int bx = 16, int by = 16) {
  return dim3((width + bx - 1) / bx, (height + by - 1) / by);
}

// Clamps float value to [0, 255] and casts to uint8_t.
__device__ __forceinline__ uint8_t ClampU8(float value) {
  return static_cast<uint8_t>(fminf(255.0f, fmaxf(0.0f, value)));
}
