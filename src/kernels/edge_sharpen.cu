// Copyright 2024 CUDA Vision Pipeline
// Sobel-based edge-adaptive unsharp mask.
// Sobel coefficients are stored in constant memory for broadcast efficiency.
#include <cuda_runtime.h>
#include <cstdint>

// 3x3 Sobel kernels stored in constant memory (read-only broadcast cache).
__constant__ float kSobelX[9] = {-1, 0, 1, -2, 0, 2, -1, 0, 1};
__constant__ float kSobelY[9] = {-1, -2, -1, 0, 0, 0, 1, 2, 1};

__global__ void EdgeSharpenU8(const uint8_t* __restrict__ src,
                               uint8_t* __restrict__       dst,
                               int width, int height,
                               float strength, float threshold) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  // Border pixels: copy through unchanged.
  if (x == 0 || x == width - 1 || y == 0 || y == height - 1) {
    dst[y * width + x] = src[y * width + x];
    return;
  }
  float gx = 0.0f, gy = 0.0f, neighborhood_sum = 0.0f;
  int k = 0;
  for (int ky = -1; ky <= 1; ++ky) {
    for (int kx = -1; kx <= 1; ++kx) {
      const float v = static_cast<float>(src[(y + ky) * width + (x + kx)]);
      gx += kSobelX[k] * v;
      gy += kSobelY[k] * v;
      neighborhood_sum += v;
      ++k;
    }
  }
  const float edge_mask = fminf(1.0f, sqrtf(gx * gx + gy * gy) / threshold);
  const float center    = static_cast<float>(src[y * width + x]);
  dst[y * width + x] = static_cast<uint8_t>(fminf(255.0f, fmaxf(0.0f,
      center + strength * edge_mask * (center - neighborhood_sum / 9.0f))));
}
