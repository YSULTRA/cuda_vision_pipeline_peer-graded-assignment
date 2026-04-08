// Copyright 2024 CUDA Vision Pipeline
// Gradient-adaptive super-resolution kernel.
// Blends the bilinear-upsampled result with the original low-res pixel value
// using a sharpening factor that scales with local gradient magnitude,
// producing crisper edges than pure bilinear interpolation.
#include <cuda_runtime.h>
#include <cstdint>

constexpr float kLowGradientAlpha  = 1.2f;
constexpr float kHighGradientAlpha = 1.6f;
constexpr float kGradientThreshold = 8.0f;

__global__ void Superres2x(const uint8_t* __restrict__ low_res,
                            const uint8_t* __restrict__ bilinear,
                            uint8_t* __restrict__       output,
                            int low_width, int low_height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  const int up_width = low_width * 2;
  if (x >= up_width || y >= low_height * 2) return;
  const int lx = x / 2;
  const int ly = y / 2;
  const float base   = static_cast<float>(bilinear[y * up_width + x]);
  const float low_v  = static_cast<float>(low_res[ly * low_width + lx]);
  // Estimate local gradient magnitude in the low-res domain.
  const int lx0 = max(lx - 1, 0);
  const int lx1 = min(lx + 1, low_width  - 1);
  const int ly0 = max(ly - 1, 0);
  const int ly1 = min(ly + 1, low_height - 1);
  const float gx = static_cast<float>(low_res[ly  * low_width + lx1])
                 - static_cast<float>(low_res[ly  * low_width + lx0]);
  const float gy = static_cast<float>(low_res[ly1 * low_width + lx ])
                 - static_cast<float>(low_res[ly0 * low_width + lx ]);
  const float alpha = (sqrtf(gx * gx + gy * gy) > kGradientThreshold)
                          ? kHighGradientAlpha : kLowGradientAlpha;
  output[y * up_width + x] =
      static_cast<uint8_t>(fminf(255.0f, fmaxf(0.0f,
          low_v + alpha * (base - low_v))));
}
