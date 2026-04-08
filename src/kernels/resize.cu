// Copyright 2024 CUDA Vision Pipeline
// Bilinear interpolation upscaling kernel (arbitrary integer scale factor).
#include <cuda_runtime.h>
#include <cstdint>

__global__ void ResizeBilinearU8(const uint8_t* __restrict__ src,
                                  int in_width, int in_height,
                                  uint8_t* __restrict__ dst,
                                  int out_width, int out_height) {
  const int out_x = blockIdx.x * blockDim.x + threadIdx.x;
  const int out_y = blockIdx.y * blockDim.y + threadIdx.y;
  if (out_x >= out_width || out_y >= out_height) return;
  // Map output pixel centre to input coordinate space.
  const float gx = (out_x + 0.5f) * in_width  / out_width  - 0.5f;
  const float gy = (out_y + 0.5f) * in_height / out_height - 0.5f;
  const int x0 = static_cast<int>(floorf(gx));
  const int y0 = static_cast<int>(floorf(gy));
  const float dx = gx - x0;
  const float dy = gy - y0;
  const int x1 = min(x0 + 1, in_width  - 1);
  const int y1 = min(y0 + 1, in_height - 1);
  const int cx0 = max(x0, 0);
  const int cy0 = max(y0, 0);
  const float p00 = static_cast<float>(src[cy0 * in_width + cx0]);
  const float p10 = static_cast<float>(src[cy0 * in_width + x1 ]);
  const float p01 = static_cast<float>(src[y1  * in_width + cx0]);
  const float p11 = static_cast<float>(src[y1  * in_width + x1 ]);
  const float val = (1.0f - dy) * ((1.0f - dx) * p00 + dx * p10)
                  + dy          * ((1.0f - dx) * p01 + dx * p11);
  dst[out_y * out_width + out_x] =
      static_cast<uint8_t>(fminf(255.0f, fmaxf(0.0f, val)));
}
