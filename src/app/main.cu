// Copyright 2024 CUDA Vision Pipeline
// Main pipeline orchestrator: double-buffered streams, 5 GPU stages,
// per-image metrics collection, and execution log generation.
#include <cmath>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include "../core/core_utils.cuh"
#include "../core/image_types.cuh"
#include "pipeline_config.h"

// Forward declarations — GPU kernels (defined in src/kernels/).
__global__ void MinMaxReduce(const uint8_t*, int, float*, float*);
__global__ void NormalizeApply(const uint8_t*, uint8_t*, int, float, float);
__global__ void DenoiseBox3x3(const uint8_t*, uint8_t*, int, int);
__global__ void ResizeBilinearU8(const uint8_t*, int, int, uint8_t*, int, int);
__global__ void Superres2x(const uint8_t*, const uint8_t*, uint8_t*, int, int);
__global__ void EdgeSharpenU8(const uint8_t*, uint8_t*, int, int, float, float);
__global__ void HistogramU8(const uint8_t*, int, unsigned int*);
__global__ void ComputeStats(const uint8_t*, int, float*, float*);
__global__ void ComputePsnr(const uint8_t*, const uint8_t*, int, float*);

// Forward declarations — host helpers (defined in src/app/).
std::vector<ImagePaths> BuildDatasetIndex(const std::string&, const std::string&);
bool  LoadGrayU8(const std::string&, ImageU8*);
bool  SaveGrayU8(const std::string&, const ImageU8&);
void  FreeImage(ImageU8*);
PipelineConfig ParseArgs(int, char**);

// Shannon entropy from a 256-bin histogram.
static float ComputeEntropy(const unsigned int* hist, int num_pixels) {
  float entropy = 0.0f;
  for (int i = 0; i < 256; ++i) {
    if (!hist[i]) continue;
    const float p = static_cast<float>(hist[i]) / num_pixels;
    entropy -= p * log2f(p);
  }
  return entropy;
}

// Writes a human-readable execution log with GPU device info and summary stats.
static void WriteExecutionLog(const std::string& log_dir,
                               const PipelineConfig& cfg,
                               int total_images, int processed,
                               double total_gpu_ms, double wall_seconds) {
  cudaDeviceProp prop{};
  cudaGetDeviceProperties(&prop, 0);
  int cuda_driver = 0, cuda_runtime = 0;
  cudaDriverGetVersion(&cuda_driver);
  cudaRuntimeGetVersion(&cuda_runtime);
  std::time_t now = std::time(nullptr);
  char time_buf[64];
  std::strftime(time_buf, sizeof(time_buf), "%Y-%m-%d %H:%M:%S",
                std::localtime(&now));
  std::ofstream log(log_dir + "/pipeline.log");
  log << "=== CUDA Vision Pipeline — Execution Log ===\n"
      << "Timestamp          : " << time_buf << "\n\n"
      << "[GPU Device]\n"
      << "  Name             : " << prop.name << "\n"
      << "  Compute Cap.     : " << prop.major << "." << prop.minor << "\n"
      << "  Total Memory     : " << prop.totalGlobalMem / (1024*1024) << " MB\n"
      << "  SM Count         : " << prop.multiProcessorCount << "\n"
      << "  Max Threads/SM   : " << prop.maxThreadsPerMultiProcessor << "\n"
      << "  CUDA Driver      : " << cuda_driver / 1000 << "."
                                 << (cuda_driver % 1000) / 10 << "\n"
      << "  CUDA Runtime     : " << cuda_runtime / 1000 << "."
                                 << (cuda_runtime % 1000) / 10 << "\n\n"
      << "[Pipeline Config]\n"
      << "  Input dir        : " << cfg.in_dir << "\n"
      << "  Output dir       : " << cfg.out_dir << "\n"
      << "  Upscale factor   : " << cfg.upscale << "x\n"
      << "  Sharpen strength : " << cfg.sharpen_str << "\n"
      << "  Sharpen threshold: " << cfg.sharpen_thr << "\n\n"
      << "[Processing Summary]\n"
      << "  Total images     : " << total_images << "\n"
      << "  Processed OK     : " << processed << "\n"
      << "  Failed           : " << (total_images - processed) << "\n\n"
      << "[Timing]\n"
      << "  Total GPU time   : " << total_gpu_ms << " ms\n"
      << "  Wall-clock time  : " << wall_seconds << " s\n"
      << "  GPU throughput   : "
      << (total_gpu_ms > 0 ? processed / (total_gpu_ms / 1000.0) : 0)
      << " img/s\n"
      << "  Wall throughput  : "
      << (wall_seconds > 0 ? processed / wall_seconds : 0)
      << " img/s\n"
      << "=== End of Log ===\n";
  log.flush();
}

int main(int argc, char** argv) {
  const PipelineConfig cfg = ParseArgs(argc, argv);
  printf("=== CUDA Vision Pipeline ===\n"
         "In : %s\nOut: %s\n", cfg.in_dir.c_str(), cfg.out_dir.c_str());

  const auto index = BuildDatasetIndex(cfg.in_dir, cfg.out_dir);
  if (index.empty()) {
    fprintf(stderr, "No images found in %s\n", cfg.in_dir.c_str());
    return 1;
  }
  printf("Images: %zu\n", index.size());

  // Probe first image to determine all buffer sizes.
  ImageU8 probe{};
  if (!LoadGrayU8(index[0].input_path, &probe)) {
    fprintf(stderr, "Cannot load probe image: %s\n",
            index[0].input_path.c_str());
    return 1;
  }
  const int lw = probe.width, lh = probe.height;
  const int uw = lw * cfg.upscale, uh = lh * cfg.upscale;
  FreeImage(&probe);
  const size_t low_pixels = static_cast<size_t>(lw) * lh;
  const size_t up_pixels  = static_cast<size_t>(uw) * uh;
  printf("Resolution: %dx%d  ->  %dx%d\n", lw, lh, uw, uh);

  // Allocate double-buffered pinned host memory and device buffers.
  uint8_t* h_in[2];
  uint8_t* h_out[2];
  for (int s = 0; s < 2; ++s) {
    CUDA_CHECK(cudaMallocHost(&h_in[s],  low_pixels));
    CUDA_CHECK(cudaMallocHost(&h_out[s], up_pixels));
  }
  uint8_t* d_in[2];
  uint8_t* d_norm[2];
  uint8_t* d_den[2];
  uint8_t* d_up[2];
  uint8_t* d_sr[2];
  uint8_t* d_out[2];
  for (int s = 0; s < 2; ++s) {
    CUDA_CHECK(cudaMalloc(&d_in[s],   low_pixels));
    CUDA_CHECK(cudaMalloc(&d_norm[s], low_pixels));
    CUDA_CHECK(cudaMalloc(&d_den[s],  low_pixels));
    CUDA_CHECK(cudaMalloc(&d_up[s],   up_pixels));
    CUDA_CHECK(cudaMalloc(&d_sr[s],   up_pixels));
    CUDA_CHECK(cudaMalloc(&d_out[s],  up_pixels));
  }
  float*        d_mn;  CUDA_CHECK(cudaMalloc(&d_mn,  4));
  float*        d_mx;  CUDA_CHECK(cudaMalloc(&d_mx,  4));
  float*        d_gs;  CUDA_CHECK(cudaMalloc(&d_gs,  4));
  float*        d_gq;  CUDA_CHECK(cudaMalloc(&d_gq,  4));
  float*        d_mse; CUDA_CHECK(cudaMalloc(&d_mse, 4));
  unsigned int* d_hist; CUDA_CHECK(cudaMalloc(&d_hist, 256 * 4));

  cudaStream_t stream[2];
  CUDA_CHECK(cudaStreamCreate(&stream[0]));
  CUDA_CHECK(cudaStreamCreate(&stream[1]));

  const int kThreads = 256;
  const int kBlocksLow = (static_cast<int>(low_pixels) + kThreads - 1) / kThreads;
  const int kBlocksUp  = (static_cast<int>(up_pixels)  + kThreads - 1) / kThreads;
  const dim3 kBlock2D(16, 16);
  const dim3 kBlockBF(kTileDim, kTileDim);
  const dim3 kGridLowBF((lw + kBlockDim - 1) / kBlockDim,
                         (lh + kBlockDim - 1) / kBlockDim);
  const dim3 kGridUp = MakeGrid(uw, uh);

  std::ofstream csv_log(cfg.log_dir + "/metrics.csv");
  csv_log << "idx,filename,lw,lh,uw,uh,mean,stddev,entropy,psnr_db,"
             "t_norm_ms,t_denoise_ms,t_up_ms,t_super_ms,t_sharp_ms,t_total_ms\n";

  const size_t total = index.size();
  int processed = 0;
  double total_gpu_ms = 0.0;
  const double wall_start = static_cast<double>(clock()) / CLOCKS_PER_SEC;

  for (size_t i = 0; i < total; ++i) {
    const int s = static_cast<int>(i % 2);
    const cudaStream_t st = stream[s];
    ImageU8 img{};
    if (!LoadGrayU8(index[i].input_path, &img)) continue;
    std::memcpy(h_in[s], img.data, low_pixels);
    FreeImage(&img);
    CUDA_CHECK(cudaMemcpyAsync(d_in[s], h_in[s], low_pixels,
                               cudaMemcpyHostToDevice, st));
    // Stage 1: Normalize.
    GpuTimer t1; t1.Begin(st);
    {
      float mn = 255.0f, mx = 0.0f;
      CUDA_CHECK(cudaMemcpyAsync(d_mn, &mn, 4, cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(d_mx, &mx, 4, cudaMemcpyHostToDevice, st));
      MinMaxReduce<<<kBlocksLow, kThreads, 0, st>>>(
          d_in[s], static_cast<int>(low_pixels), d_mn, d_mx);
      CUDA_CHECK(cudaStreamSynchronize(st));
      CUDA_CHECK(cudaMemcpy(&mn, d_mn, 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&mx, d_mx, 4, cudaMemcpyDeviceToHost));
      NormalizeApply<<<kBlocksLow, kThreads, 0, st>>>(
          d_in[s], d_norm[s], static_cast<int>(low_pixels), mn, mx);
    }
    t1.End(st);
    // Stage 2: Denoise (shared-memory 3x3 box filter).
    GpuTimer t2; t2.Begin(st);
    DenoiseBox3x3<<<kGridLowBF, kBlockBF, 0, st>>>(d_norm[s], d_den[s], lw, lh);
    t2.End(st);
    // Stage 3: Bilinear upsample.
    GpuTimer t3; t3.Begin(st);
    ResizeBilinearU8<<<kGridUp, kBlock2D, 0, st>>>(d_den[s], lw, lh, d_up[s], uw, uh);
    t3.End(st);
    // Stage 4: Gradient-adaptive super-resolution.
    GpuTimer t4; t4.Begin(st);
    Superres2x<<<kGridUp, kBlock2D, 0, st>>>(d_den[s], d_up[s], d_sr[s], lw, lh);
    t4.End(st);
    // Stage 5: Edge-adaptive sharpening (Sobel + unsharp mask).
    GpuTimer t5; t5.Begin(st);
    EdgeSharpenU8<<<kGridUp, kBlock2D, 0, st>>>(
        d_sr[s], d_out[s], uw, uh, cfg.sharpen_str, cfg.sharpen_thr);
    t5.End(st);
    // Metrics: stats, PSNR, histogram.
    const float zero = 0.0f;
    CUDA_CHECK(cudaMemcpyAsync(d_gs,  &zero, 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_gq,  &zero, 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_mse, &zero, 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemsetAsync(d_hist, 0, 256 * 4, st));
    ComputeStats<<<kBlocksUp, kThreads, 0, st>>>(
        d_out[s], static_cast<int>(up_pixels), d_gs, d_gq);
    ComputePsnr<<<kBlocksUp, kThreads, 0, st>>>(
        d_out[s], d_up[s], static_cast<int>(up_pixels), d_mse);
    HistogramU8<<<kBlocksUp, kThreads, 0, st>>>(
        d_out[s], static_cast<int>(up_pixels), d_hist);
    CUDA_CHECK(cudaMemcpyAsync(h_out[s], d_out[s], up_pixels,
                               cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    // Collect metrics.
    float h_gs = 0, h_gq = 0, h_mse = 0;
    unsigned int h_hist[256] = {};
    CUDA_CHECK(cudaMemcpy(&h_gs,  d_gs,  4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_gq,  d_gq,  4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_mse, d_mse, 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_hist, d_hist, 256 * 4, cudaMemcpyDeviceToHost));
    const float mean_v  = h_gs / static_cast<float>(up_pixels);
    const float var_v   = h_gq / static_cast<float>(up_pixels) - mean_v * mean_v;
    const float mse_v   = h_mse / static_cast<float>(up_pixels);
    const float psnr_db = (mse_v < 1e-10f)
                            ? 100.0f
                            : 10.0f * log10f(255.0f * 255.0f / mse_v);
    const float tn  = t1.Milliseconds();
    const float td  = t2.Milliseconds();
    const float tu  = t3.Milliseconds();
    const float ts  = t4.Milliseconds();
    const float tsh = t5.Milliseconds();
    total_gpu_ms += tn + td + tu + ts + tsh;
    // Save output image.
    ImageU8 out_img{};
    out_img.width  = uw;
    out_img.height = uh;
    out_img.data   = h_out[s];
    SaveGrayU8(index[i].output_path, out_img);
    // Write CSV row.
    csv_log << i << "," << index[i].input_path << ","
            << lw << "," << lh << "," << uw << "," << uh << ","
            << mean_v << "," << sqrtf(fmaxf(0.0f, var_v)) << ","
            << ComputeEntropy(h_hist, static_cast<int>(up_pixels)) << ","
            << psnr_db << ","
            << tn << "," << td << "," << tu << "," << ts << "," << tsh << ","
            << (tn + td + tu + ts + tsh) << "\n";
    ++processed;
    if (i % 200 == 0 || i == total - 1) {
      printf("\r[%zu / %zu]  GPU: %.1f ms/img",
             i + 1, total, total_gpu_ms / processed);
      fflush(stdout);
    }
  }
  printf("\nDone. Processed %d / %zu images.\n", processed, total);
  const double wall_end = static_cast<double>(clock()) / CLOCKS_PER_SEC;
  WriteExecutionLog(cfg.log_dir, cfg, static_cast<int>(total),
                    processed, total_gpu_ms, wall_end - wall_start);
  // Cleanup.
  for (int s = 0; s < 2; ++s) {
    cudaFreeHost(h_in[s]);  cudaFreeHost(h_out[s]);
    cudaFree(d_in[s]);  cudaFree(d_norm[s]); cudaFree(d_den[s]);
    cudaFree(d_up[s]);  cudaFree(d_sr[s]);   cudaFree(d_out[s]);
    cudaStreamDestroy(stream[s]);
  }
  cudaFree(d_mn); cudaFree(d_mx); cudaFree(d_gs);
  cudaFree(d_gq); cudaFree(d_mse); cudaFree(d_hist);
  return 0;
}
