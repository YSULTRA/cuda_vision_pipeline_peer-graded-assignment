// Copyright 2024 CUDA Vision Pipeline
// Shared image data types used across the pipeline.
#pragma once
#include <cstdint>
#include <string>

// Plain 8-bit single-channel image on the host heap.
struct ImageU8 {
  int width   = 0;
  int height  = 0;
  unsigned char* data = nullptr;
  size_t NumPixels() const { return static_cast<size_t>(width) * height; }
};

// Input/output path pair for one image in the dataset.
struct ImagePaths {
  std::string input_path;
  std::string output_path;
};
