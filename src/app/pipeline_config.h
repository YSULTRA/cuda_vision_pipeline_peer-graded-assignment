// Copyright 2024 CUDA Vision Pipeline
// Runtime configuration for the vision pipeline, populated from CLI args.
#pragma once
#include <string>

struct PipelineConfig {
  std::string in_dir      = "data/input";
  std::string out_dir     = "data/output";
  std::string log_dir     = "data/logs";
  int         upscale     = 2;
  float       sharpen_str = 1.3f;
  float       sharpen_thr = 20.0f;
};
