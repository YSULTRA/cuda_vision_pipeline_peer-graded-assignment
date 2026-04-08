// Copyright 2024 CUDA Vision Pipeline
// CLI argument parser for PipelineConfig.
// Accepts: --in <dir>  --out <dir>  --log <dir>
#include "pipeline_config.h"
#include <cstring>
#include <iostream>

PipelineConfig ParseArgs(int argc, char** argv) {
  PipelineConfig config;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--in")  && i + 1 < argc) config.in_dir  = argv[++i];
    else if (!std::strcmp(argv[i], "--out") && i + 1 < argc) config.out_dir = argv[++i];
    else if (!std::strcmp(argv[i], "--log") && i + 1 < argc) config.log_dir = argv[++i];
    else std::cerr << "Unknown argument: " << argv[i] << "\n";
  }
  return config;
}
