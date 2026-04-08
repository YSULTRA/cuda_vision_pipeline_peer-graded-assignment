// Copyright 2024 CUDA Vision Pipeline
// OpenCV-backed image I/O: load/save 8-bit grayscale images, index a dataset.
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>
#include "../core/image_types.cuh"

namespace fs = std::filesystem;

// Scans in_dir for PNG/JPEG files and pairs each with an output path.
std::vector<ImagePaths> BuildDatasetIndex(const std::string& in_dir,
                                          const std::string& out_dir) {
  std::vector<ImagePaths> result;
  for (const auto& entry : fs::directory_iterator(in_dir)) {
    if (!entry.is_regular_file()) continue;
    const std::string ext = entry.path().extension().string();
    if (ext != ".png" && ext != ".jpg" && ext != ".jpeg") continue;
    const std::string out_path =
        (fs::path(out_dir) / entry.path().filename()).string();
    result.push_back({entry.path().string(), out_path});
  }
  std::sort(result.begin(), result.end(),
            [](const ImagePaths& a, const ImagePaths& b) {
              return a.input_path < b.input_path;
            });
  return result;
}

// Loads a grayscale 8-bit image from disk. Caller must call FreeImage().
bool LoadGrayU8(const std::string& path, ImageU8* image) {
  cv::Mat mat = cv::imread(path, cv::IMREAD_GRAYSCALE);
  if (mat.empty()) return false;
  image->width  = mat.cols;
  image->height = mat.rows;
  image->data   = new unsigned char[image->NumPixels()];
  std::memcpy(image->data, mat.data, image->NumPixels());
  return true;
}

// Saves an 8-bit grayscale image to disk as PNG.
bool SaveGrayU8(const std::string& path, const ImageU8& image) {
  cv::Mat mat(image.height, image.width, CV_8UC1,
              const_cast<unsigned char*>(image.data));
  return cv::imwrite(path, mat);
}

// Releases heap memory allocated by LoadGrayU8.
void FreeImage(ImageU8* image) {
  delete[] image->data;
  image->data   = nullptr;
  image->width  = 0;
  image->height = 0;
}
