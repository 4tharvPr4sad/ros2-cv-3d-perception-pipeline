#include "perception_pipeline/depth_utils.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
#include <opencv2/imgproc.hpp>

namespace perception_pipeline {

namespace {

// Read a single pixel at (row, col) = (v, u) and convert to meters.
inline double readDepthMeters(const cv::Mat& depth_img, int row, int col) {
  if (depth_img.type() == CV_32FC1) {
    return static_cast<double>(depth_img.at<float>(row, col));
  }
  if (depth_img.type() == CV_16UC1) {
    const uint16_t mm = depth_img.at<uint16_t>(row, col);
    return (mm == 0) ? std::numeric_limits<double>::quiet_NaN()
                     : static_cast<double>(mm) * 0.001;
  }
  return std::numeric_limits<double>::quiet_NaN();
}

}  // namespace

double sampleMedianDepth(const cv::Mat& depth_img,
                         int u, int v,
                         int patch_radius,
                         double min_depth_m,
                         double max_depth_m) {
  if (depth_img.empty()) {
    return std::numeric_limits<double>::quiet_NaN();
  }

  const int u_min = std::max(0, u - patch_radius);
  const int u_max = std::min(depth_img.cols - 1, u + patch_radius);
  const int v_min = std::max(0, v - patch_radius);
  const int v_max = std::min(depth_img.rows - 1, v + patch_radius);

  std::vector<double> valid_depths;
  valid_depths.reserve(static_cast<size_t>((2 * patch_radius + 1) * (2 * patch_radius + 1)));

  for (int row = v_min; row <= v_max; ++row) {
    for (int col = u_min; col <= u_max; ++col) {
      const double z = readDepthMeters(depth_img, row, col);
      if (std::isfinite(z) && z >= min_depth_m && z <= max_depth_m) {
        valid_depths.push_back(z);
      }
    }
  }

  if (valid_depths.empty()) {
    return std::numeric_limits<double>::quiet_NaN();
  }

  const size_t mid = valid_depths.size() / 2;
  std::nth_element(valid_depths.begin(), valid_depths.begin() + static_cast<std::ptrdiff_t>(mid),
                   valid_depths.end());
  return valid_depths[mid];
}

cv::Mat colorizeDepth(const cv::Mat& depth_img,
                      double min_depth_m,
                      double max_depth_m) {
  if (depth_img.empty()) {
    return cv::Mat();
  }

  cv::Mat normalized(depth_img.rows, depth_img.cols, CV_8UC1, cv::Scalar(0));
  cv::Mat valid_mask(depth_img.rows, depth_img.cols, CV_8UC1, cv::Scalar(0));
  const double inv_span = 255.0 / std::max(1e-6, max_depth_m - min_depth_m);

  for (int row = 0; row < depth_img.rows; ++row) {
    uint8_t* norm_row = normalized.ptr<uint8_t>(row);
    uint8_t* mask_row = valid_mask.ptr<uint8_t>(row);
    for (int col = 0; col < depth_img.cols; ++col) {
      const double z = readDepthMeters(depth_img, row, col);
      if (std::isfinite(z) && z >= min_depth_m && z <= max_depth_m) {
        const double scaled = std::clamp((z - min_depth_m) * inv_span, 0.0, 255.0);
        norm_row[col] = static_cast<uint8_t>(scaled);
        mask_row[col] = 255;
      }
    }
  }

  cv::Mat colored;
  cv::applyColorMap(normalized, colored, cv::COLORMAP_TURBO);
  // Paint invalid / sky pixels pure black so they don't blend with near objects
  colored.setTo(cv::Scalar(0, 0, 0), valid_mask == 0);
  return colored;
}

}  // namespace perception_pipeline
