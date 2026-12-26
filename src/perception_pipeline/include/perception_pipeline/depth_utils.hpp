#ifndef PERCEPTION_PIPELINE__DEPTH_UTILS_HPP_
#define PERCEPTION_PIPELINE__DEPTH_UTILS_HPP_

#include <opencv2/core.hpp>

namespace perception_pipeline {

// Safely sample the median metric depth (in meters) in a (2*radius+1)x(2*radius+1)
// window around pixel (u, v). Supports both CV_32FC1 (meters) and CV_16UC1 (mm).
// Returns NaN if no valid depth pixels exist in the patch.
double sampleMedianDepth(const cv::Mat& depth_img,
                         int u, int v,
                         int patch_radius = 2,
                         double min_depth_m = 0.1,
                         double max_depth_m = 10.0);

// Convert a CV_32FC1 or CV_16UC1 depth image into a BGR colorized visualization
// using COLORMAP_TURBO, painting invalid (NaN/inf/out-of-range) pixels black.
cv::Mat colorizeDepth(const cv::Mat& depth_img,
                      double min_depth_m = 0.2,
                      double max_depth_m = 5.0);

}  // namespace perception_pipeline

#endif  // PERCEPTION_PIPELINE__DEPTH_UTILS_HPP_
