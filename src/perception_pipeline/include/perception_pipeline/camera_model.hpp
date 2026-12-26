#ifndef PERCEPTION_PIPELINE__CAMERA_MODEL_HPP_
#define PERCEPTION_PIPELINE__CAMERA_MODEL_HPP_

#include <string>
#include <opencv2/core.hpp>

namespace perception_pipeline {

class CameraModel {
public:
  CameraModel() = default;

  // Load K, D, image dimensions, and stereo baseline from an OpenCV YAML file.
  bool loadFromYaml(const std::string& yaml_path);

  // Set intrinsics directly (useful for CameraInfo updates and unit tests).
  void setParameters(int width, int height,
                     const cv::Mat& camera_matrix,
                     const cv::Mat& dist_coeffs,
                     double stereo_baseline_m = 0.050);

  // Project a 3D point in camera_optical_frame (+X right, +Y down, +Z forward) to pixel (u, v).
  cv::Point2d projectPoint(const cv::Point3d& pt_optical) const;

  // Back-project a 2D pixel (u, v) and metric depth Z (m) to 3D in camera_optical_frame.
  // Applies cv::undistortPoints so it remains accurate on distorted real-world lenses.
  cv::Point3d backProject(double u, double v, double depth_m) const;

  // Stereo geometry: Z = (f_x * B) / d
  double disparityToDepth(double disparity_px) const;
  double depthToDisparity(double depth_m) const;

  // Quadratic stereo depth uncertainty: dZ = (Z^2 / (f_x * B)) * dd
  double stereoDepthError(double depth_m, double disparity_err_px) const;

  // Accessors
  int width() const { return width_; }
  int height() const { return height_; }
  double fx() const { return camera_matrix_.at<double>(0, 0); }
  double fy() const { return camera_matrix_.at<double>(1, 1); }
  double cx() const { return camera_matrix_.at<double>(0, 2); }
  double cy() const { return camera_matrix_.at<double>(1, 2); }
  double stereoBaseline() const { return stereo_baseline_m_; }
  const cv::Mat& cameraMatrix() const { return camera_matrix_; }
  const cv::Mat& distCoeffs() const { return dist_coeffs_; }
  bool isLoaded() const { return loaded_; }

private:
  int width_{0};
  int height_{0};
  double stereo_baseline_m_{0.050};
  cv::Mat camera_matrix_;  // 3x3 CV_64FC1
  cv::Mat dist_coeffs_;    // 1x5 CV_64FC1
  bool loaded_{false};
};

}  // namespace perception_pipeline

#endif  // PERCEPTION_PIPELINE__CAMERA_MODEL_HPP_
