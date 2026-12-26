#include "perception_pipeline/camera_model.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>
#include <opencv2/calib3d.hpp>

namespace perception_pipeline {

bool CameraModel::loadFromYaml(const std::string& yaml_path) {
  cv::FileStorage fs(yaml_path, cv::FileStorage::READ);
  if (!fs.isOpened()) {
    return false;
  }

  int w = 0;
  int h = 0;
  double baseline = 0.050;
  cv::Mat K;
  cv::Mat D;

  fs["image_width"] >> w;
  fs["image_height"] >> h;
  fs["camera_matrix"] >> K;
  fs["distortion_coefficients"] >> D;
  if (!fs["stereo_baseline_m"].empty()) {
    fs["stereo_baseline_m"] >> baseline;
  }
  fs.release();

  if (K.rows != 3 || K.cols != 3 || D.empty()) {
    return false;
  }

  setParameters(w, h, K, D, baseline);
  return true;
}

void CameraModel::setParameters(int width, int height,
                                const cv::Mat& camera_matrix,
                                const cv::Mat& dist_coeffs,
                                double stereo_baseline_m) {
  width_ = width;
  height_ = height;
  stereo_baseline_m_ = stereo_baseline_m;
  camera_matrix.convertTo(camera_matrix_, CV_64FC1);
  dist_coeffs.convertTo(dist_coeffs_, CV_64FC1);
  loaded_ = true;
}

cv::Point2d CameraModel::projectPoint(const cv::Point3d& pt_optical) const {
  if (!loaded_ || pt_optical.z <= 1e-9) {
    throw std::runtime_error("CameraModel::projectPoint: invalid model or Z <= 0");
  }

  // Use OpenCV's full projection model (intrinsics + radial/tangential distortion)
  std::vector<cv::Point3d> obj_pts = {pt_optical};
  std::vector<cv::Point2d> img_pts;
  cv::Mat rvec = cv::Mat::zeros(3, 1, CV_64FC1);
  cv::Mat tvec = cv::Mat::zeros(3, 1, CV_64FC1);

  cv::projectPoints(obj_pts, rvec, tvec, camera_matrix_, dist_coeffs_, img_pts);
  return img_pts.front();
}

cv::Point3d CameraModel::backProject(double u, double v, double depth_m) const {
  if (!loaded_ || !std::isfinite(depth_m) || depth_m <= 0.0) {
    throw std::runtime_error("CameraModel::backProject: invalid model or depth");
  }

  // cv::undistortPoints removes lens distortion and converts pixel (u, v)
  // into normalized image coordinates (x_n, y_n) on the Z = 1 plane.
  std::vector<cv::Point2d> src = {cv::Point2d(u, v)};
  std::vector<cv::Point2d> normalized;
  cv::undistortPoints(src, normalized, camera_matrix_, dist_coeffs_);

  const double x_n = normalized.front().x;
  const double y_n = normalized.front().y;

  return cv::Point3d(x_n * depth_m, y_n * depth_m, depth_m);
}

double CameraModel::disparityToDepth(double disparity_px) const {
  if (!loaded_ || disparity_px <= 1e-9) {
    throw std::runtime_error("CameraModel::disparityToDepth: disparity must be > 0");
  }
  return (fx() * stereo_baseline_m_) / disparity_px;
}

double CameraModel::depthToDisparity(double depth_m) const {
  if (!loaded_ || depth_m <= 1e-9) {
    throw std::runtime_error("CameraModel::depthToDisparity: depth must be > 0");
  }
  return (fx() * stereo_baseline_m_) / depth_m;
}

double CameraModel::stereoDepthError(double depth_m, double disparity_err_px) const {
  if (!loaded_ || depth_m <= 0.0) {
    throw std::runtime_error("CameraModel::stereoDepthError: invalid depth");
  }
  return (depth_m * depth_m * disparity_err_px) / (fx() * stereo_baseline_m_);
}

}  // namespace perception_pipeline
