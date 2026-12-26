#include "perception_pipeline/target_detector.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include "perception_pipeline/depth_utils.hpp"

namespace perception_pipeline {

TargetDetector::TargetDetector(double cube_size_m,
                               double aruco_marker_size_m,
                               double min_contour_area_px)
    : cube_size_m_(cube_size_m),
      aruco_marker_size_m_(aruco_marker_size_m),
      min_contour_area_px_(min_contour_area_px) {
  aruco_dict_ = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_4X4_50);
  aruco_params_ = cv::aruco::DetectorParameters::create();
  aruco_params_->cornerRefinementMethod = cv::aruco::CORNER_REFINE_SUBPIX;
  aruco_params_->adaptiveThreshConstant = 35.0;
  aruco_params_->adaptiveThreshConstant = 35.0;
}

Eigen::Quaterniond TargetDetector::rvecToQuaternion(const cv::Vec3d& rvec) {
  cv::Mat R_cv;
  cv::Rodrigues(rvec, R_cv);

  Eigen::Matrix3d R_eig;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      R_eig(r, c) = R_cv.at<double>(r, c);
    }
  }

  Eigen::Quaterniond q(R_eig);
  q.normalize();
  return q;
}

std::vector<DetectedTarget> TargetDetector::detectCubes(
    const cv::Mat& bgr,
    const cv::Mat& depth,
    const CameraModel& camera_model,
    cv::Mat& debug_img) const {
  std::vector<DetectedTarget> results;
  if (bgr.empty() || depth.empty() || !camera_model.isLoaded()) {
    return results;
  }

  // 1. Convert BGR -> HSV once for all color classes
  cv::Mat hsv;
  cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);

  struct ColorSpec {
    std::string name;
    cv::Scalar lower1, upper1;
    bool dual_range;
    cv::Scalar lower2, upper2;
    cv::Scalar draw_bgr;
  };

  const std::vector<ColorSpec> specs = {
      {"red_cube",
       cv::Scalar(0, 100, 60), cv::Scalar(10, 255, 255),
       true,
       cv::Scalar(170, 100, 60), cv::Scalar(179, 255, 255),
       cv::Scalar(0, 0, 255)},
      {"green_cube",
       cv::Scalar(40, 100, 60), cv::Scalar(85, 255, 255),
       false,
       cv::Scalar(), cv::Scalar(),
       cv::Scalar(0, 220, 0)},
      {"blue_cube",
       cv::Scalar(100, 100, 60), cv::Scalar(135, 255, 255),
       false,
       cv::Scalar(), cv::Scalar(),
       cv::Scalar(255, 140, 0)},
  };

  // Reusable 5x5 elliptical kernel for morphological cleanup
  const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));

  for (const auto& spec : specs) {
    cv::Mat mask;
    cv::inRange(hsv, spec.lower1, spec.upper1, mask);
    if (spec.dual_range) {
      cv::Mat mask2;
      cv::inRange(hsv, spec.lower2, spec.upper2, mask2);
      cv::bitwise_or(mask, mask2, mask);
    }

    // Remove noise speckles (open) and fill interior holes (close)
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel);
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    // Select the largest valid contour for this color
    double best_area = 0.0;
    int best_idx = -1;
    for (size_t i = 0; i < contours.size(); ++i) {
      const double area = cv::contourArea(contours[i]);
      if (area >= min_contour_area_px_ && area > best_area) {
        best_area = area;
        best_idx = static_cast<int>(i);
      }
    }
    if (best_idx < 0) {
      continue;
    }

    const auto& contour = contours[static_cast<size_t>(best_idx)];
    const cv::Moments m = cv::moments(contour);
    if (m.m00 < 1e-6) {
      continue;
    }

    const double u_c = m.m10 / m.m00;
    const double v_c = m.m01 / m.m00;

    // Sample median front-surface depth in a 7x7 patch around the centroid
    const double z_surface = sampleMedianDepth(
        depth, static_cast<int>(std::round(u_c)), static_cast<int>(std::round(v_c)), 3);
    if (!std::isfinite(z_surface)) {
      continue;
    }

    // Offset from front face to geometric center of the cube
    const double z_center = z_surface + 0.5 * cube_size_m_;
    const cv::Point3d pt_opt = camera_model.backProject(u_c, v_c, z_center);

    DetectedTarget target;
    target.name = spec.name;
    target.type = "cube";
    target.position_opt = pt_opt;
    target.orientation_opt = Eigen::Quaterniond::Identity();
    target.bbox = cv::boundingRect(contour);
    target.center_px = cv::Point2d(u_c, v_c);
    results.push_back(target);

    // Draw debug overlay: bounding box, centroid, and 3D coordinates
    if (!debug_img.empty()) {
      cv::rectangle(debug_img, target.bbox, spec.draw_bgr, 2);
      cv::circle(debug_img, cv::Point(static_cast<int>(u_c), static_cast<int>(v_c)),
                 4, spec.draw_bgr, -1);

      std::ostringstream lbl;
      lbl << std::fixed << std::setprecision(2)
          << spec.name << " Z=" << pt_opt.z << "m";
      cv::putText(debug_img, lbl.str(),
                  cv::Point(target.bbox.x, std::max(15, target.bbox.y - 6)),
                  cv::FONT_HERSHEY_SIMPLEX, 0.45, spec.draw_bgr, 2);
    }
  }

  return results;
}

std::vector<DetectedTarget> TargetDetector::detectAruco(
    const cv::Mat& bgr,
    const CameraModel& camera_model,
    cv::Mat& debug_img) const {
  std::vector<DetectedTarget> results;
  if (bgr.empty() || !camera_model.isLoaded()) {
    return results;
  }

  std::vector<int> ids;
  std::vector<std::vector<cv::Point2f>> corners;
  cv::aruco::detectMarkers(bgr, aruco_dict_, corners, ids, aruco_params_);

  if (ids.empty()) {
    return results;
  }

  // 3D coordinates of the 4 planar marker corners in the marker's local frame
  // Clockwise starting top-left (required by cv::SOLVEPNP_IPPE_SQUARE)
  const float half = static_cast<float>(aruco_marker_size_m_ * 0.5);
  const std::vector<cv::Point3f> obj_pts = {
      {-half,  half, 0.0f},  // Top-Left
      { half,  half, 0.0f},  // Top-Right
      { half, -half, 0.0f},  // Bottom-Right
      {-half, -half, 0.0f},  // Bottom-Left
  };

  if (!debug_img.empty()) {
    cv::aruco::drawDetectedMarkers(debug_img, corners, ids);
  }

  for (size_t i = 0; i < ids.size(); ++i) {
    cv::Vec3d rvec(0.0, 0.0, 0.0);
    cv::Vec3d tvec(0.0, 0.0, 0.0);

    const bool ok = cv::solvePnP(
        obj_pts, corners[i],
        camera_model.cameraMatrix(), camera_model.distCoeffs(),
        rvec, tvec, false, cv::SOLVEPNP_IPPE_SQUARE);
    if (!ok) {
      continue;
    }

    // Compute RMS reprojection error across all 4 corners
    std::vector<cv::Point2f> reprojected;
    cv::projectPoints(obj_pts, rvec, tvec,
                      camera_model.cameraMatrix(), camera_model.distCoeffs(),
                      reprojected);
    double sq_err_sum = 0.0;
    for (size_t k = 0; k < 4; ++k) {
      const cv::Point2f diff = corners[i][k] - reprojected[k];
      sq_err_sum += static_cast<double>(diff.x * diff.x + diff.y * diff.y);
    }
    const double rms_err_px = std::sqrt(sq_err_sum / 4.0);

    // 2D center as average of the 4 corners
    cv::Point2d center(0.0, 0.0);
    for (const auto& c : corners[i]) {
      center.x += c.x;
      center.y += c.y;
    }
    center *= 0.25;

    DetectedTarget target;
    target.name = "aruco_" + std::to_string(ids[i]);
    target.type = "aruco";
    target.position_opt = cv::Point3d(tvec[0], tvec[1], tvec[2]);
    target.orientation_opt = rvecToQuaternion(rvec);
    target.rvec = rvec;
    target.tvec = tvec;
    target.bbox = cv::boundingRect(corners[i]);
    target.center_px = center;
    target.reprojection_err_px = rms_err_px;
    results.push_back(target);

    if (!debug_img.empty()) {
      cv::drawFrameAxes(debug_img,
                        camera_model.cameraMatrix(), camera_model.distCoeffs(),
                        rvec, tvec, static_cast<float>(aruco_marker_size_m_ * 0.6));

      std::ostringstream lbl;
      lbl << std::fixed << std::setprecision(2)
          << target.name << " Z=" << tvec[2] << "m";
      cv::putText(debug_img, lbl.str(),
                  cv::Point(target.bbox.x, std::max(15, target.bbox.y - 8)),
                  cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(0, 255, 255), 2);
    }
  }

  return results;
}

std::vector<DetectedTarget> TargetDetector::detectAll(
    const cv::Mat& bgr,
    const cv::Mat& depth,
    const CameraModel& camera_model,
    cv::Mat& debug_img) const {
  auto targets = detectCubes(bgr, depth, camera_model, debug_img);
  auto markers = detectAruco(bgr, camera_model, debug_img);
  targets.insert(targets.end(), markers.begin(), markers.end());
  return targets;
}

}  // namespace perception_pipeline
