#ifndef PERCEPTION_PIPELINE__TARGET_DETECTOR_HPP_
#define PERCEPTION_PIPELINE__TARGET_DETECTOR_HPP_

#include <string>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <opencv2/aruco.hpp>
#include <opencv2/core.hpp>

#include "perception_pipeline/camera_model.hpp"

namespace perception_pipeline {

struct DetectedTarget {
  std::string name;                  // e.g., "red_cube", "aruco_0"
  std::string type;                  // "cube" or "aruco"
  cv::Point3d position_opt;          // 3D position in camera_optical_frame (m)
  Eigen::Quaterniond orientation_opt{Eigen::Quaterniond::Identity()};
  cv::Vec3d rvec{0.0, 0.0, 0.0};     // Rodrigues vector (valid for ArUco)
  cv::Vec3d tvec{0.0, 0.0, 0.0};     // Translation vector (valid for ArUco)
  cv::Rect bbox;                     // 2D pixel bounding box
  cv::Point2d center_px;             // 2D centroid in pixels
  double reprojection_err_px{0.0};   // RMS PnP reprojection error (ArUco)
};

class TargetDetector {
public:
  explicit TargetDetector(double cube_size_m = 0.20,
                          double aruco_marker_size_m = 0.20,
                          double min_contour_area_px = 300.0);

  // Convert an OpenCV 3x1 Rodrigues vector (CV_64FC1) to a normalized Eigen quaternion.
  static Eigen::Quaterniond rvecToQuaternion(const cv::Vec3d& rvec);

  // Detect red, green, and blue cubes via HSV segmentation + contours + depth back-projection.
  std::vector<DetectedTarget> detectCubes(const cv::Mat& bgr,
                                          const cv::Mat& depth,
                                          const CameraModel& camera_model,
                                          cv::Mat& debug_img) const;

  // Detect DICT_4X4_50 ArUco markers and compute 6-DOF pose via cv::solvePnP (IPPE_SQUARE).
  std::vector<DetectedTarget> detectAruco(const cv::Mat& bgr,
                                          const CameraModel& camera_model,
                                          cv::Mat& debug_img) const;

  // Run both detectors and return all targets in camera_optical_frame.
  std::vector<DetectedTarget> detectAll(const cv::Mat& bgr,
                                        const cv::Mat& depth,
                                        const CameraModel& camera_model,
                                        cv::Mat& debug_img) const;

private:
  double cube_size_m_;
  double aruco_marker_size_m_;
  double min_contour_area_px_;
  cv::Ptr<cv::aruco::Dictionary> aruco_dict_;
  cv::Ptr<cv::aruco::DetectorParameters> aruco_params_;
};

}  // namespace perception_pipeline

#endif  // PERCEPTION_PIPELINE__TARGET_DETECTOR_HPP_
