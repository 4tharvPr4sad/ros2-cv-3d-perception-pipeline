#include <algorithm>
#include <cmath>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>

#include "ament_index_cpp/get_package_share_directory.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "perception_pipeline/camera_model.hpp"

class CalibrationVerifierNode : public rclcpp::Node {
public:
  CalibrationVerifierNode() : Node("calibration_verifier_node") {
    const std::string default_yaml =
        ament_index_cpp::get_package_share_directory("perception_pipeline") +
        "/config/camera_calibration.yaml";
    const std::string yaml_path =
        this->declare_parameter<std::string>("calibration_yaml", default_yaml);

    if (!camera_model_.loadFromYaml(yaml_path)) {
      RCLCPP_FATAL(this->get_logger(), "Failed to load calibration YAML: %s", yaml_path.c_str());
      throw std::runtime_error("Calibration YAML load failed");
    }

    RCLCPP_INFO(this->get_logger(),
                "Loaded YAML: %s (%dx%d, fx=%.3f, fy=%.3f, cx=%.1f, cy=%.1f, B=%.3fm)",
                yaml_path.c_str(), camera_model_.width(), camera_model_.height(),
                camera_model_.fx(), camera_model_.fy(),
                camera_model_.cx(), camera_model_.cy(),
                camera_model_.stereoBaseline());

    sub_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
        "/camera/camera_info", 10,
        std::bind(&CalibrationVerifierNode::cameraInfoCallback, this, std::placeholders::_1));
  }

private:
  void cameraInfoCallback(const sensor_msgs::msg::CameraInfo::SharedPtr msg) {
    if (verified_) {
      return;
    }
    verified_ = true;

    // 1. Compare YAML K matrix vs live /camera/camera_info K matrix
    double max_k_err = 0.0;
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        const double yaml_val = camera_model_.cameraMatrix().at<double>(r, c);
        const double topic_val = msg->k[r * 3 + c];
        max_k_err = std::max(max_k_err, std::abs(yaml_val - topic_val));
      }
    }

    // 2. Compare YAML distortion D vs live /camera/camera_info D
    double max_d_err = 0.0;
    const size_t n_d = std::min<size_t>(msg->d.size(), 5);
    for (size_t i = 0; i < n_d; ++i) {
      const double yaml_val = camera_model_.distCoeffs().at<double>(0, static_cast<int>(i));
      max_d_err = std::max(max_d_err, std::abs(yaml_val - msg->d[i]));
    }

    const bool dims_ok = (static_cast<int>(msg->width) == camera_model_.width()) &&
                         (static_cast<int>(msg->height) == camera_model_.height());
    const bool k_ok = max_k_err < 1e-4;
    const bool d_ok = max_d_err < 1e-6;

    RCLCPP_INFO(this->get_logger(), "=== YAML vs /camera/camera_info Verification ===");
    RCLCPP_INFO(this->get_logger(), "Frame ID       : %s", msg->header.frame_id.c_str());
    RCLCPP_INFO(this->get_logger(), "Resolution     : %ux%u [%s]",
                msg->width, msg->height, dims_ok ? "PASS" : "FAIL");
    RCLCPP_INFO(this->get_logger(), "Max |dK| error : %.8f px [%s]",
                max_k_err, k_ok ? "PASS" : "FAIL");
    RCLCPP_INFO(this->get_logger(), "Max |dD| error : %.8f    [%s]",
                max_d_err, d_ok ? "PASS" : "FAIL");

    // 3. Analytical Geometry Check on aruco_0
    // Camera in map: (0.15, 0.00, 0.50); aruco_0 in map: (1.60, 0.35, 0.55)
    // In camera_optical_frame (+X right=-Y_map, +Y down=-Z_map, +Z forward=+X_map):
    const cv::Point3d aruco0_gt_opt(-0.35, -0.05, 1.45);
    const cv::Point2d px = camera_model_.projectPoint(aruco0_gt_opt);
    const cv::Point3d recovered = camera_model_.backProject(px.x, px.y, aruco0_gt_opt.z);
    const double roundtrip_err = cv::norm(recovered - aruco0_gt_opt);

    // 4. Stereo Disparity-to-Depth Check for Z = 1.45 m and Z = 4.00 m
    const double disp_near = camera_model_.depthToDisparity(aruco0_gt_opt.z);
    const double z_recovered = camera_model_.disparityToDepth(disp_near);
    const double err_1_45m = camera_model_.stereoDepthError(1.45, 0.5);
    const double err_4_00m = camera_model_.stereoDepthError(4.00, 0.5);

    RCLCPP_INFO(this->get_logger(), "=== Geometry & Stereo Math Check (aruco_0) ===");
    RCLCPP_INFO(this->get_logger(), "GT Optical Pt  : (%.3f, %.3f, %.3f) m",
                aruco0_gt_opt.x, aruco0_gt_opt.y, aruco0_gt_opt.z);
    RCLCPP_INFO(this->get_logger(), "Projected px   : (u=%.2f, v=%.2f) px", px.x, px.y);
    RCLCPP_INFO(this->get_logger(), "Back-proj err  : %.9f m [%s]",
                roundtrip_err, (roundtrip_err < 1e-9) ? "PASS" : "FAIL");
    RCLCPP_INFO(this->get_logger(), "Stereo disp    : d=%.2f px -> Z=%.4f m (B=%.3fm)",
                disp_near, z_recovered, camera_model_.stereoBaseline());
    RCLCPP_INFO(this->get_logger(), "Depth err (0.5px disp err): @1.45m = %.4fm | @4.00m = %.4fm",
                err_1_45m, err_4_00m);

    rclcpp::shutdown();
  }

  perception_pipeline::CameraModel camera_model_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr sub_;
  bool verified_{false};
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<CalibrationVerifierNode>());
  rclcpp::shutdown();
  return 0;
}
