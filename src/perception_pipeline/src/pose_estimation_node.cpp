#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include <cv_bridge/cv_bridge.hpp>
#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>

#include "perception_pipeline/camera_model.hpp"
#include "perception_pipeline/target_detector.hpp"

class PoseEstimationNode : public rclcpp::Node {
public:
  PoseEstimationNode() : Node("pose_estimation_node") {
    const double cube_size = this->declare_parameter<double>("cube_size_m", 0.20);
    const double marker_size = this->declare_parameter<double>("aruco_marker_size_m", 0.20);
    detector_ = std::make_unique<perception_pipeline::TargetDetector>(cube_size, marker_size);

    rgb_sub_.subscribe(this, "/camera/image", rmw_qos_profile_default);
    depth_sub_.subscribe(this, "/camera/depth_image", rmw_qos_profile_default);
    info_sub_.subscribe(this, "/camera/camera_info", rmw_qos_profile_default);

    sync_ = std::make_shared<Synchronizer>(SyncPolicy(10), rgb_sub_, depth_sub_, info_sub_);
    sync_->setMaxIntervalDuration(rclcpp::Duration::from_seconds(0.05));
    sync_->registerCallback(
        std::bind(&PoseEstimationNode::syncedCallback, this,
                  std::placeholders::_1, std::placeholders::_2, std::placeholders::_3));

    debug_pub_ = this->create_publisher<sensor_msgs::msg::Image>("/perception/debug_image", 10);

    RCLCPP_INFO(this->get_logger(),
                "PoseEstimationNode started (cube=%.2fm, aruco=%.2fm).",
                cube_size, marker_size);
  }

private:
  using ImageMsg = sensor_msgs::msg::Image;
  using InfoMsg = sensor_msgs::msg::CameraInfo;
  using SyncPolicy = message_filters::sync_policies::ApproximateTime<ImageMsg, ImageMsg, InfoMsg>;
  using Synchronizer = message_filters::Synchronizer<SyncPolicy>;

  void syncedCallback(const ImageMsg::ConstSharedPtr& rgb_msg,
                      const ImageMsg::ConstSharedPtr& depth_msg,
                      const InfoMsg::ConstSharedPtr& info_msg) {
    if (!camera_model_.isLoaded()) {
      cv::Mat K(3, 3, CV_64FC1);
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          K.at<double>(r, c) = info_msg->k[r * 3 + c];
        }
      }
      cv::Mat D = cv::Mat::zeros(1, 5, CV_64FC1);
      const size_t n_d = std::min<size_t>(info_msg->d.size(), 5);
      for (size_t i = 0; i < n_d; ++i) {
        D.at<double>(0, static_cast<int>(i)) = info_msg->d[i];
      }
      camera_model_.setParameters(static_cast<int>(info_msg->width),
                                  static_cast<int>(info_msg->height), K, D);
    }

    cv_bridge::CvImagePtr rgb_ptr;
    cv_bridge::CvImageConstPtr depth_ptr;
    try {
      rgb_ptr = cv_bridge::toCvCopy(rgb_msg, sensor_msgs::image_encodings::BGR8);
      depth_ptr = cv_bridge::toCvShare(depth_msg, depth_msg->encoding);
    } catch (const cv_bridge::Exception& e) {
      RCLCPP_ERROR(this->get_logger(), "cv_bridge error: %s", e.what());
      return;
    }

    cv::Mat debug_img = rgb_ptr->image.clone();
    const auto targets =
        detector_->detectAll(rgb_ptr->image, depth_ptr->image, camera_model_, debug_img);

    // Log detected optical-frame poses once every 2 simulation seconds
    const rclcpp::Time now = this->get_clock()->now();
    if ((now - last_log_time_).seconds() >= 2.0) {
      last_log_time_ = now;
      RCLCPP_INFO(this->get_logger(), "=== Detected %zu Targets (camera_optical_frame) ===",
                  targets.size());

      Eigen::Quaterniond q_aruco0, q_aruco1;
      bool has_a0 = false, has_a1 = false;

      for (const auto& t : targets) {
        if (t.type == "aruco") {
          RCLCPP_INFO(this->get_logger(),
                      "  %-10s | pos=(%+.3f, %+.3f, %+.3f)m | "
                      "quat=(%+.3f, %+.3f, %+.3f, %+.3f) | reproj=%.3f px",
                      t.name.c_str(),
                      t.position_opt.x, t.position_opt.y, t.position_opt.z,
                      t.orientation_opt.x(), t.orientation_opt.y(),
                      t.orientation_opt.z(), t.orientation_opt.w(),
                      t.reprojection_err_px);
          if (t.name == "aruco_0") { q_aruco0 = t.orientation_opt; has_a0 = true; }
          if (t.name == "aruco_1") { q_aruco1 = t.orientation_opt; has_a1 = true; }
        } else {
          RCLCPP_INFO(this->get_logger(),
                      "  %-10s | pos=(%+.3f, %+.3f, %+.3f)m | centroid=(%.1f, %.1f)px",
                      t.name.c_str(),
                      t.position_opt.x, t.position_opt.y, t.position_opt.z,
                      t.center_px.x, t.center_px.y);
        }
      }

      if (has_a0 && has_a1) {
        // Geodesic angular distance between aruco_0 and aruco_1 orientations
        const double rel_deg = q_aruco0.angularDistance(q_aruco1) * 180.0 / M_PI;
        RCLCPP_INFO(this->get_logger(),
                    "  [6-DOF Check] Relative angle aruco_0 <-> aruco_1: %.2f deg (GT: 20.05 deg)",
                    rel_deg);
      }
    }

    auto out_msg =
        cv_bridge::CvImage(rgb_msg->header, sensor_msgs::image_encodings::BGR8, debug_img)
            .toImageMsg();
    debug_pub_->publish(*out_msg);
  }

  message_filters::Subscriber<ImageMsg> rgb_sub_;
  message_filters::Subscriber<ImageMsg> depth_sub_;
  message_filters::Subscriber<InfoMsg> info_sub_;
  std::shared_ptr<Synchronizer> sync_;
  rclcpp::Publisher<ImageMsg>::SharedPtr debug_pub_;

  perception_pipeline::CameraModel camera_model_;
  std::unique_ptr<perception_pipeline::TargetDetector> detector_;
  rclcpp::Time last_log_time_{0, 0, RCL_ROS_TIME};
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<PoseEstimationNode>());
  rclcpp::shutdown();
  return 0;
}
