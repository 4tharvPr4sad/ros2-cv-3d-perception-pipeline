#include <algorithm>
#include <cmath>
#include <iomanip>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <cv_bridge/cv_bridge.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <tf2/exceptions.h>
#include <tf2/time.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_broadcaster.h>
#include <tf2_ros/transform_listener.h>
#include <visualization_msgs/msg/marker.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include "perception_pipeline/camera_model.hpp"
#include "perception_pipeline/depth_utils.hpp"
#include "perception_pipeline/target_detector.hpp"

class PerceptionNode : public rclcpp::Node {
public:
  PerceptionNode() : Node("perception_node") {
    target_frame_ = this->declare_parameter<std::string>("target_frame", "map");
    cube_size_m_ = this->declare_parameter<double>("cube_size_m", 0.20);
    aruco_marker_size_m_ = this->declare_parameter<double>("aruco_marker_size_m", 0.20);
    aruco_board_size_m_ = this->declare_parameter<double>("aruco_board_size_m", 0.24);

    detector_ = std::make_unique<perception_pipeline::TargetDetector>(
        cube_size_m_, aruco_marker_size_m_);

    // Known Gazebo world ground-truth positions in map frame for live error verification
    // (ArUco X is front surface: center 1.60/2.10 minus half board thickness 0.005 m)
    ground_truth_map_ = {
        {"red_cube",   {2.000,  0.550, 0.100}},
        {"green_cube", {2.500, -0.500, 0.100}},
        {"blue_cube",  {1.800, -0.150, 0.100}},
        {"aruco_0",    {1.595,  0.350, 0.550}},
        {"aruco_1",    {2.095, -0.350, 0.600}},
    };

    // 1. TF2 Buffer, Listener, and Broadcaster
    tf_buffer_ = std::make_unique<tf2_ros::Buffer>(this->get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);
    tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);

    // 2. Synchronized RGB + Depth + CameraInfo subscribers
    rgb_sub_.subscribe(this, "/camera/image", rmw_qos_profile_default);
    depth_sub_.subscribe(this, "/camera/depth_image", rmw_qos_profile_default);
    info_sub_.subscribe(this, "/camera/camera_info", rmw_qos_profile_default);

    sync_ = std::make_shared<Synchronizer>(SyncPolicy(10), rgb_sub_, depth_sub_, info_sub_);
    sync_->setMaxIntervalDuration(rclcpp::Duration::from_seconds(0.05));
    sync_->registerCallback(
        std::bind(&PerceptionNode::syncedCallback, this,
                  std::placeholders::_1, std::placeholders::_2, std::placeholders::_3));

    // 3. Publishers for RViz2 visualization
    markers_pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>(
        "/perception/markers", 10);
    debug_rgb_pub_ = this->create_publisher<sensor_msgs::msg::Image>(
        "/perception/debug_image", 10);
    debug_depth_pub_ = this->create_publisher<sensor_msgs::msg::Image>(
        "/perception/depth_colormap", 10);

    RCLCPP_INFO(this->get_logger(),
                "PerceptionNode started -> transforming detections into '%s' frame.",
                target_frame_.c_str());
  }

private:
  using ImageMsg = sensor_msgs::msg::Image;
  using InfoMsg = sensor_msgs::msg::CameraInfo;
  using SyncPolicy = message_filters::sync_policies::ApproximateTime<ImageMsg, ImageMsg, InfoMsg>;
  using Synchronizer = message_filters::Synchronizer<SyncPolicy>;

  struct GroundTruthPos {
    double x, y, z;
  };

  void syncedCallback(const ImageMsg::ConstSharedPtr& rgb_msg,
                      const ImageMsg::ConstSharedPtr& depth_msg,
                      const InfoMsg::ConstSharedPtr& info_msg) {
    // 1. Load CameraModel once from live CameraInfo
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

    // 2. Convert ROS images to OpenCV cv::Mat
    cv_bridge::CvImagePtr rgb_ptr;
    cv_bridge::CvImageConstPtr depth_ptr;
    try {
      rgb_ptr = cv_bridge::toCvCopy(rgb_msg, sensor_msgs::image_encodings::BGR8);
      depth_ptr = cv_bridge::toCvShare(depth_msg, depth_msg->encoding);
    } catch (const cv_bridge::Exception& e) {
      RCLCPP_ERROR(this->get_logger(), "cv_bridge error: %s", e.what());
      return;
    }

    // 3. Detect cubes (HSV + depth) and ArUco markers (solvePnP) in camera_optical_frame
    cv::Mat debug_img = rgb_ptr->image.clone();
    const auto targets =
        detector_->detectAll(rgb_ptr->image, depth_ptr->image, camera_model_, debug_img);

    const std::string optical_frame =
        info_msg->header.frame_id.empty() ? "camera_optical_frame" : info_msg->header.frame_id;

    // 4. Prepare RViz2 MarkerArray (start with DELETEALL to clear stale boxes)
    visualization_msgs::msg::MarkerArray marker_array;
    visualization_msgs::msg::Marker clear_marker;
    clear_marker.header.frame_id = target_frame_;
    clear_marker.header.stamp = rgb_msg->header.stamp;
    clear_marker.action = visualization_msgs::msg::Marker::DELETEALL;
    marker_array.markers.push_back(clear_marker);

    // Decide whether to print ground-truth error table this frame (every 2 sim seconds)
    const rclcpp::Time now = this->get_clock()->now();
    const bool should_log = !has_logged_ || ((now - last_log_time_).seconds() >= 2.0);
    if (should_log) {
      has_logged_ = true;
      last_log_time_ = now;
      RCLCPP_INFO(this->get_logger(),
                  "=== 3D Perception in '%s' Frame (%zu targets) ===",
                  target_frame_.c_str(), targets.size());
    }

    int marker_id = 0;
    for (const auto& t : targets) {
      // Build PoseStamped in camera_optical_frame
      geometry_msgs::msg::PoseStamped pose_opt;
      pose_opt.header.stamp = rgb_msg->header.stamp;
      pose_opt.header.frame_id = optical_frame;
      pose_opt.pose.position.x = t.position_opt.x;
      pose_opt.pose.position.y = t.position_opt.y;
      pose_opt.pose.position.z = t.position_opt.z;
      pose_opt.pose.orientation.x = t.orientation_opt.x();
      pose_opt.pose.orientation.y = t.orientation_opt.y();
      pose_opt.pose.orientation.z = t.orientation_opt.z();
      pose_opt.pose.orientation.w = t.orientation_opt.w();

      // Transform from camera_optical_frame -> map via TF2
      geometry_msgs::msg::PoseStamped pose_map;
      try {
        tf_buffer_->transform(pose_opt, pose_map, target_frame_, tf2::durationFromSec(0.1));
      } catch (const tf2::TransformException& ex) {
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                             "TF2 transform %s -> %s failed: %s",
                             optical_frame.c_str(), target_frame_.c_str(), ex.what());
        continue;
      }

      // Cubes are 3-DOF centroid detections; keep their map orientation upright
      if (t.type == "cube") {
        pose_map.pose.orientation.x = 0.0;
        pose_map.pose.orientation.y = 0.0;
        pose_map.pose.orientation.z = 0.0;
        pose_map.pose.orientation.w = 1.0;
      }

      // 5. Broadcast dynamic TF frame: map -> target_<name>
      geometry_msgs::msg::TransformStamped tf_msg;
      tf_msg.header.stamp = rgb_msg->header.stamp;
      tf_msg.header.frame_id = target_frame_;
      tf_msg.child_frame_id = "target_" + t.name;
      tf_msg.transform.translation.x = pose_map.pose.position.x;
      tf_msg.transform.translation.y = pose_map.pose.position.y;
      tf_msg.transform.translation.z = pose_map.pose.position.z;
      tf_msg.transform.rotation = pose_map.pose.orientation;
      tf_broadcaster_->sendTransform(tf_msg);

      // 6. Add RViz2 3D Bounding Box Marker + Floating Text Label
      marker_array.markers.push_back(createBoxMarker(t, pose_map, marker_id++));
      marker_array.markers.push_back(createTextMarker(t, pose_map, marker_id++));

      // 7. Ground-Truth Error Logging
      if (should_log) {
        const auto gt_it = ground_truth_map_.find(t.name);
        if (gt_it != ground_truth_map_.end()) {
          const double dx = pose_map.pose.position.x - gt_it->second.x;
          const double dy = pose_map.pose.position.y - gt_it->second.y;
          const double dz = pose_map.pose.position.z - gt_it->second.z;
          const double err_3d = std::sqrt(dx * dx + dy * dy + dz * dz);
          RCLCPP_INFO(this->get_logger(),
                      "  %-10s | est=(%+.3f, %+.3f, %+.3f) | gt=(%+.3f, %+.3f, %+.3f) | err=%.3f m",
                      t.name.c_str(),
                      pose_map.pose.position.x, pose_map.pose.position.y, pose_map.pose.position.z,
                      gt_it->second.x, gt_it->second.y, gt_it->second.z, err_3d);
        } else {
          RCLCPP_INFO(this->get_logger(),
                      "  %-10s | est=(%+.3f, %+.3f, %+.3f)",
                      t.name.c_str(),
                      pose_map.pose.position.x, pose_map.pose.position.y, pose_map.pose.position.z);
        }
      }
    }

    // 8. Publish MarkerArray, Debug RGB, and Colorized Depth
    markers_pub_->publish(marker_array);

    auto rgb_out =
        cv_bridge::CvImage(rgb_msg->header, sensor_msgs::image_encodings::BGR8, debug_img)
            .toImageMsg();
    debug_rgb_pub_->publish(*rgb_out);

    cv::Mat depth_vis = perception_pipeline::colorizeDepth(depth_ptr->image, 0.2, 5.0);
    if (!depth_vis.empty()) {
      auto depth_out =
          cv_bridge::CvImage(depth_msg->header, sensor_msgs::image_encodings::BGR8, depth_vis)
              .toImageMsg();
      debug_depth_pub_->publish(*depth_out);
    }
  }

  visualization_msgs::msg::Marker createBoxMarker(
      const perception_pipeline::DetectedTarget& target,
      const geometry_msgs::msg::PoseStamped& pose_map,
      int id) const {
    visualization_msgs::msg::Marker m;
    m.header = pose_map.header;
    m.ns = "bounding_boxes";
    m.id = id;
    m.type = visualization_msgs::msg::Marker::CUBE;
    m.action = visualization_msgs::msg::Marker::ADD;
    m.pose = pose_map.pose;

    if (target.type == "cube") {
      m.scale.x = cube_size_m_;
      m.scale.y = cube_size_m_;
      m.scale.z = cube_size_m_;
    } else {
      // In ArUco local frame: +X is width, +Y is height, +Z is normal (thickness)
      m.scale.x = aruco_board_size_m_;
      m.scale.y = aruco_board_size_m_;
      m.scale.z = 0.015;
    }

    // Color-code each bounding box to match its physical target
    m.color.a = 0.40f;
    if (target.name == "red_cube") {
      m.color.r = 1.0f; m.color.g = 0.15f; m.color.b = 0.15f;
    } else if (target.name == "green_cube") {
      m.color.r = 0.15f; m.color.g = 0.90f; m.color.b = 0.20f;
    } else if (target.name == "blue_cube") {
      m.color.r = 0.15f; m.color.g = 0.45f; m.color.b = 1.0f;
    } else {
      m.color.r = 1.0f; m.color.g = 0.85f; m.color.b = 0.10f;  // Yellow for ArUco
    }
    return m;
  }

  visualization_msgs::msg::Marker createTextMarker(
      const perception_pipeline::DetectedTarget& target,
      const geometry_msgs::msg::PoseStamped& pose_map,
      int id) const {
    visualization_msgs::msg::Marker m;
    m.header = pose_map.header;
    m.ns = "labels";
    m.id = id;
    m.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
    m.action = visualization_msgs::msg::Marker::ADD;
    m.pose.position = pose_map.pose.position;
    m.pose.position.z += (target.type == "cube") ? (cube_size_m_ * 0.85) : 0.20;
    m.pose.orientation.w = 1.0;

    std::ostringstream ss;
    ss << std::fixed << std::setprecision(2)
       << target.name << "\n("
       << pose_map.pose.position.x << ", "
       << pose_map.pose.position.y << ", "
       << pose_map.pose.position.z << ")";
    m.text = ss.str();

    m.scale.z = 0.06;  // Text height in meters
    m.color.r = 1.0f;
    m.color.g = 1.0f;
    m.color.b = 1.0f;
    m.color.a = 1.0f;
    return m;
  }

  std::string target_frame_;
  double cube_size_m_{0.20};
  double aruco_marker_size_m_{0.20};
  double aruco_board_size_m_{0.24};
  std::map<std::string, GroundTruthPos> ground_truth_map_;

  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;

  message_filters::Subscriber<ImageMsg> rgb_sub_;
  message_filters::Subscriber<ImageMsg> depth_sub_;
  message_filters::Subscriber<InfoMsg> info_sub_;
  std::shared_ptr<Synchronizer> sync_;

  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr markers_pub_;
  rclcpp::Publisher<ImageMsg>::SharedPtr debug_rgb_pub_;
  rclcpp::Publisher<ImageMsg>::SharedPtr debug_depth_pub_;

  perception_pipeline::CameraModel camera_model_;
  std::unique_ptr<perception_pipeline::TargetDetector> detector_;
  bool has_logged_{false};
  rclcpp::Time last_log_time_{0, 0, RCL_ROS_TIME};
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<PerceptionNode>());
  rclcpp::shutdown();
  return 0;
}
