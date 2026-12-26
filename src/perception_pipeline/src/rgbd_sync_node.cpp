#include <algorithm>
#include <cmath>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>

#include <cv_bridge/cv_bridge.hpp>
#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>
#include <opencv2/imgproc.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>

#include "perception_pipeline/camera_model.hpp"
#include "perception_pipeline/depth_utils.hpp"

class RgbdSyncNode : public rclcpp::Node {
public:
  RgbdSyncNode() : Node("rgbd_sync_node") {
    const int queue_size = this->declare_parameter<int>("sync_queue_size", 10);
    const double slop_sec = this->declare_parameter<double>("sync_slop_sec", 0.05);

    // 1. Initialize message_filters subscribers with Reliable QoS matching ros_gz_bridge
    rgb_sub_.subscribe(this, "/camera/image", rmw_qos_profile_default);
    depth_sub_.subscribe(this, "/camera/depth_image", rmw_qos_profile_default);
    info_sub_.subscribe(this, "/camera/camera_info", rmw_qos_profile_default);

    // 2. Bind ApproximateTime synchronizer across all three topics
    sync_ = std::make_shared<Synchronizer>(SyncPolicy(queue_size), rgb_sub_, depth_sub_, info_sub_);
    sync_->setMaxIntervalDuration(rclcpp::Duration::from_seconds(slop_sec));
    sync_->registerCallback(
        std::bind(&RgbdSyncNode::syncedCallback, this,
                  std::placeholders::_1, std::placeholders::_2, std::placeholders::_3));

    // 3. Publishers for RViz2 visual debugging
    debug_rgb_pub_ = this->create_publisher<sensor_msgs::msg::Image>("/perception/debug_image", 10);
    debug_depth_pub_ = this->create_publisher<sensor_msgs::msg::Image>("/perception/depth_colormap", 10);

    RCLCPP_INFO(this->get_logger(),
                "RgbdSyncNode started (queue=%d, max_slop=%.3fs). Waiting for synchronized streams...",
                queue_size, slop_sec);
  }

private:
  using ImageMsg = sensor_msgs::msg::Image;
  using InfoMsg = sensor_msgs::msg::CameraInfo;
  using SyncPolicy = message_filters::sync_policies::ApproximateTime<ImageMsg, ImageMsg, InfoMsg>;
  using Synchronizer = message_filters::Synchronizer<SyncPolicy>;

  void syncedCallback(const ImageMsg::ConstSharedPtr& rgb_msg,
                      const ImageMsg::ConstSharedPtr& depth_msg,
                      const InfoMsg::ConstSharedPtr& info_msg) {
    // 1. Measure timestamp skew across the synchronized triplet
    const double t_rgb = rclcpp::Time(rgb_msg->header.stamp).seconds();
    const double t_depth = rclcpp::Time(depth_msg->header.stamp).seconds();
    const double t_info = rclcpp::Time(info_msg->header.stamp).seconds();
    const double max_skew_ms =
        std::max(std::abs(t_rgb - t_depth), std::abs(t_rgb - t_info)) * 1000.0;

    // 2. Initialize CameraModel once from live CameraInfo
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

    // 3. Bridge ROS Images -> OpenCV cv::Mat safely
    cv_bridge::CvImagePtr rgb_ptr;
    cv_bridge::CvImageConstPtr depth_ptr;
    try {
      // toCvCopy: converts Gazebo's rgb8 -> OpenCV's native bgr8 and gives a writable buffer
      rgb_ptr = cv_bridge::toCvCopy(rgb_msg, sensor_msgs::image_encodings::BGR8);
      // toCvShare: zero-copy read-only view of Gazebo's 32FC1 depth buffer
      depth_ptr = cv_bridge::toCvShare(depth_msg, depth_msg->encoding);
    } catch (const cv_bridge::Exception& e) {
      RCLCPP_ERROR(this->get_logger(), "cv_bridge conversion failed: %s", e.what());
      return;
    }

    cv::Mat& bgr = rgb_ptr->image;
    const cv::Mat& depth = depth_ptr->image;

    // 4. Ground-Truth Probe at aruco_0's projected center (u=186, v=221) from Phase 2
    // Ground-truth aruco_0 center in optical frame: (-0.350, -0.050, 1.450)
    // Board thickness is 0.010 m -> front surface sits at Z = 1.445 m
    const int probe_u = 186;
    const int probe_v = 221;
    const double z_probe = perception_pipeline::sampleMedianDepth(depth, probe_u, probe_v, 2);

    std::ostringstream overlay;
    overlay << std::fixed << std::setprecision(3);

    if (std::isfinite(z_probe)) {
      const cv::Point3d pt_opt = camera_model_.backProject(probe_u, probe_v, z_probe);
      const double err_z = std::abs(pt_opt.z - 1.445);

      overlay << "aruco_0 probe: (" << pt_opt.x << ", " << pt_opt.y << ", " << pt_opt.z << ") m";

      RCLCPP_INFO_THROTTLE(
          this->get_logger(), *this->get_clock(), 1000,
          "SYNC OK | frames=%zu | skew=%.3f ms | rgb=%s depth=%s | "
          "aruco_0(186,221) opt=(%.3f, %.3f, %.3f)m | GT_front=(-0.350, -0.050, 1.445)m | |dZ|=%.4fm",
          ++frame_count_, max_skew_ms,
          rgb_msg->encoding.c_str(), depth_msg->encoding.c_str(),
          pt_opt.x, pt_opt.y, pt_opt.z, err_z);
    } else {
      overlay << "aruco_0 probe: NaN depth";
      RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
                            "SYNC OK | frames=%zu | skew=%.3f ms | probe depth invalid",
                            ++frame_count_, max_skew_ms);
    }

    // 5. Draw probe crosshair & publish debug RGB + colorized depth for RViz2
    cv::drawMarker(bgr, cv::Point(probe_u, probe_v), cv::Scalar(0, 255, 0),
                   cv::MARKER_CROSS, 16, 2);
    cv::putText(bgr, overlay.str(), cv::Point(15, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);

    debug_rgb_pub_->publish(*rgb_ptr->toImageMsg());

    cv::Mat depth_vis = perception_pipeline::colorizeDepth(depth, 0.2, 5.0);
    if (!depth_vis.empty()) {
      auto depth_vis_msg =
          cv_bridge::CvImage(depth_msg->header, sensor_msgs::image_encodings::BGR8, depth_vis)
              .toImageMsg();
      debug_depth_pub_->publish(*depth_vis_msg);
    }
  }

  message_filters::Subscriber<ImageMsg> rgb_sub_;
  message_filters::Subscriber<ImageMsg> depth_sub_;
  message_filters::Subscriber<InfoMsg> info_sub_;
  std::shared_ptr<Synchronizer> sync_;

  rclcpp::Publisher<ImageMsg>::SharedPtr debug_rgb_pub_;
  rclcpp::Publisher<ImageMsg>::SharedPtr debug_depth_pub_;

  perception_pipeline::CameraModel camera_model_;
  size_t frame_count_{0};
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<RgbdSyncNode>());
  rclcpp::shutdown();
  return 0;
}
