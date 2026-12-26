#include <cmath>
#include <gtest/gtest.h>
#include "perception_pipeline/target_detector.hpp"

using perception_pipeline::TargetDetector;

TEST(TargetDetectorTest, RodriguesToQuaternion90DegZ) {
  // 90-degree rotation around +Z axis: rvec = (0, 0, pi/2)
  const double half_pi = M_PI * 0.5;
  const cv::Vec3d rvec(0.0, 0.0, half_pi);
  const Eigen::Quaterniond q = TargetDetector::rvecToQuaternion(rvec);

  // Expected unit quaternion: (0, 0, sin(pi/4), cos(pi/4))
  const Eigen::Quaterniond expected(std::cos(half_pi * 0.5), 0.0, 0.0, std::sin(half_pi * 0.5));
  EXPECT_NEAR(q.angularDistance(expected), 0.0, 1e-9);

  // Applying q to +X must yield +Y
  const Eigen::Vector3d rotated = q * Eigen::Vector3d(1.0, 0.0, 0.0);
  EXPECT_NEAR(rotated.x(), 0.0, 1e-9);
  EXPECT_NEAR(rotated.y(), 1.0, 1e-9);
  EXPECT_NEAR(rotated.z(), 0.0, 1e-9);
}
