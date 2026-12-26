#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include "perception_pipeline/camera_model.hpp"

using perception_pipeline::CameraModel;

TEST(CameraModelTest, ProjectionAndBackProjectionWithDistortion) {
  CameraModel model;
  cv::Mat K = (cv::Mat_<double>(3, 3) <<
      554.256, 0.0, 320.0,
      0.0, 554.256, 240.0,
      0.0, 0.0, 1.0);
  // Realistic wide-angle barrel distortion + slight tangential distortion
  cv::Mat D = (cv::Mat_<double>(1, 5) << -0.22, 0.05, 0.001, -0.002, 0.0);

  model.setParameters(640, 480, K, D, 0.050);

  const cv::Point3d gt_pt(-0.35, -0.05, 1.45);
  const cv::Point2d distorted_px = model.projectPoint(gt_pt);
  const cv::Point3d recovered_pt = model.backProject(distorted_px.x, distorted_px.y, gt_pt.z);

  EXPECT_NEAR(recovered_pt.x, gt_pt.x, 1e-4);
  EXPECT_NEAR(recovered_pt.y, gt_pt.y, 1e-4);
  EXPECT_NEAR(recovered_pt.z, gt_pt.z, 1e-9);
}

TEST(CameraModelTest, StereoDisparityToDepthAndQuadraticError) {
  CameraModel model;
  cv::Mat K = (cv::Mat_<double>(3, 3) <<
      500.0, 0.0, 320.0,
      0.0, 500.0, 240.0,
      0.0, 0.0, 1.0);
  cv::Mat D = cv::Mat::zeros(1, 5, CV_64FC1);
  model.setParameters(640, 480, K, D, 0.10);  // f = 500 px, B = 0.10 m -> f*B = 50

  // Z = 2.0 m -> d = 50 / 2.0 = 25.0 px
  EXPECT_NEAR(model.depthToDisparity(2.0), 25.0, 1e-9);
  EXPECT_NEAR(model.disparityToDepth(25.0), 2.0, 1e-9);

  // Doubling distance from 2m to 4m must quadruple depth error
  const double err_2m = model.stereoDepthError(2.0, 0.5);
  const double err_4m = model.stereoDepthError(4.0, 0.5);
  EXPECT_NEAR(err_4m / err_2m, 4.0, 1e-9);
}
