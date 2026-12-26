#include <iostream>
#include <string>
#include <opencv2/opencv.hpp>
#include <opencv2/aruco.hpp>

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "Usage: " << argv[0] << " <models_dir>\n";
    return 1;
  }
  const std::string models_dir = argv[1];

  cv::Ptr<cv::aruco::Dictionary> dict =
      cv::aruco::getPredefinedDictionary(cv::aruco::DICT_4X4_50);

  const int marker_px = 400;
  const int quiet_px  = 40;

  for (int id : {0, 1}) {
    cv::Mat marker_img;
    cv::aruco::drawMarker(dict, id, marker_px, marker_img, 1);

    cv::Mat padded_img;
    cv::copyMakeBorder(
        marker_img, padded_img,
        quiet_px, quiet_px, quiet_px, quiet_px,
        cv::BORDER_CONSTANT, cv::Scalar(255));

    // Convert 1-channel grayscale to 3-channel BGR so Gazebo Ogre2 PBR loads it cleanly
    cv::Mat bgr_img;
    cv::cvtColor(padded_img, bgr_img, cv::COLOR_GRAY2BGR);

    const std::string out_path =
        models_dir + "/aruco_" + std::to_string(id) +
        "/materials/textures/aruco_" + std::to_string(id) + ".png";

    if (!cv::imwrite(out_path, bgr_img)) {
      std::cerr << "Failed to write " << out_path << "\n";
      return 1;
    }
    std::cout << "Generated " << out_path
              << " (" << bgr_img.cols << "x" << bgr_img.rows
              << ", channels=" << bgr_img.channels() << ")\n";
  }
  return 0;
}
