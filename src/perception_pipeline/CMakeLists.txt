cmake_minimum_required(VERSION 3.8)
project(perception_pipeline)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(image_transport REQUIRED)
find_package(message_filters REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(tf2_eigen REQUIRED)
find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED)

# Reusable C++ camera geometry library
add_library(camera_model src/camera_model.cpp)
target_include_directories(camera_model PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(camera_model ${OpenCV_LIBS})

# Reusable C++ depth sampling & visualization library
add_library(depth_utils src/depth_utils.cpp)
target_include_directories(depth_utils PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(depth_utils ${OpenCV_LIBS})

# Reusable C++ target detection & 6-DOF pose estimation library
add_library(target_detector src/target_detector.cpp)
target_include_directories(target_detector PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(target_detector
  camera_model
  depth_utils
  Eigen3::Eigen
  ${OpenCV_LIBS}
)

# Phase 2 calibration verifier node
add_executable(calibration_verifier_node src/calibration_verifier_node.cpp)
target_link_libraries(calibration_verifier_node camera_model)
ament_target_dependencies(calibration_verifier_node
  ament_index_cpp
  rclcpp
  sensor_msgs
)

# Phase 3 synchronized RGB-D + cv_bridge node
add_executable(rgbd_sync_node src/rgbd_sync_node.cpp)
target_link_libraries(rgbd_sync_node camera_model depth_utils)
ament_target_dependencies(rgbd_sync_node
  rclcpp
  sensor_msgs
  cv_bridge
  message_filters
)

# Phase 4 target detection + 6-DOF solvePnP node
add_executable(pose_estimation_node src/pose_estimation_node.cpp)
target_link_libraries(pose_estimation_node camera_model target_detector)
ament_target_dependencies(pose_estimation_node
  rclcpp
  sensor_msgs
  cv_bridge
  message_filters
)

# Phase 5 full 3D perception pipeline (TF2 + MarkerArray + Ground-Truth Error Logging)
add_executable(perception_node src/perception_node.cpp)
target_link_libraries(perception_node camera_model depth_utils target_detector)
ament_target_dependencies(perception_node
  rclcpp
  sensor_msgs
  geometry_msgs
  visualization_msgs
  cv_bridge
  message_filters
  tf2
  tf2_ros
  tf2_geometry_msgs
)

install(TARGETS
  camera_model
  depth_utils
  target_detector
  calibration_verifier_node
  rgbd_sync_node
  pose_estimation_node
  perception_node
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY include/
  DESTINATION include
)

install(DIRECTORY config launch
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_camera_model test/test_camera_model.cpp)
  target_link_libraries(test_camera_model camera_model)

  ament_add_gtest(test_target_detector test/test_target_detector.cpp)
  target_link_libraries(test_target_detector target_detector)
endif()

ament_package()
