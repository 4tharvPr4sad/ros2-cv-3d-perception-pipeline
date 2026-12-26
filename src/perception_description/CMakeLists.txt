cmake_minimum_required(VERSION 3.8)
project(perception_description)

find_package(ament_cmake REQUIRED)

install(DIRECTORY
  urdf
  worlds
  models
  config
  launch
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
