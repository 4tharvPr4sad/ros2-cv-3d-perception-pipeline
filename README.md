# ROS 2 C++ 3D Perception Pipeline (`ros2-cv-3d-perception-pipeline`)

A modular, real-time **C++ Computer Vision & 3D Perception** pipeline built on **ROS 2 Jazzy**, **OpenCV 4 (C++)**, **Eigen3**, **TF2**, and **Gazebo Harmonic**. It synchronizes RGB, Depth, and `CameraInfo` streams to detect colored 3D objects and ArUco fiducial markers, estimates 3D and 6-DOF poses in `camera_optical_frame`, transforms them into `map` coordinates via `TF2`, broadcasts live target TF frames, and publishes RViz2 3D bounding boxes.

![RViz2 3D Perception Overview](docs/rviz_3d_perception.png)

| Annotated RGB Detections (`cv::solvePnP` + HSV Contours) | Synchronized Depth Map (`COLORMAP_TURBO`) |
| :---: | :---: |
| ![RGB Detections](docs/rgb_detections.png) | ![Depth Colormap](docs/depth_colormap.png) |

---

## System Architecture

```mermaid
flowchart LR
    GZ["Gazebo Harmonic<br/>RGB-D Camera Sensor"] -->|ros_gz_bridge| SYNC["message_filters<br/>ApproximateTime Sync"]
    SYNC -->|"/camera/image (rgb8)"| CVB["cv_bridge<br/>toCvCopy (BGR8) / toCvShare (32FC1)"]
    SYNC -->|"/camera/depth_image (32FC1)"| CVB
    SYNC -->|"/camera/camera_info"| CAM["CameraModel<br/>K, D, Undistort"]

    CVB --> HSV["HSV Segmentation<br/>Morphology + Contours<br/>Median Depth Back-Projection"]
    CVB --> ARUCO["ArUco DICT_4X4_50<br/>Sub-Pixel Corners<br/>cv::solvePnP (IPPE_SQUARE)"]
    CAM --> HSV
    CAM --> ARUCO

    HSV -->|"3-DOF Pose (optical)"| TF2["TF2 Buffer & Transform<br/>camera_optical_frame → map"]
    ARUCO -->|"6-DOF Pose (rvec→quat)"| TF2

    TF2 -->|"map → target_*"| TFB["TF2 Broadcaster"]
    TF2 -->|"/perception/markers"| RVIZ["RViz2 3D Bounding Boxes<br/>& Floating Labels"]
    HSV & ARUCO -->|"/perception/debug_image"| RVIZ
```

### Package Structure

```text
ros2-cv-3d-perception-pipeline/
├── docs/                                # RViz2 & OpenCV output visuals
└── src/
    ├── perception_description/          # Simulation & robot description package
    │   ├── config/gz_bridge.yaml        # Gazebo Harmonic <-> ROS 2 topic bridge
    │   ├── launch/sim.launch.py         # Launches Gazebo, robot_state_publisher, TF & bridge
    │   ├── models/aruco_{0,1}/          # Textured DICT_4X4_50 ArUco marker boards
    │   ├── scripts/generate_aruco_textures.cpp
    │   ├── urdf/perception_bot.urdf.xacro
    │   └── worlds/perception_world.sdf  # Ground-truth world (3 cubes + 2 ArUco boards)
    └── perception_pipeline/             # Core C++ OpenCV / ROS 2 perception package
        ├── config/
        │   ├── camera_calibration.yaml  # OpenCV FileStorage intrinsics & distortion
        │   └── perception.rviz          # Pre-configured RViz2 layout
        ├── include/perception_pipeline/
        │   ├── camera_model.hpp         # Pinhole projection, undistort back-projection, stereo math
        │   ├── depth_utils.hpp          # Median patch depth sampling & Turbo colormap
        │   └── target_detector.hpp      # HSV cube detector + ArUco solvePnP 6-DOF estimator
        ├── launch/perception.launch.py  # Launches perception_node + RViz2
        ├── src/
        │   ├── camera_model.cpp
        │   ├── depth_utils.cpp
        │   ├── target_detector.cpp
        │   ├── calibration_verifier_node.cpp
        │   ├── rgbd_sync_node.cpp
        │   ├── pose_estimation_node.cpp
        │   └── perception_node.cpp      # Full synchronized 3D perception + TF2 + MarkerArray
        └── test/
            ├── test_camera_model.cpp    # gtest: distortion round-trip & stereo quadratic error
            └── test_target_detector.cpp # gtest: Rodrigues rvec -> Eigen quaternion verification
```

---

## Computer Vision & 3D Geometry Derivations

### 1. Pinhole Camera Model & Intrinsic Matrix ($K$)
A 3D point $P_c = (X_c, Y_c, Z_c)^T$ in `camera_optical_frame` (`+X` right, `+Y` down, `+Z` forward) projects to pixel $(u, v)$ via:

$$Z_c \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix} \begin{bmatrix} X_c \\ Y_c \\ Z_c \end{bmatrix}, \qquad f_x = f_y = \frac{W}{2 \tan(\text{HFOV}/2)}$$

For our $640 \times 480$, $60^\circ$ HFOV camera: $f_x = f_y = 554.256\text{ px}$, $(c_x, c_y) = (320.0, 240.0)\text{ px}$.

### 2. Lens Distortion & 2D-to-3D Back-Projection
Real lenses introduce Brown-Conrady (`plumb_bob`) radial ($k_1, k_2, k_3$) and tangential ($p_1, p_2$) distortion on normalized coordinates $(x, y)$ with $r^2 = x^2 + y^2$:

$$x_{\text{dist}} = x(1 + k_1 r^2 + k_2 r^4 + k_3 r^6) + 2p_1 xy + p_2(r^2 + 2x^2)$$

`CameraModel::backProject()` calls `cv::undistortPoints()` to invert distortion into normalized coordinates $(x_n, y_n)$ and scales by the median patch depth $Z_c$:

$$X_c = x_n \cdot Z_c, \qquad Y_c = y_n \cdot Z_c, \qquad Z_c = \text{median}(\text{depth patch})$$

### 3. Stereo Disparity-to-Depth & Quadratic Error
For a rectified stereo pair with focal length $f_x$ and baseline $B$:

$$Z = \frac{f_x \cdot B}{d}, \qquad \Delta Z \approx \frac{Z^2}{f_x \cdot B}\,\Delta d$$

### 4. 6-DOF Pose via Perspective-n-Point (`cv::solvePnP`)
Given the 4 planar 3D corners $P_i^{\text{obj}}$ of an ArUco marker (side length $L = 0.20\text{ m}$) and their sub-pixel detections $p_i$, `cv::solvePnP(..., cv::SOLVEPNP_IPPE_SQUARE)` minimizes reprojection error:

$$\min_{R, \mathbf{t}} \sum_{i=1}^{4} \left\| p_i - \pi\!\left(K, D, R\,P_i^{\text{obj}} + \mathbf{t}\right) \right\|_2^2$$

The returned Rodrigues vector `rvec` is converted via `cv::Rodrigues()` $\rightarrow$ `Eigen::Matrix3d` $\rightarrow$ `Eigen::Quaterniond` and transformed from `camera_optical_frame` to ROS REP-103 `map` (`+X` forward, `+Y` left, `+Z` up) through `TF2`.

---

## Ground-Truth Verification Results (`map` Frame)

Measured live against the known Gazebo coordinates in `perception_world.sdf` (`0.000 ms` RGB/Depth/CameraInfo sync skew):

| Target | Method | Estimated `(X, Y, Z)` m | Ground Truth `(X, Y, Z)` m | 3D Error |
| :--- | :--- | :---: | :---: | :---: |
| `red_cube` | HSV + Median Depth Back-Projection | `(+2.000, +0.560, +0.115)` | `(+2.000, +0.550, +0.100)` | `0.018 m` |
| `green_cube` | HSV + Median Depth Back-Projection | `(+2.500, -0.503, +0.118)` | `(+2.500, -0.500, +0.100)` | `0.019 m` |
| `blue_cube` | HSV + Median Depth Back-Projection | `(+1.800, -0.154, +0.112)` | `(+1.800, -0.150, +0.100)` | `0.013 m` |
| `aruco_0` | `cv::solvePnP` (`IPPE_SQUARE`) | `(+1.608, +0.354, +0.572)` | `(+1.595, +0.350, +0.550)` | `0.026 m` |
| `aruco_1` | `cv::solvePnP` (`IPPE_SQUARE`, $-20^\circ$ yaw) | `(+2.112, -0.349, +0.623)` | `(+2.095, -0.350, +0.600)` | `0.028 m` |

*   **6-DOF Orientation Verification (`target_aruco_0`):** `tf2_echo map target_aruco_0` measured `RPY = [89.972°, -0.004°, -90.048°]` (under `0.05°` angular error against ideal `[90°, 0°, -90°]`).
*   **Error Analysis:** All 5 targets exhibit a consistent `+0.015 m` to `+0.022 m` vertical offset because the simulated chassis (`base_link`, `0.16 m` height) settles onto the Gazebo ground plane at `z = 0.08 m`, placing the optical center `0.02 m` lower than the static `map -> base_footprint -> base_link` URDF offset (`z = 0.10 m`).
*   **Adaptive Thresholding Tuning:** Setting `adaptiveThreshConstant = 35.0` prevents bright sky backgrounds (`intensity ~236`) from causing local adaptive thresholding to misclassify the marker's white quiet zone (`intensity ~190`) as black.

---

## Quick Start

### Dependencies (Ubuntu 24.04 + ROS 2 Jazzy)
```bash
sudo apt update && sudo apt install -y \
  libopencv-dev libopencv-contrib-dev \
  ros-jazzy-cv-bridge ros-jazzy-vision-opencv ros-jazzy-image-transport \
  ros-jazzy-message-filters ros-jazzy-ros-gz ros-jazzy-xacro \
  ros-jazzy-robot-state-publisher ros-jazzy-tf2-ros ros-jazzy-tf2-geometry-msgs \
  ros-jazzy-tf2-eigen ros-jazzy-rviz2
```

### Build & Run Unit Tests
```bash
git clone [https://github.com/4tharvPr4sad/ros2-cv-3d-perception-pipeline.git](https://github.com/4tharvPr4sad/ros2-cv-3d-perception-pipeline.git)
cd ros2-cv-3d-perception-pipeline
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
colcon test --packages-select perception_pipeline --event-handlers console_direct+
```

### Run the Full Simulation & Perception Stack
**Terminal 1 — Gazebo Harmonic RGB-D Simulation:**
```bash
source install/setup.bash
ros2 launch perception_description sim.launch.py
```

**Terminal 2 — C++ 3D Perception Node & RViz2:**
```bash
source install/setup.bash
ros2 launch perception_pipeline perception.launch.py
```

**Terminal 3 — Inspect Live 6-DOF Target TF Frames:**
```bash
source install/setup.bash
ros2 run tf2_ros tf2_echo map target_aruco_0 --ros-args -p use_sim_time:=true
```
