import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('perception_pipeline')
    rviz_config = os.path.join(pkg_share, 'config', 'perception.rviz')

    perception_node = Node(
        package='perception_pipeline',
        executable='perception_node',
        name='perception_node',
        parameters=[{
            'use_sim_time': True,
            'target_frame': 'map',
            'cube_size_m': 0.20,
            'aruco_marker_size_m': 0.20,
            'aruco_board_size_m': 0.24,
        }],
        output='screen',
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', rviz_config],
        parameters=[{'use_sim_time': True}],
        output='screen',
    )

    return LaunchDescription([
        perception_node,
        rviz_node,
    ])
