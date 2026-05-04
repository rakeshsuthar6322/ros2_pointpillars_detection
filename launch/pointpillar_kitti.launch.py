from __future__ import annotations

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    pkg = get_package_share_directory("point_pillar")
    default_params = os.path.join(pkg, "config", "params.yaml")

    checkpoint_arg = DeclareLaunchArgument(
        "checkpoint_path",
        default_value="/weights/epoch_160.pth",
        description="Absolute path to pretrained weights (.pth)",
    )
    params_arg = DeclareLaunchArgument(
        "params_file", default_value=default_params
    )

    params_file = LaunchConfiguration("params_file")
    kitti_overrides = [
        {"model.checkpoint_path": LaunchConfiguration("checkpoint_path")},
        {"topics.input_pointcloud": "/kitti/point_cloud"},
        {"frames.lidar_frame": "base_link"},
        {"postprocess.score_threshold": 0.4},
    ]

    return LaunchDescription([
        checkpoint_arg,
        params_arg,
        Node(
            package="point_pillar",
            executable="lidar_preprocessor_node",
            name="lidar_preprocessor_node",
            output="screen",
            parameters=[params_file] + kitti_overrides,
            remappings=[("/lidar/points", "/kitti/point_cloud")],
        ),
        Node(
            package="point_pillar",
            executable="pointpillar_node",
            name="pointpillar_node",
            output="screen",
            parameters=[params_file] + kitti_overrides,
        ),
        Node(
            package="point_pillar",
            executable="detection_publisher_node",
            name="detection_publisher_node",
            output="screen",
            parameters=[params_file] + kitti_overrides,
        ),
        Node(
            package="point_pillar",
            executable="detection_smoother_node",
            name="detection_smoother_node",
            output="screen",
            parameters=[params_file] + kitti_overrides,
        ),
        Node(
            package="point_pillar",
            executable="visualization_node",
            name="visualization_node",
            output="screen",
            parameters=[params_file] + kitti_overrides,
        ),
    ])
