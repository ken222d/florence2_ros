import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    default_cfg = os.path.join(
        get_package_share_directory("florence2_ros"), "config", "florence2.yaml"
    )
    return LaunchDescription([
        DeclareLaunchArgument("image_topic", default_value="/image_raw"),
        DeclareLaunchArgument("config", default_value=default_cfg),
        Node(
            package="florence2_ros",
            executable="florence2_node",
            name="florence2_node",
            output="screen",
            parameters=[LaunchConfiguration("config")],
            remappings=[("image", LaunchConfiguration("image_topic"))],
        ),
    ])
