import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    # Arguments
    # model_path = LaunchConfiguration('model_path')

    # depthimage_to_laserscan node
    depth_to_laserscan_node = Node(
        package='depthimage_to_laserscan',
        executable='depthimage_to_laserscan_node',
        name='depthimage_to_laserscan_est',
        parameters=[{
            'scan_height': 5,
            'range_min': 0.05,
            'range_max': 10.0,
            'scan_time': 0.01,
            'output_frame': 'camera_link', # Match standard drone or camera frame
        }],
        remappings=[
            ('scan', '/estimated_depth_scan'),
            ('depth', '/anafi/camera/estimated/depth'), 
            ('depth_camera_info', '/anafi/camera/estimated/camera_info'),
        ]
    )

    # Laserscan to pointcloud custom node
    laserscan_to_pc_node = Node(
        package='monocular_depth_estimator',
        executable='laserscan_to_pc',
        name='laserscan_to_pointcloud_py',
        output='screen'
    )

    # Depth estimator custom node
    depth_estimator_node = Node(
        package='monocular_depth_estimator',
        executable='depth_anything_v2_trt_estimator',
        name='depth_anything_v2_estimator_py',
        output='screen',
        parameters=[{
            'rgb_topic': '/anafi/camera/image',
            'camerainfo_topic': '/anafi/camera/camera_info',
            'depth_topic': '/anafi/camera/estimated/depth',
            'estimated_camerainfo_topic': '/anafi/camera/estimated/camera_info',
            'frame_id': 'camera_link',
        }]
    )

    return LaunchDescription([
        depth_to_laserscan_node,
        laserscan_to_pc_node,
        depth_estimator_node
    ])
