"""Launch perception nodes (hand-eye calibration + grasp candidate generation)."""
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(package='dual_arm_perception', executable='hand_eye_calibration',
             name='hand_eye_calibration', output='screen'),
        Node(package='dual_arm_perception', executable='grasp_generator',
             name='grasp_generator', output='screen'),
    ])
