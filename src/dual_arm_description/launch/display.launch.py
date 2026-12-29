"""Display merged dual-arm URDF in RViz2."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg = FindPackageShare('dual_arm_description')
    urdf = PathJoinSubstitution([pkg, 'urdf', 'dual_arm.urdf.xacro'])
    srdf = PathJoinSubstitution([pkg, 'config', 'dual_arm.srdf'])

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': Command(['xacro ', urdf]),
                          'use_sim_time': LaunchConfiguration('use_sim_time')}]),
        Node(package='joint_state_publisher_gui', executable='joint_state_publisher_gui'),
        Node(package='rviz2', executable='rviz2',
             parameters=[{'robot_description': Command(['xacro ', urdf]),
                          'robot_description_semantic': Command(['cat ', srdf]),
                          'use_sim_time': LaunchConfiguration('use_sim_time')}]),
    ])
