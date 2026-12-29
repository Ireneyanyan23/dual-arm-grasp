"""One-command simulation bringup: Gazebo +双臂 + ros2_control + MoveIt 2 + 业务节点."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    desc = FindPackageShare('dual_arm_description')
    ctrl = FindPackageShare('dual_arm_control')
    plan = FindPackageShare('dual_arm_planning')
    bringup = FindPackageShare('dual_arm_bringup')
    gazebo = FindPackageShare('gazebo_ros')

    urdf = PathJoinSubstitution([desc, 'urdf', 'dual_arm.urdf.xacro'])
    srdf = PathJoinSubstitution([desc, 'config', 'dual_arm.srdf'])
    world = PathJoinSubstitution([bringup, 'worlds', 'workcell.sdf'])
    controllers = PathJoinSubstitution([ctrl, 'config', 'controllers.yaml'])
    moveit_controllers = PathJoinSubstitution([plan, 'config', 'moveit_controllers.yaml'])
    kinematics = PathJoinSubstitution([plan, 'config', 'kinematics.yaml'])

    robot_description = {'robot_description': Command(['xacro ', urdf])}
    robot_semantic = {'robot_description_semantic': Command(['cat ', srdf])}
    use_sim_time = {'use_sim_time': True}

    def spawner(name):
        return Node(package='controller_manager', executable='spawner',
                    arguments=[name, '--controller-manager', '/controller_manager'],
                    output='screen')

    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource([gazebo, 'launch', 'gazebo.launch.py']),
            launch_arguments={'world': world, 'gui': LaunchConfiguration('gui')}.items(),
        ),
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[robot_description, use_sim_time]),
        Node(package='gazebo_ros', executable='spawn_entity.py',
             arguments=['-topic', '/robot_description', '-entity', 'dual_arm_workcell',
                        '-x', '0', '-y', '0', '-z', '0'], output='screen'),
        # The controller_manager runs inside the gazebo_ros2_control plugin
        # loaded by dual_arm.urdf.xacro; spawn controllers after Gazebo starts.
        TimerAction(period=4.0, actions=[
            spawner('joint_state_broadcaster'),
            spawner('left_arm_controller'),
            spawner('right_arm_controller'),
            spawner('left_gripper_controller'),
            spawner('right_gripper_controller'),
        ]),
        Node(package='moveit_ros_move_group', executable='move_group',
             parameters=[robot_description, robot_semantic, kinematics,
                         {'moveit_controller_manager':
                          'moveit_simple_controller_manager/MoveItSimpleControllerManager'},
                         {'moveit_simple_controller_manager':
                          {'controller_names':
                           ['left_arm_controller', 'right_arm_controller',
                            'left_gripper_controller', 'right_gripper_controller'],
                           'left_arm_controller':
                           {'type': 'FollowJointTrajectory',
                            'joints': ['left_joint_1', 'left_joint_2', 'left_joint_3',
                                       'left_joint_4', 'left_joint_5', 'left_joint_6'],
                            'action_ns': 'follow_joint_trajectory', 'default': True},
                           'right_arm_controller':
                           {'type': 'FollowJointTrajectory',
                            'joints': ['right_joint_1', 'right_joint_2', 'right_joint_3',
                                       'right_joint_4', 'right_joint_5', 'right_joint_6'],
                            'action_ns': 'follow_joint_trajectory', 'default': True}}},
                         use_sim_time],
             output='screen'),
        Node(package='dual_arm_perception', executable='grasp_generator',
             output='screen', parameters=[use_sim_time]),
        Node(package='dual_arm_planning', executable='task_allocator_node',
             output='screen', parameters=[use_sim_time]),
        Node(package='dual_arm_planning', executable='pick_place_server',
             output='screen', parameters=[use_sim_time]),
        Node(package='dual_arm_control', executable='safety_monitor',
             output='screen', parameters=[use_sim_time]),
        Node(package='rviz2', executable='rviz2', output='screen',
             condition=IfCondition(LaunchConfiguration('gui')),
             arguments=['-d', PathJoinSubstitution([desc, 'config', 'display.rviz'])]
             if False else []),
    ])
