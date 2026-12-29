"""M6 physics-faithful Gazebo bringup with domain-specific sensor noise.

Launches ODE rigid-body world, M6-extended dual-arm URDF (soft finger pads +
wrist F/T sensors), ros2_control controllers and the deterministic trial runner.
Per-domain depth-camera stddev is baked into the world SDF by
``scripts/m6_wsl_run.sh`` (Gazebo Classic does not expose runtime sensor-noise
setter services); F/T stddev is passed to xacro here.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition
from launch.substitution import Substitution
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


class SingleLineRobotDescription(Substitution):
    """Produce a comment-free single-line XML string so gazebo_ros2_control can
    pass robot_description via a ROS 2 CLI --param override."""

    def __init__(self, command):
        self.command = command

    def perform(self, context):
        import re
        text = self.command.perform(context)
        text = re.sub(r'<\?xml[^>]*\?>', '', text)
        text = re.sub(r'<!--.*?-->', '', text, flags=re.S)
        return ' '.join(line.strip() for line in text.splitlines() if line.strip())


def generate_launch_description():
    desc = FindPackageShare('dual_arm_description')
    bringup = FindPackageShare('dual_arm_bringup')
    gazebo = FindPackageShare('gazebo_ros')

    domain = LaunchConfiguration('domain')
    trials = LaunchConfiguration('trials')
    gui = LaunchConfiguration('gui')
    ft_stddev = LaunchConfiguration('ft_stddev')
    world_arg = LaunchConfiguration('world')
    run_trials = LaunchConfiguration('run_trials')
    extra_gazebo_args = LaunchConfiguration('extra_gazebo_args')

    urdf = PathJoinSubstitution([desc, 'urdf', 'm6_dual_arm.urdf.xacro'])
    default_world = PathJoinSubstitution([bringup, 'worlds', 'm6_workcell.sdf'])

    controller_spawners = [
        Node(package='controller_manager', executable='spawner',
             arguments=[n, '--controller-manager', '/controller_manager'],
             output='screen')
        for n in ('joint_state_broadcaster', 'left_arm_controller',
                  'right_arm_controller', 'left_gripper_controller',
                  'right_gripper_controller')
    ]

    return LaunchDescription([
        DeclareLaunchArgument('domain', default_value='N0',
                              description='Domain preset N0/N1/N2/N3'),
        DeclareLaunchArgument('trials', default_value='20',
                              description='Trials per domain'),
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('ft_stddev', default_value='0.02',
                              description='Wrist force sensor Gaussian stddev (N)'),
        DeclareLaunchArgument('world', default_value=default_world,
                              description='World SDF (domain-specific depth noise)'),
        DeclareLaunchArgument('run_trials', default_value='true'),
        DeclareLaunchArgument('extra_gazebo_args', default_value=''),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource([
                PathJoinSubstitution([gazebo, 'launch', 'gazebo.launch.py'])
            ]),
            launch_arguments={
                'world': world_arg,
                'gui': gui,
                'extra_gazebo_args': extra_gazebo_args,
            }.items(),
        ),
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': ParameterValue(SingleLineRobotDescription(Command([
                 'xacro ', urdf, ' ft_force_stddev:=', ft_stddev])), value_type=str)},
                         {'use_sim_time': True}]),
        Node(package='gazebo_ros', executable='spawn_entity.py',
             arguments=['-topic', '/robot_description', '-entity', 'dual_arm_m6_robot',
                        '-x', '0', '-y', '0', '-z', '0'], output='screen'),
        TimerAction(period=6.0, actions=controller_spawners + [
            Node(package='dual_arm_bringup', executable='m6_trial_runner.py',
                 arguments=['--domain', domain, '--trials-per-domain', trials],
                 output='screen', parameters=[{'use_sim_time': True}],
                 condition=IfCondition(run_trials)),
        ]),
    ])
