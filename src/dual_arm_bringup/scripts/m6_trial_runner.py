#!/usr/bin/env python3
"""M6 Gazebo physics trial runner (N0-N3 domain-randomized pick-and-place).

The runner is the ROS 2 bridge between the deterministic L1 episode plan and
Gazebo Classic rigid-body physics:

  * spawns an SDF object with exact mass and Coulomb mu for each episode
    (``gazebo_msgs/srv/SpawnEntity`` + ``DeleteEntity``);
  * commands left arm + gripper through ``ros2_control`` FollowJointTrajectory;
  * records ground-truth object poses (``GetEntityState``), wrist F/T wrench
    (``/m6/wrench/left``) and RGB-D depth statistics (``/m6/camera/depth``);
  * writes one JSONL record per trial with the same field schema as L1 plus
    physics telemetry, consumed by ``experiments/m6_gazebo/analyze.py``.

``--dry-run`` requires only the Python standard library and emits the exact
episode plan to be executed, so the configuration is testable on Windows.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[3]
M6_DIR = REPO_ROOT / 'experiments' / 'm6_gazebo'
if str(M6_DIR) not in sys.path:
    sys.path.insert(0, str(M6_DIR))

import config as m6  # noqa: E402

# Safe scripted joint waypoints for the left 6-DoF arm (radians), URDF-defined.
# Approach -> descend -> grasp -> lift -> transit to place tray -> release.
# Full perception-driven MoveIt trajectories are a separate upgrade step.
LEFT_HOME = [0.0, -0.35, 1.20, 0.0, 0.60, 0.0]
LEFT_ABOVE_SOURCE = [0.55, -0.25, 1.10, 0.0, 0.55, 0.55]
LEFT_GRASP = [0.55, -0.10, 0.95, 0.0, 0.45, 0.55]
LEFT_LIFT = [0.55, -0.35, 1.20, 0.0, 0.60, 0.55]
LEFT_ABOVE_PLACE = [-0.35, -0.35, 1.20, 0.0, 0.60, -0.35]
LEFT_PLACE = [-0.35, -0.20, 1.05, 0.0, 0.50, -0.35]
LEFT_JOINTS = [f'left_joint_{i}' for i in range(1, 7)]
LEFT_GRIP_JOINTS = ['left_finger_left_joint', 'left_finger_right_joint']
GRIP_OPEN = [0.042, 0.042]


def episode_sdf(ep: dict) -> str:
    """Build a single-object SDF snippet with ground-truth mass and mu."""
    mu = ep['friction_tier']
    mass = ep['true_mass_kg']
    sx, sy, sz = ep['size_m']
    if ep['shape'] == 'cylinder':
        geom = f'<cylinder><radius>{sx / 2:.6f}</radius><length>{sz:.6f}</length></cylinder>'
    else:
        geom = f'<box><size>{sx:.6f} {sy:.6f} {sz:.6f}</size></box>'
    # Solid box/cylinder inertia for the given mass and bounding dimensions.
    ixx = mass * (sy ** 2 + sz ** 2) / 12.0
    iyy = mass * (sx ** 2 + sz ** 2) / 12.0
    izz = mass * (sx ** 2 + sy ** 2) / 12.0
    return f'''<?xml version="1.0"?>
<sdf version="1.7">
  <model name="{ep['object_id']}_m6">
    <pose>0 0 0 0 0 0</pose>
    <link name="link">
      <inertial>
        <mass>{mass:.6f}</mass>
        <inertia><ixx>{ixx:.8f}</ixx><iyy>{iyy:.8f}</iyy><izz>{izz:.8f}</izz>
          <ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia>
      </inertial>
      <collision name="c">
        <geometry>{geom}</geometry>
        <surface>
          <friction><ode><mu>{mu:.4f}</mu><mu2>{mu:.4f}</mu2></ode></friction>
          <contact><ode><kp>3000000</kp><kd>800</kd><max_vel>0.02</max_vel></ode></contact>
        </surface>
      </collision>
      <visual name="v">
        <geometry>{geom}</geometry>
        <material><ambient>0.8 0.2 0.15 1</ambient><diffuse>0.8 0.2 0.15 1</diffuse></material>
      </visual>
    </link>
  </model>
</sdf>'''


class DepthStats:
    """Running statistics of valid depth samples from /m6/camera/depth."""

    def __init__(self) -> None:
        self.samples: list[float] = []

    def feed(self, raw_bytes: bytes) -> None:
        # sensor_msgs/Image with encoding 32FC1 (4-byte float) or 16UC1 (mm).
        for i in range(0, min(len(raw_bytes), 640 * 480 * 4) - 3, 40):
            import struct
            val = struct.unpack_from('<f', raw_bytes, i)[0]
            if math.isfinite(val) and 0.1 < val < 3.0:
                self.samples.append(val)

    def summary(self) -> dict:
        if len(self.samples) < 10:
            return {'n': len(self.samples), 'mean_m': None, 'stddev_m': None,
                    'valid_ratio': None}
        # Robust stddev around the modal plane depth to reject foreground edges.
        med = statistics.median(self.samples)
        inliers = [x for x in self.samples if abs(x - med) < 0.05]
        return {
            'n': len(self.samples),
            'mean_m': round(statistics.mean(inliers), 6),
            'stddev_m': round(statistics.pstdev(inliers), 6),
            'valid_ratio': round(len(inliers) / max(len(self.samples), 1), 4),
        }


class M6Runner:
    def __init__(self, domain: str, trials: int, seed: int, output: Path,
                 step_wait_s: float = 0.05) -> None:
        self.domain = domain
        self.episodes = m6.generate_episodes(domain, trials, seed)
        self.output = output
        self.step_wait_s = step_wait_s

    def _wait(self, sec: float) -> None:
        time.sleep(sec)

    def run(self) -> int:
        import rclpy
        from rclpy.node import Node
        from rclpy.action import ActionClient
        from gazebo_msgs.srv import SpawnEntity, DeleteEntity, GetEntityState
        from control_msgs.action import FollowJointTrajectory
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
        from geometry_msgs.msg import Pose
        from sensor_msgs.msg import Image

        class RunnerNode(Node):
            def __init__(outer) -> None:
                super().__init__('m6_trial_runner')
                outer.spawn_cli = outer.create_client(SpawnEntity, '/spawn_entity')
                outer.delete_cli = outer.create_client(DeleteEntity, '/delete_entity')
                outer.get_cli = outer.create_client(GetEntityState, '/get_entity_state')
                outer.traj_cli = ActionClient(
                    outer, FollowJointTrajectory,
                    '/left_arm_controller/follow_joint_trajectory')
                outer.grip_cli = ActionClient(
                    outer, FollowJointTrajectory,
                    '/left_gripper_controller/follow_joint_trajectory')
                outer.wrench_samples: list[float] = []
                outer.depth = DepthStats()
                outer.create_subscription(
                    Image, '/m6/camera/depth', lambda m: outer.depth.feed(m.data), 5)
                try:
                    from geometry_msgs.msg import WrenchStamped
                    outer.create_subscription(
                        WrenchStamped, '/m6/wrench/left',
                        lambda m: outer.wrench_samples.append(m.wrench.force.z), 10)
                except Exception:
                    outer.get_logger().warn('geometry_msgs/WrenchStamped unavailable')

            def call(outer, cli, req, service_name: str):
                if not cli.wait_for_service(timeout_sec=10.0):
                    raise RuntimeError(f'Gazebo service unavailable: {service_name}')
                fut = cli.call_async(req)
                rclpy.spin_until_future_complete(outer, fut, timeout_sec=10.0)
                if fut.result() is None:
                    raise RuntimeError(f'Gazebo service timeout: {service_name}')
                res = fut.result()
                if hasattr(res, 'success') and not res.success:
                    raise RuntimeError(
                        f'Gazebo service {service_name} failed: '
                        f'{getattr(res, "status_message", "")}')
                return res

            def send_joints(outer, cli, names: list[str], points: list[list[float]],
                            duration_s: float) -> bool:
                if not cli.wait_for_server(timeout_sec=10.0):
                    return False
                goal = FollowJointTrajectory.Goal()
                traj = JointTrajectory()
                traj.joint_names = names
                for idx, q in enumerate(points):
                    pt = JointTrajectoryPoint()
                    pt.positions = q
                    pt.time_from_start.sec = int(duration_s * (idx + 1) / len(points))
                    traj.points.append(pt)
                goal.trajectory = traj
                fut = cli.send_goal_async(goal)
                rclpy.spin_until_future_complete(outer, fut, timeout_sec=10.0)
                if fut.result() is None or not fut.result().accepted:
                    return False
                res_fut = fut.result().get_result_async()
                rclpy.spin_until_future_complete(outer, res_fut, timeout_sec=60.0)
                return res_fut.result() is not None

        rclpy.init()
        node = RunnerNode()
        records = []
        try:
            for ep in self.episodes:
                t0 = time.monotonic()
                rec = self._base_record(ep)
                name = f"{ep['object_id']}_m6"
                try:
                    spawn = SpawnEntity.Request()
                    spawn.name = name
                    spawn.entity_xml = episode_sdf(ep)
                    spawn.robot_namespace = '/m6'
                    spawn.initial_pose = Pose()
                    spawn.initial_pose.position.x = ep['true_pose_xyz'][0]
                    spawn.initial_pose.position.y = ep['true_pose_xyz'][1]
                    spawn.initial_pose.position.z = ep['true_pose_xyz'][2]
                    node.call(node.spawn_cli, spawn, '/spawn_entity')

                    # Scripted pick-and-place under real ODE contact physics.
                    q_close = self._closure_for_opening(ep)
                    ok_arm = node.send_joints(node.traj_cli, LEFT_JOINTS,
                                              [LEFT_HOME, LEFT_ABOVE_SOURCE, LEFT_GRASP], 3.0)
                    ok_grip = node.send_joints(node.grip_cli, LEFT_GRIP_JOINTS,
                                               [GRIP_OPEN, q_close], 0.6)
                    ok_lift = node.send_joints(node.traj_cli, LEFT_JOINTS,
                                               [LEFT_LIFT, LEFT_ABOVE_PLACE, LEFT_PLACE], 4.0)
                    node.send_joints(node.grip_cli, LEFT_GRIP_JOINTS,
                                     [q_close, GRIP_OPEN], 0.5)

                    state = GetEntityState.Request()
                    state.name = name
                    final = node.call(node.get_cli, state, '/get_entity_state')
                    fx = final.state.pose.position.x
                    fy = final.state.pose.position.y
                    fz = final.state.pose.position.z
                    err = math.sqrt((fx - m6.PLACE_TARGET[0]) ** 2
                                    + (fy - m6.PLACE_TARGET[1]) ** 2
                                    + (fz - m6.PLACE_TARGET[2]) ** 2)
                    slip = max(0.0, abs(fz - ep['true_pose_xyz'][2]) - 0.06)
                    rec.update({
                        'success': bool(ok_arm and ok_grip and ok_lift and err < 0.030),
                        'failure_reason': 'OK' if err < 0.030 else 'PLACE_ERROR',
                        'pose_error_mm': round(1000 * err, 3),
                        'slip_m': round(slip, 5),
                        'final_pose_xyz': [round(fx, 5), round(fy, 5), round(fz, 5)],
                        'cycle_time_s': round(time.monotonic() - t0, 3),
                        'contacts': len(node.wrench_samples),
                        'peak_wrench_n': round(max(map(abs, node.wrench_samples), default=0.0), 4),
                        'depth': node.depth.summary(),
                    })
                except Exception as exc:  # pragma: no cover - Gazebo runtime failure
                    rec.update({'success': False, 'failure_reason': 'GAZEBO_ERROR',
                                'error': str(exc), 'cycle_time_s': round(time.monotonic() - t0, 3)})
                finally:
                    try:
                        deleter = DeleteEntity.Request()
                        deleter.name = name
                        node.call(node.delete_cli, deleter, '/delete_entity')
                    except Exception:
                        pass
                    node.wrench_samples.clear()
                records.append(rec)
                self.output.parent.mkdir(parents=True, exist_ok=True)
                with self.output.open('a', encoding='utf-8') as fp:
                    fp.write(json.dumps(rec, ensure_ascii=False) + '\n')
                detail = ''
                if rec['failure_reason'] == 'GAZEBO_ERROR':
                    detail = f" detail={str(rec.get('error', ''))[:300]}"
                node.get_logger().info(
                    f"M6 {self.domain} {rec['trial_index']}: "
                    f"{rec['failure_reason']} err={rec.get('pose_error_mm')}mm{detail}")
        finally:
            node.destroy_node()
            rclpy.shutdown()
        return len(records)

    @staticmethod
    def _base_record(ep: dict) -> dict:
        return {
            'domain': ep['domain'],
            'trial_index': ep['trial_index'],
            'episode_id': ep['episode_id'],
            'object_id': ep['object_id'],
            'object_class': ep['object_class'],
            'true_mass_kg': ep['true_mass_kg'],
            'true_friction': ep['true_friction'],
            'friction_tier': ep['friction_tier'],
            'required_grip_force_n': ep['required_grip_force_n'],
            'command_grip_force_n': ep['command_grip_force_n'],
            'depth_stddev_expected_m': ep['depth_stddev_m'],
            'ft_force_stddev_expected_n': ep['ft_force_stddev_n'],
        }

    @staticmethod
    def _closure_for_opening(ep: dict) -> list[float]:
        """Map commanded grip force onto finger prismatic joint closure."""
        half = ep['size_m'][1] / 2.0
        # 0.042 is fully open; closing distance is limited by object width.
        close = max(0.002, min(0.040, 0.042 - half))
        return [round(close, 5), round(close, 5)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--domain', choices=sorted(m6.DOMAINS), default='N0')
    parser.add_argument('--all-domains', action='store_true')
    parser.add_argument('--trials-per-domain', type=int, default=20)
    parser.add_argument('--seed', type=int, default=m6.EPISODE_SEED)
    parser.add_argument('--output', type=Path,
                        default=REPO_ROOT / 'experiments' / 'm6_gazebo' / 'results' /
                        'm6_trials.jsonl')
    parser.add_argument('--dry-run', action='store_true',
                        help='validate config and emit episode plan without ROS 2')
    args = parser.parse_args()
    domains = sorted(m6.DOMAINS) if args.all_domains else [args.domain]
    episodes = []
    for d in domains:
        eps = m6.generate_episodes(d, args.trials_per_domain, args.seed)
        episodes.extend(eps)
        if args.dry_run:
            for ep in eps:
                print(json.dumps({'domain': d, 'episode_id': ep['episode_id'],
                                  'model': ep['model_prefix'], 'mass_kg': ep['true_mass_kg'],
                                  'mu': ep['friction_tier'],
                                  'f_cmd_n': ep['command_grip_force_n'],
                                  'sdf_bytes': len(episode_sdf(ep).encode('utf-8'))}))
    if args.dry_run:
        print(f'[dry-run] {len(episodes)} episodes planned across {domains}; '
              f'no ROS 2 / Gazebo required.', file=sys.stderr)
        return
    for d in domains:
        # M6Runner.run() appends one JSONL line per trial; all domains share
        # the same output file so analyze.py can build one consolidated report.
        count = M6Runner(d, args.trials_per_domain, args.seed, args.output).run()
        print(f'M6 {d}: {count} trials -> {args.output}')


if __name__ == '__main__':
    main()
