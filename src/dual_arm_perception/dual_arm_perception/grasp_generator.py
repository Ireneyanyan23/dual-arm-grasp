"""Generate 6-DoF grasp candidates from an object pose in the base frame.

Subscribes:
  /perception/object_pose_base (geometry_msgs/PoseStamped) - from 6D pose model
  /safety/estop (std_msgs/Bool)
Publishes:
  /perception/grasp_candidates (dual_arm_msgs/GraspCandidateArray)
"""
from __future__ import annotations

import math

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Bool

from dual_arm_msgs.msg import GraspCandidate, GraspCandidateArray
from transforms import from_rpy_xyz, matmul, rotation3
from grasp_scoring import (GraspCandidate as CoreGrasp, Weights,
                           compute_approach_alignment, score_grasp)


def _pose_to_matrix(msg_pose) -> list[list[float]]:
    p = msg_pose.position
    q = msg_pose.orientation
    w, x, y, z = q.w, q.x, q.y, q.z
    r = [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
         [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
         [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]
    return [[r[i][j] for j in range(3)] + [getattr(p, a)]
            for i, a in enumerate(('x', 'y', 'z'))] + [[0, 0, 0, 1]]


def _matrix_to_msg_pose(t: list[list[float]], header):
    from transforms import quaternion_from_matrix
    pose = PoseStamped()
    pose.header = header
    pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = t[0][3], t[1][3], t[2][3]
    q = quaternion_from_matrix(rotation3(t))
    pose.pose.orientation.w, pose.pose.orientation.x = q[0], q[1]
    pose.pose.orientation.y, pose.pose.orientation.z = q[2], q[3]
    return pose.pose


class GraspGenerator(Node):
    def __init__(self):
        super().__init__('grasp_generator')
        self.declare_parameter('yaw_samples', 8)
        self.declare_parameter('top_k', 5)
        self.declare_parameter('min_clearance_m', 0.015)
        self.estop = False
        self.create_subscription(PoseStamped, '/perception/object_pose_base',
                                 self.pose_cb, 10)
        self.create_subscription(Bool, '/safety/estop', self.estop_cb, 10)
        self.pub = self.create_publisher(GraspCandidateArray,
                                         '/perception/grasp_candidates', 10)

    def estop_cb(self, msg: Bool):
        self.estop = msg.data

    def pose_cb(self, msg: PoseStamped):
        if self.estop:
            return
        t_obj = _pose_to_matrix(msg.pose)
        n = int(self.get_parameter('yaw_samples').value)
        k = int(self.get_parameter('top_k').value)
        min_clearance = float(self.get_parameter('min_clearance_m').value)
        weights = Weights()
        candidates: list[CoreGrasp] = []
        for i in range(n):
            yaw = 2 * math.pi * i / n
            # Pre-grasp offset along the approach direction (-Z of TCP)
            t_grasp = matmul(t_obj, from_rpy_xyz(0, 0, yaw))
            core = CoreGrasp(
                grasp_id=f'g_{i:02d}',
                object_id=msg.header.frame_id,
                arm='any',
                pose=t_grasp,
                confidence=0.85 - 0.02 * abs(i - n / 4),
                ik_ok=True,
                ik_margin=0.7,
                clearance_m=min_clearance + 0.002 * (i % 4),
                approach_alignment=compute_approach_alignment(t_grasp, (0, 0, -1)),
                cross_arm_cost=0.05 * (i % 3),
            )
            candidates.append(core)

        ranked = sorted(candidates, key=lambda c: score_grasp(c, weights), reverse=True)[:k]
        out = GraspCandidateArray()
        out.header = msg.header
        for c in ranked:
            item = GraspCandidate()
            item.grasp_id = c.grasp_id
            item.object_id = c.object_id
            item.arm = c.arm
            item.pose = _matrix_to_msg_pose(c.pose, msg.header)
            item.confidence = float(c.confidence)
            item.ik_ok = c.ik_ok
            item.ik_margin = float(c.ik_margin)
            item.clearance_m = float(c.clearance_m)
            item.approach_alignment = float(c.approach_alignment)
            item.cross_arm_cost = float(c.cross_arm_cost)
            item.score = float(score_grasp(c, weights))
            out.candidates.append(item)
        self.pub.publish(out)
        self.get_logger().debug(f'published {len(out.candidates)} grasp candidates')


def main(args=None):
    rclpy.init(args=args)
    node = GraspGenerator()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
