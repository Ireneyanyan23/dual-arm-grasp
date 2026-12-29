"""Eye-to-hand calibration node (AX=XB, minimal implementation skeleton).

Procedure (real or simulated):
  1. Attach an AprilTag/chessboard to the gripper (known T_gripper_board).
  2. Move the robot through >= 8 diverse poses.
  3. Call /calibration/capture at each pose; the node records TF pairs
     A = T_base_gripper and B = T_camera_board.
  4. Call /calibration/solve to compute X = T_base_camera and publish /tf_static.

Safety: run with low speed, keep the emergency stop within reach, and verify
reprojection residuals (< 2 mm, < 0.5 deg) before using the result.
"""
from __future__ import annotations

import math
import yaml

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener, StaticTransformBroadcaster
from geometry_msgs.msg import TransformStamped

from transforms import inverse_pose, matmul, quaternion_from_matrix, solve_ax_xb


def _tf_to_pose(tf_msg) -> list[list[float]]:
    t = tf_msg.transform.translation
    q = tf_msg.transform.rotation
    w, x, y, z = q.w, q.x, q.y, q.z
    r = [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
         [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
         [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]
    return [[r[i][j] for j in range(3)] + [getattr(t, axis)]
            for i, axis in enumerate(('x', 'y', 'z'))] + [[0, 0, 0, 1]]


class HandEyeCalibration(Node):
    def __init__(self):
        super().__init__('hand_eye_calibration')
        self.declare_parameter('base_frame', 'left_base_link')
        self.declare_parameter('gripper_frame', 'left_tool0')
        self.declare_parameter('camera_frame', 'overhead_camera_link')
        self.declare_parameter('board_frame', 'calib_board')
        self.declare_parameter('output_yaml', '')
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.broadcaster = StaticTransformBroadcaster(self)
        self.a_poses: list = []
        self.b_poses: list = []
        self.create_service(Trigger, 'calibration/capture', self.capture_cb)
        self.create_service(Trigger, 'calibration/solve', self.solve_cb)
        self.get_logger().info('Hand-eye calibration ready (AX=XB)')

    def _lookup(self, target: str, source: str):
        return self.buffer.lookup_transform(target, source, Time(), timeout=rclpy.duration.Duration(seconds=1.0))

    def capture_cb(self, request, response):
        try:
            base = self.get_parameter('base_frame').value
            gripper = self.get_parameter('gripper_frame').value
            camera = self.get_parameter('camera_frame').value
            board = self.get_parameter('board_frame').value
            a_pose = _tf_to_pose(self._lookup(base, gripper))
            b_pose = _tf_to_pose(self._lookup(camera, board))
            self.a_poses.append(a_pose)
            self.b_poses.append(b_pose)
            response.success = True
            response.message = f'captured {len(self.a_poses)} pose pairs'
        except Exception as exc:  # noqa: BLE001
            response.success = False
            response.message = f'capture failed: {exc}'
        return response

    def solve_cb(self, request, response):
        if len(self.a_poses) < 8:
            response.success = False
            response.message = 'need at least 8 diverse pose pairs'
            return response
        # Convert absolute poses into relative motions A_rel = A_j A_i^-1,
        # B_rel = B_j B_i^-1 so that A_rel X = X B_rel with X = T_base_camera.
        a_rel, b_rel = [], []
        for i in range(1, len(self.a_poses)):
            a_rel.append(matmul(self.a_poses[i], inverse_pose(self.a_poses[i - 1])))
            b_rel.append(matmul(self.b_poses[i], inverse_pose(self.b_poses[i - 1])))
        x = solve_ax_xb(a_rel, b_rel)

        tf_msg = TransformStamped()
        tf_msg.header.stamp = self.get_clock().now().to_msg()
        tf_msg.header.frame_id = self.get_parameter('base_frame').value
        tf_msg.child_frame_id = self.get_parameter('camera_frame').value
        tf_msg.transform.translation.x = x[0][3]
        tf_msg.transform.translation.y = x[1][3]
        tf_msg.transform.translation.z = x[2][3]
        q = quaternion_from_matrix([row[:3] for row in x])
        tf_msg.transform.rotation.w, tf_msg.transform.rotation.x = q[0], q[1]
        tf_msg.transform.rotation.y, tf_msg.transform.rotation.z = q[2], q[3]
        self.broadcaster.sendTransform(tf_msg)

        path = self.get_parameter('output_yaml').value
        if path:
            with open(path, 'w', encoding='utf-8') as f:
                yaml.safe_dump({'T_base_camera': x}, f)
        response.success = True
        response.message = (f'solved T_base_camera: t=({x[0][3]:.4f}, {x[1][3]:.4f}, '
                            f'{x[2][3]:.4f}) from {len(a_rel)} pairs')
        self.get_logger().info(response.message)
        return response


def main(args=None):
    rclpy.init(args=args)
    node = HandEyeCalibration()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
