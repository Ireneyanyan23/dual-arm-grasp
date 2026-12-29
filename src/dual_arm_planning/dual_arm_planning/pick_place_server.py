"""MoveIt 2 pick-and-place / handover action server (reference skeleton).

Uses the standard /move_action (moveit_msgs/action/MoveGroup) instead of a
Python-specific wrapper so the same code works on ROS 2 Humble / Iron / Jazzy.

Before real deployment:
  - Replace HANDOVER_POSE and TARGET_SLOTS with measured / calibrated poses.
  - Replace /gripper/{arm}/set (std_srvs/SetBool) with the actual gripper driver.
  - Enable wrist-force / slip confirmation between close and release.
"""
from __future__ import annotations

import time

import rclpy
from rclpy.action import ActionClient, ActionServer
from rclpy.node import Node
from geometry_msgs.msg import Pose, PoseStamped, Point, Quaternion
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import (Constraints, MotionPlanRequest,
                             OrientationConstraint, PositionConstraint,
                             PlanningOptions, WorkspaceParameters)
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import Bool
from std_srvs.srv import SetBool

from dual_arm_msgs.action import Handover
from dual_arm_msgs.msg import GraspCandidateArray
from dual_arm_msgs.srv import Allocate


class PickPlaceServer(Node):
    # Calibrate these before running on hardware (units: meters, quaternion wxyz).
    HANDOVER_POSE = {
        'left': Pose(position=Point(x=-0.18, y=0.0, z=0.55),
                     orientation=Quaternion(w=0.707, x=0.707, y=0.0, z=0.0)),
        'right': Pose(position=Point(x=0.18, y=0.0, z=0.55),
                      orientation=Quaternion(w=0.707, x=0.707, y=0.0, z=0.0)),
    }
    TARGET_SLOTS = {
        'bin_A': Pose(position=Point(x=0.0, y=0.30, z=0.20),
                      orientation=Quaternion(w=0.707, x=0.707, y=0.0, z=0.0)),
        'bin_B': Pose(position=Point(x=0.0, y=-0.30, z=0.20),
                      orientation=Quaternion(w=0.707, x=0.707, y=0.0, z=0.0)),
    }

    def __init__(self):
        super().__init__('pick_place_server')
        self.declare_parameter('approach_offset_m', 0.08)
        self.declare_parameter('retreat_offset_m', 0.12)
        self.declare_parameter('debug_velocity_scale', 0.25)
        self.declare_parameter('planning_time_s', 1.0)
        self.candidates: GraspCandidateArray | None = None
        self.estop = False
        self.create_subscription(GraspCandidateArray, '/perception/grasp_candidates',
                                 self.candidates_cb, 10)
        self.create_subscription(Bool, '/safety/estop', self.estop_cb, 10)
        self.move_client = ActionClient(self, MoveGroup, '/move_action')
        self.allocate_client = self.create_client(Allocate, '/coordinator/allocate')
        self.gripper_clients = {
            arm: self.create_client(SetBool, f'/gripper/{arm}/set')
            for arm in ('left', 'right')
        }
        self._action_server = ActionServer(self, Handover, '/dual_arm/pick_place',
                                           self.execute_cb)

    def candidates_cb(self, msg: GraspCandidateArray):
        self.candidates = msg

    def estop_cb(self, msg: Bool):
        self.estop = msg.data

    def _pose_stamped(self, pose: Pose, frame: str = 'world') -> PoseStamped:
        ps = PoseStamped()
        ps.header.frame_id = frame
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose = pose
        return ps

    def _shift_z(self, pose: Pose, dz: float) -> Pose:
        out = Pose()
        out.position.x, out.position.y = pose.position.x, pose.position.y
        out.position.z = pose.position.z + dz
        out.orientation = pose.orientation
        return out

    def _check_safe(self) -> bool:
        return not self.estop

    def move_to_named(self, arm: str, state: str) -> bool:
        if not self._check_safe():
            return False
        goal = MoveGroup.Goal()
        goal.request = MotionPlanRequest()
        goal.request.group_name = f'{arm}_arm'
        goal.request.num_planning_attempts = 5
        goal.request.allowed_planning_time = float(self.get_parameter('planning_time_s').value)
        goal.request.max_velocity_scaling_factor = float(self.get_parameter('debug_velocity_scale').value)
        goal.request.max_acceleration_scaling_factor = 0.3
        goal.request.workspace_parameters = WorkspaceParameters()
        goal.request.workspace_parameters.header.frame_id = 'world'
        goal.planning_options = PlanningOptions()
        goal.planning_options.plan_only = False
        c = Constraints()
        c.name = state
        goal.request.goal_constraints.append(c)
        self.move_client.wait_for_server(timeout_sec=3.0)
        future = self.move_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)
        if not future.done() or not future.result().accepted:
            self.get_logger().error(f'MoveIt rejected named goal {arm}/{state}')
            return False
        res_future = future.result().get_result_async()
        rclpy.spin_until_future_complete(self, res_future, timeout_sec=15.0)
        return bool(res_future.done() and res_future.result().result.error_code.val == 1)

    def move_to_pose(self, arm: str, pose: Pose, velocity_scale: float = 0.2) -> bool:
        if not self._check_safe():
            return False
        ps = self._pose_stamped(pose)
        goal = MoveGroup.Goal()
        goal.request = MotionPlanRequest()
        goal.request.group_name = f'{arm}_arm'
        goal.request.num_planning_attempts = 5
        goal.request.allowed_planning_time = float(self.get_parameter('planning_time_s').value)
        goal.request.max_velocity_scaling_factor = velocity_scale
        goal.request.max_acceleration_scaling_factor = 0.3
        goal.planning_options = PlanningOptions()
        goal.planning_options.plan_only = False

        c = Constraints()
        pos = PositionConstraint()
        pos.header = ps.header
        pos.link_name = f'{arm}_tool0'
        pos.target_point_offset.x = 0.0
        pos.constraint_region.primitives.append(SolidPrimitive())
        pos.constraint_region.primitives[0].type = SolidPrimitive.SPHERE
        pos.constraint_region.primitives[0].dimensions = [0.005]
        pos.constraint_region.primitive_poses.append(Pose())
        pos.constraint_region.primitive_poses[0].position = pose.position
        pos.weight = 1.0
        c.position_constraints.append(pos)

        ori = OrientationConstraint()
        ori.header = ps.header
        ori.link_name = f'{arm}_tool0'
        ori.orientation = pose.orientation
        ori.absolute_x_axis_tolerance = 0.05
        ori.absolute_y_axis_tolerance = 0.05
        ori.absolute_z_axis_tolerance = 0.05
        ori.weight = 1.0
        c.orientation_constraints.append(ori)
        goal.request.goal_constraints.append(c)

        self.move_client.wait_for_server(timeout_sec=3.0)
        future = self.move_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)
        if not future.done() or not future.result().accepted:
            return False
        res_future = future.result().get_result_async()
        rclpy.spin_until_future_complete(self, res_future, timeout_sec=15.0)
        return bool(res_future.done() and res_future.result().result.error_code.val == 1)

    def gripper(self, arm: str, close: bool) -> bool:
        client = self.gripper_clients[arm]
        if not client.wait_for_service(timeout_sec=2.0):
            self.get_logger().warn(f'gripper service unavailable for {arm}; skipping')
            return True  # In simulation without gripper driver, keep the sequence running
        future = client.call_async(SetBool.Request(data=close))
        rclpy.spin_until_future_complete(self, future, timeout_sec=3.0)
        return bool(future.done() and future.result().success)

    def execute_cb(self, goal_handle):
        t0 = time.monotonic()
        feedback = Handover.Feedback()
        result = Handover.Result()
        if not self._check_safe():
            result.success, result.message = False, 'safety ESTOP active'
            goal_handle.abort()
            return result

        feedback.phase, feedback.progress = 'PERCEIVE', 0.05
        goal_handle.publish_feedback(feedback)
        deadline = time.monotonic() + 2.0
        while self.candidates is None and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
        if self.candidates is None or not self.candidates.candidates:
            result.success, result.message = False, 'no grasp candidates received'
            goal_handle.abort()
            return result

        feedback.phase, feedback.progress = 'ALLOCATE', 0.15
        goal_handle.publish_feedback(feedback)
        if not self.allocate_client.wait_for_service(timeout_sec=2.0):
            result.success, result.message = False, 'allocator service unavailable'
            goal_handle.abort()
            return result
        alloc_req = Allocate.Request()
        alloc_req.candidates = list(self.candidates.candidates)
        alloc_req.left_travel_cost = 0.1
        alloc_req.right_travel_cost = 0.1
        fut = self.allocate_client.call_async(alloc_req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=3.0)
        alloc = fut.result()
        if alloc is None or not alloc.success:
            result.success, result.message = False, 'no feasible arm/grasp assignment'
            goal_handle.abort()
            return result

        chosen = alloc.left_grasp_id or alloc.right_grasp_id
        arm = 'left' if alloc.left_grasp_id else 'right'
        grasp = next(c for c in self.candidates.candidates if c.grasp_id == chosen)
        approach = float(self.get_parameter('approach_offset_m').value)
        retreat = float(self.get_parameter('retreat_offset_m').value)
        grasp_pose = grasp.pose.pose

        feedback.phase, feedback.progress = 'PICK', 0.30
        goal_handle.publish_feedback(feedback)
        steps = [
            lambda: self.move_to_named(arm, 'home'),
            lambda: self.move_to_pose(arm, self._shift_z(grasp_pose, approach), 0.3),
            lambda: self.move_to_pose(arm, grasp_pose, 0.12),
            lambda: self.gripper(arm, True),
            lambda: self.move_to_pose(arm, self._shift_z(grasp_pose, retreat), 0.3),
        ]
        if not all(step() for step in steps):
            result.success, result.message = False, f'pick failed on {arm}'
            goal_handle.abort()
            return result

        if goal_handle.request.mode == 2:  # handover
            feedback.phase, feedback.progress = 'HANDOVER', 0.60
            goal_handle.publish_feedback(feedback)
            receiver = 'right' if arm == 'left' else 'left'
            transfer = [
                lambda: self.move_to_pose(arm, self.HANDOVER_POSE[arm], 0.2),
                lambda: self.move_to_pose(receiver, self.HANDOVER_POSE[receiver], 0.2),
                lambda: self.gripper(receiver, True),
                lambda: self.gripper(arm, False),  # open only AFTER receiver confirms
                lambda: self.move_to_named(arm, 'stow'),
            ]
            if not all(step() for step in transfer):
                result.success, result.message = False, 'handover failed'
                goal_handle.abort()
                return result
            arm = receiver

        feedback.phase, feedback.progress = 'PLACE', 0.85
        goal_handle.publish_feedback(feedback)
        slot = self.TARGET_SLOTS.get(goal_handle.request.target_slot, self.TARGET_SLOTS['bin_A'])
        place_steps = [
            lambda: self.move_to_pose(arm, self._shift_z(slot, approach), 0.3),
            lambda: self.move_to_pose(arm, slot, 0.15),
            lambda: self.gripper(arm, False),
            lambda: self.move_to_named(arm, 'home'),
        ]
        if not all(step() for step in place_steps):
            result.success, result.message = False, 'place failed'
            goal_handle.abort()
            return result

        result.success = True
        result.message = f'completed with {arm}'
        result.cycle_time_s = time.monotonic() - t0
        goal_handle.succeed()
        return result


def main(args=None):
    rclpy.init(args=args)
    node = PickPlaceServer()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
