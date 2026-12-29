"""ROS 2 service wrapping core.task_allocator.allocate_parallel."""
from __future__ import annotations

import rclpy
from rclpy.node import Node
from dual_arm_msgs.msg import GraspCandidate
from dual_arm_msgs.srv import Allocate
from grasp_scoring import GraspCandidate as CoreGrasp
from task_allocator import allocate_parallel


class TaskAllocatorNode(Node):
    def __init__(self):
        super().__init__('task_allocator_node')
        self.create_service(Allocate, '/coordinator/allocate', self.allocate_cb)

    def allocate_cb(self, request: Allocate.Request, response: Allocate.Response):
        candidates = [CoreGrasp(
            grasp_id=c.grasp_id, object_id=c.object_id, arm=c.arm, pose=None,
            confidence=c.confidence, ik_ok=c.ik_ok, ik_margin=c.ik_margin,
            clearance_m=c.clearance_m, approach_alignment=c.approach_alignment,
            cross_arm_cost=c.cross_arm_cost,
        ) for c in request.candidates]
        result = allocate_parallel(
            candidates,
            {'left': request.left_travel_cost, 'right': request.right_travel_cost},
            require_both_arms=request.require_both_arms,
        )
        response.success = result.feasible
        response.status = result.status
        response.left_grasp_id = (result.assignments['left'].grasp_id
                                  if result.assignments['left'] else '')
        response.right_grasp_id = (result.assignments['right'].grasp_id
                                   if result.assignments['right'] else '')
        response.left_score = result.scores['left']
        response.right_score = result.scores['right']
        return response


def main(args=None):
    rclpy.init(args=args)
    node = TaskAllocatorNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
