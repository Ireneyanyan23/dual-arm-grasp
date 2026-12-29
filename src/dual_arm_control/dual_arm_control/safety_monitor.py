"""ROS 2 safety monitor: wraps core.safety_fsm.SafetyMonitor.

Subscribes:
  /joint_states, /hardware/estop, /telemetry/heartbeat, /wrench/{left,right}
Publishes:
  /safety/estop (std_msgs/Bool, transient_local), /safety/state (std_msgs/String)

Hardware emergency stop is an independent electrical circuit; this node is a
software redundancy layer only.
"""
from __future__ import annotations

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from geometry_msgs.msg import WrenchStamped
from std_msgs.msg import Bool, String

from safety_fsm import Event, SafetyLimits, SafetyMonitor, State


class SafetyMonitorNode(Node):
    def __init__(self):
        super().__init__('safety_monitor')
        self.declare_parameter('watchdog_timeout_s', 0.2)
        self.declare_parameter('max_force_n', 60.0)
        self.declare_parameter('max_velocity_scale', 1.0)
        self.declare_parameter('joint_limit_margin_rad', 0.08)
        limits = SafetyLimits(
            max_force_n=float(self.get_parameter('max_force_n').value),
            max_velocity_scale=float(self.get_parameter('max_velocity_scale').value),
            watchdog_timeout_s=float(self.get_parameter('watchdog_timeout_s').value),
        )
        self.fsm = SafetyMonitor(limits)
        self.fsm.dispatch(Event.ARM)
        self.hardware_estop = False
        self.latest_force = 0.0
        self.joint_positions: dict[str, list[float]] = {}
        self.latched_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                      durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
        self.estop_pub = self.create_publisher(Bool, '/safety/estop', self.latched_qos)
        self.state_pub = self.create_publisher(String, '/safety/state', 10)
        self.create_subscription(Bool, '/hardware/estop', self.hw_estop_cb, 10)
        self.create_subscription(JointState, '/joint_states', self.joints_cb, 10)
        self.create_subscription(Bool, '/telemetry/heartbeat', self.heartbeat_cb, 10)
        for arm in ('left', 'right'):
            self.create_subscription(WrenchStamped, f'/wrench/{arm}', self.wrench_cb, 10)
        self.create_timer(0.01, self.tick_cb)  # 100 Hz

    def hw_estop_cb(self, msg: Bool):
        self.hardware_estop = msg.data

    def heartbeat_cb(self, msg: Bool):
        if msg.data:
            self.fsm.heartbeat(self.get_clock().now().nanoseconds * 1e-9)

    def joints_cb(self, msg: JointState):
        margin = float(self.get_parameter('joint_limit_margin_rad').value)
        self.joint_positions = {'left': [], 'right': []}
        for name, pos in zip(msg.name, msg.position):
            if name.endswith('_joint_6') or '_finger_' in name:
                continue
            group = 'left' if name.startswith('left_') else 'right'
            self.joint_positions.setdefault(group, []).append(pos)
            lo, hi = self.fsm.limits.joint_min.get(group), self.fsm.limits.joint_max.get(group)
            if lo is None or hi is None or len(lo) != len(self.joint_positions[group]):
                lo = [-3.05 + margin] * 6
                hi = [3.05 - margin] * 6
                self.fsm.limits.joint_min[group] = lo
                self.fsm.limits.joint_max[group] = hi

    def wrench_cb(self, msg: WrenchStamped):
        f = msg.wrench.force
        self.latest_force = max(self.latest_force,
                                (f.x ** 2 + f.y ** 2 + f.z ** 2) ** 0.5)

    def tick_cb(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        result = self.fsm.tick(now, joints=self.joint_positions,
                               force_n=self.latest_force,
                               hardware_estop=self.hardware_estop)
        self.latest_force = 0.0
        self.estop_pub.publish(Bool(data=(result == 'ESTOP')))
        self.state_pub.publish(String(data=f'{result}:{self.fsm.last_fault}'))
        if result == 'HOLD' and self.fsm.state is State.HOLD:
            self.get_logger().warn(f'Safety HOLD: {self.fsm.last_fault}')


def main(args=None):
    rclpy.init(args=args)
    node = SafetyMonitorNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
