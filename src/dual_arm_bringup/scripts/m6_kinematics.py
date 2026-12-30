#!/usr/bin/env python3
"""Analytic FK/IK for the dual_arm_workcell 6R arm (UR5-like, all-z offsets).

Chain (per arm, URDF order):
  base_joint(fixed) -> joint_1 Rz @z=0.10 -> joint_2 Ry @z=0.14
  -> joint_3 Ry @z=0.42 -> joint_4 Rz @z=0.38 -> joint_5 Ry @z=0.12
  -> joint_6 Rz @z=0.10 -> tool0 -> gripper_base(fixed) @z=0.04
  -> finger joints @z=0.06, fingers span 0.07 along tool z.

With q4 = q6 = 0 the arm is planar: the pitch angle of every link about the
arm's y axis is q2, q2+q3 and q2+q3+q5 respectively, and a link of length L at
pitch a contributes (L*sin a, 0, L*cos a). A top-down grasp therefore needs
q2 + q3 + q5 = pi, which makes the wrist (joint_5) sit exactly 0.22 m above
tool0. The remaining 2-link problem (0.42 / 0.38) is solved in closed form.

Only depends on the standard library so it can also be unit-tested on Windows.
"""
from __future__ import annotations

import math

# Link offsets along the previous link's z axis (metres), URDF dual_arm.urdf.xacro
Z_J1, Z_J2, Z_J3, Z_J4, Z_J5, Z_J6 = 0.10, 0.14, 0.42, 0.38, 0.12, 0.10
UPPER = Z_J3                  # shoulder (joint_2) -> elbow (joint_3), pitch q2
FORE = Z_J4 + Z_J5            # elbow -> wrist pitch (joint_5), pitch q2+q3
                              # (joint_4 rolls about the forearm z, so the 0.12 m
                              #  offset to joint_5 keeps the SAME pitch as the 0.38 m)
WRIST_TO_TOOL = Z_J6          # joint_5 -> tool0, pitch q2+q3+q5
SHOULDER_Z = Z_J1 + Z_J2      # base_link -> shoulder height above the arm base

# Gripper geometry (after the finger-pad fix)
GRIPPER_BASE_Z = 0.04
FINGER_JOINT_Z = 0.06
FINGER_LENGTH = 0.07
# tool0 -> fingertip distance along the tool z axis
TOOL_TO_TIP = GRIPPER_BASE_Z + FINGER_JOINT_Z + FINGER_LENGTH  # 0.17
FINGER_MAX_OPEN = 0.042          # per-finger prismatic stroke -> 84 mm gap

# Arm mounting on the work table (table top = 0.76 m)
ARM_BASES = {
    'left':  (-0.15, -0.25, 0.76, 0.0),
    'right': (0.45, -0.25, 0.76, math.pi),
}

JOINT_LIMITS = [(-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0),
                (-3.0, 3.0), (-1.9, 1.9), (-3.0, 3.0)]


def fk(joints: list[float], arm: str = 'left') -> tuple[tuple[float, float, float], list[list[float]]]:
    """Return (tool0 position, tool0 rotation matrix columns) in the world frame."""
    bx, by, bz, yaw = ARM_BASES[arm]
    q1, q2, q3, q4, q5, q6 = joints
    # Direction (unit vector) of each link in the arm's sagittal plane.
    a1 = q2
    a2 = q2 + q3
    a3 = q2 + q3 + q5
    # Horizontal (radial) and vertical accumulation from the shoulder upwards.
    r = UPPER * math.sin(a1) + FORE * math.sin(a2) + WRIST_TO_TOOL * math.sin(a3)
    h = SHOULDER_Z + UPPER * math.cos(a1) + FORE * math.cos(a2) + WRIST_TO_TOOL * math.cos(a3)
    # The radial direction is set by q1 (base yaw included).
    heading = yaw + q1
    x = bx + r * math.cos(heading)
    y = by + r * math.sin(heading)
    z = bz + h
    # Tool orientation: start from the base yaw + q1, pitch a3 about the arm y,
    # then roll q4 about the forearm z and q6 about the tool z.
    # With q4 = 0 the tool frame is R = Rz(heading) * Ry(a3) * Rz(q6).
    ca, sa = math.cos(a3), math.sin(a3)
    ch, sh = math.cos(heading), math.sin(heading)
    # Rz(heading) * Ry(a3)
    r00, r01, r02 = ch * ca, -sh, ch * sa
    r10, r11, r12 = sh * ca, ch, sh * sa
    r20, r21, r22 = -sa, 0.0, ca
    cq, sq = math.cos(q6), math.sin(q6)
    # columns: tool x = R*(1,0,0), tool y = R*(-sin q6, cos q6, 0), tool z = R*(0,0,1)
    tool_x = (r00, r10, r20)
    tool_y = (-sq * r00 + cq * r01, -sq * r10 + cq * r11, -sq * r20 + cq * r21)
    tool_z = (r02, r12, r22)
    return (x, y, z), [list(tool_x), list(tool_y), list(tool_z)]


def ik_top_down(target_xyz: tuple[float, float, float], object_yaw: float = 0.0,
                arm: str = 'left', elbow_up: bool = True) -> list[float]:
    """Closed-form IK for a vertical (tool z pointing down) grasp.

    ``object_yaw`` rotates the wrist (q6) so the gripper's closing axis (tool y)
    lines up with the object's local y axis, letting the fingers straddle the
    object along its true width.
    """
    bx, by, bz, yaw = ARM_BASES[arm]
    dx, dy = target_xyz[0] - bx, target_xyz[1] - by
    r = math.hypot(dx, dy)
    # Wrist (joint_5) sits WRIST_TO_TOOL above tool0 when the tool points down.
    wrist_z = target_xyz[2] + WRIST_TO_TOOL
    h = wrist_z - (bz + SHOULDER_Z)
    d = math.hypot(r, h)
    if d > UPPER + FORE - 1e-6:
        raise ValueError(f'target out of reach: D={d:.4f} > {UPPER + FORE:.3f} '
                         f'(r={r:.3f}, h={h:.3f})')
    if d < abs(UPPER - FORE) + 1e-6:
        raise ValueError(f'target too close: D={d:.4f}')
    cos_q3 = (d * d - UPPER ** 2 - FORE ** 2) / (2 * UPPER * FORE)
    cos_q3 = max(-1.0, min(1.0, cos_q3))
    # elbow 'up' (q3 > 0) keeps the elbow above the table; the other solution
    # folds the elbow down through the work surface and is rejected by the checker.
    q3 = math.acos(cos_q3) if elbow_up else -math.acos(cos_q3)
    q2 = math.atan2(r, h) - math.atan2(FORE * math.sin(q3), UPPER + FORE * math.cos(q3))
    q5 = math.pi - q2 - q3
    q1 = math.atan2(dy, dx) - yaw
    q1 = (q1 + math.pi) % (2 * math.pi) - math.pi
    # Wrist roll so that tool y == object local y (both horizontal).
    heading = yaw + q1
    # tool x with q6 = 0 and a3 = pi: Rz(heading)*Ry(pi)*(1,0,0) = (-cos h, -sin h, 0)
    ax, ay = -math.cos(heading), -math.sin(heading)
    bxv, byv = -math.sin(heading), math.cos(heading)
    dxv, dyv = -math.sin(object_yaw), math.cos(object_yaw)
    q6 = math.atan2(-(ax * dxv + ay * dyv), bxv * dxv + byv * dyv)
    # The two fingers are symmetric, so the closing axis is a LINE: q6 and
    # q6 + pi describe the same grasp. Wrapping modulo pi keeps |q6| <= pi/2,
    # comfortably inside the wrist limit (soft +/-3.0, hard +/-3.14).
    q6 = (q6 + math.pi / 2) % math.pi - math.pi / 2
    joints = [q1, q2, q3, 0.0, q5, q6]
    for i, (lo, hi) in enumerate(JOINT_LIMITS):
        if not lo - 1e-9 <= joints[i] <= hi + 1e-9:
            raise ValueError(f'joint {i + 1} = {joints[i]:.3f} outside [{lo}, {hi}]')
    return [round(q, 6) for q in joints]


def closure_for_width(width_m: float, squeeze_m: float = 0.0) -> list[float]:
    """Per-finger prismatic target so the pads just touch an object of width_m.

    After the finger-pad fix the gap between the pads is 2*q, so q = width/2.
    """
    q = max(0.0, min(FINGER_MAX_OPEN, width_m / 2.0 - squeeze_m))
    return [round(q, 6), round(q, 6)]
