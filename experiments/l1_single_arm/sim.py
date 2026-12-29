"""L1 single-arm pick-and-place kinematic/perception/contact proxy simulator.

Scope is deliberately explicit: this is a deterministic, stdlib-only proxy of
the ROS 2 + Gazebo workcell (UR5e-like 6 DoF arm, eye-to-hand RGB-D camera,
parallel-jaw gripper). It models the failure mechanisms that matter for A/B
evaluation -- pose estimation noise, hand-eye calibration drift, IK margins,
collision rejection, friction-limited grasp stability and cycle time -- without
requiring ROS 2 or a GPU. Full rigid-body dynamics remains the Gazebo/Isaac Sim
verification step (see docs/DESIGN.md, V3/V5).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
import sys
from pathlib import Path

CORE_DIR = Path(__file__).resolve().parents[2] / 'core'
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from transforms import from_rpy_xyz, inverse_pose, matmul, translation  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))
from policy_api import Observation  # noqa: E402


@dataclass(frozen=True)
class DomainConfig:
    name: str
    label: str
    pos_sigma_m: float
    ang_sigma_deg: float
    calib_trans_m: float
    calib_rot_deg: float
    exec_sigma_m: float
    friction_range: tuple[float, float]
    mass_scale_range: tuple[float, float]
    occlusion_prob: float
    false_detect_prob: float
    depth_hole_prob: float
    latency_ms: float


DOMAINS: dict[str, DomainConfig] = {
    'N0': DomainConfig('N0', '标称环境', 0.0010, 0.6, 0.0005, 0.2,
                       0.0006, (0.55, 0.72), (1.00, 1.00), 0.00, 0.00, 0.00, 0),
    'N1': DomainConfig('N1', '轻度扰动', 0.0020, 1.2, 0.0012, 0.5,
                       0.0012, (0.45, 0.72), (1.00, 1.08), 0.04, 0.01, 0.04, 10),
    'N2': DomainConfig('N2', '中度扰动', 0.0035, 2.4, 0.0022, 1.0,
                       0.0020, (0.34, 0.72), (1.00, 1.18), 0.10, 0.03, 0.10, 25),
    'N3': DomainConfig('N3', '强压力扰动', 0.0055, 4.0, 0.0038, 1.8,
                       0.0030, (0.26, 0.72), (1.00, 1.30), 0.18, 0.06, 0.18, 50),
}


@dataclass(frozen=True)
class ObjectSpec:
    object_id: str
    object_class: str
    size_m: tuple[float, float, float]
    mass_kg: float
    friction: float
    symmetric: bool = False


OBJECTS: tuple[ObjectSpec, ...] = (
    ObjectSpec('cube_01', 'cube', (0.045, 0.045, 0.045), 0.12, 0.65),
    ObjectSpec('cyl_01', 'cylinder', (0.044, 0.044, 0.060), 0.18, 0.55, True),
    ObjectSpec('key_01', 'hex_key', (0.062, 0.030, 0.026), 0.09, 0.72),
)

# Workcell geometry, consistent with dual_arm_description/urdf/dual_arm.urdf.xacro
TRAY_CENTER = (-0.32, 0.18, 0.78)
TRAY_HALF = (0.15, 0.12)
TRAY_WALL_H = 0.030
TABLE_Z = 0.76
PLACE_TARGET = (0.25, 0.30, 0.80)
SHOULDER = (0.0, 0.0, 0.30)
REACH_MIN, REACH_MAX = 0.22, 0.78
NOMINAL_CAMERA = from_rpy_xyz(math.pi, 0.0, 0.0, 0.0, -0.05, 1.35)
GRIP_MAX_FORCE_N = 12.0
GRIP_ADAPTIVE_FORCE_N = 22.0
GRIP_OPENING_M = 0.085
GRIP_FINGER_OFFSET_Z = 0.020
G = 9.81


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def gauss(rng: random.Random, sigma: float) -> float:
    return rng.gauss(0.0, sigma)


def pose_delta(pose: list[list[float]], dx: float, dy: float, dz: float,
               dr: float, dp: float, dyaw: float) -> list[list[float]]:
    """Left-multiply a small position + RPY perturbation onto a pose."""
    return matmul(translation(dx, dy, dz), matmul(from_rpy_xyz(dr, dp, dyaw), pose))


def ik_margin(pose: list[list[float]]) -> tuple[bool, float]:
    """Analytic UR5e-like kinematic reachability proxy with joint-limit margin."""
    x, y, z = pose[0][3], pose[1][3], pose[2][3]
    d = math.sqrt(x * x + y * y + (z - SHOULDER[2]) ** 2)
    m_reach = min((d - REACH_MIN) / 0.10, (REACH_MAX - d) / 0.10)
    m_height = (z - (TABLE_Z + 0.015)) / 0.05
    m_sector = (y + 0.22) / 0.10
    margin = clamp(min(m_reach, m_height, m_sector, 1.0), 0.0, 1.0)
    return (margin > 0.02, margin)


def obstacle_clearance(grasp_pose: list[list[float]],
                       distractors: list[tuple[float, float, float]]
                       ) -> float:
    """Minimum lateral distance from TCP to tray wall / distractor cylinders."""
    x, y, z = grasp_pose[0][3], grasp_pose[1][3], grasp_pose[2][3]
    tx, ty = TRAY_CENTER[0], TRAY_CENTER[1]
    wall = min(TRAY_HALF[0] - abs(x - tx), TRAY_HALF[1] - abs(y - ty))
    others = [math.hypot(x - ox, y - oy) - orad for ox, oy, orad in distractors]
    return max(0.0, min([wall] + others))


def segment_collides(p0: tuple[float, float, float],
                     p1: tuple[float, float, float],
                     distractors: list[tuple[float, float, float]]) -> bool:
    """Straight-line Cartesian segment check against table, tray wall, distractors."""
    steps = 16
    tx, ty = TRAY_CENTER[0], TRAY_CENTER[1]
    for i in range(steps + 1):
        a = i / steps
        x = p0[0] + a * (p1[0] - p0[0])
        y = p0[1] + a * (p1[1] - p0[1])
        z = p0[2] + a * (p1[2] - p0[2])
        if z < TABLE_Z + 0.005:
            return True
        # Tray wall band: near perimeter and below wall top
        in_x = abs(x - tx) <= TRAY_HALF[0] + 0.012
        in_y = abs(y - ty) <= TRAY_HALF[1] + 0.012
        near_wall_x = abs(abs(x - tx) - TRAY_HALF[0]) <= 0.012
        near_wall_y = abs(abs(y - ty) - TRAY_HALF[1]) <= 0.012
        if z < TRAY_CENTER[2] + TRAY_WALL_H and in_x and in_y and (near_wall_x or near_wall_y):
            return True
        for ox, oy, orad in distractors:
            if z < TRAY_CENTER[2] + 0.08 and math.hypot(x - ox, y - oy) < orad + 0.012:
                return True
    return False


@dataclass
class Episode:
    seed: int
    domain: str
    obj: ObjectSpec
    true_pose: list[list[float]]
    est_pose: list[list[float]]
    camera_pose: list[list[float]]
    true_camera: list[list[float]]
    true_mass_kg: float
    true_friction: float
    confidence: float
    occlusion_ratio: float
    depth_valid_ratio: float
    hallucinated: bool
    distractors: list[tuple[float, float, float]]
    observation: Observation


def generate_episode(seed: int, domain_name: str) -> Episode:
    """Generate one auditable, deterministic L1 episode with full ground truth."""
    cfg = DOMAINS[domain_name]
    rng = random.Random(seed)
    spec = OBJECTS[seed % len(OBJECTS)]

    # Two distractors at fixed tray corners for clearance / collision variation
    distractors = [
        (TRAY_CENTER[0] - 0.095, TRAY_CENTER[1] - 0.072, 0.022),
        (TRAY_CENTER[0] + 0.105, TRAY_CENTER[1] + 0.075, 0.020),
    ]
    # Rejection sampling: target never spawns inside a distractor footprint
    for _ in range(60):
        ox = TRAY_CENTER[0] + rng.uniform(-TRAY_HALF[0] + 0.045, TRAY_HALF[0] - 0.045)
        oy = TRAY_CENTER[1] + rng.uniform(-TRAY_HALF[1] + 0.045, TRAY_HALF[1] - 0.045)
        if all(math.hypot(ox - dx, oy - dy) > dr + 0.040 for dx, dy, dr in distractors):
            break
    yaw = rng.uniform(-math.pi, math.pi)
    tilt = rng.uniform(-4.0, 4.0)
    roll = rng.uniform(-4.0, 4.0)
    true_pose = from_rpy_xyz(math.radians(roll), math.radians(tilt), yaw,
                             ox, oy, TRAY_CENTER[2] + spec.size_m[2] / 2)

    # Calibrated camera differs from nominal by hand-eye residual
    cal_rot = math.radians(rng.uniform(-cfg.calib_rot_deg, cfg.calib_rot_deg))
    true_camera = matmul(NOMINAL_CAMERA, from_rpy_xyz(0.0, 0.0, cal_rot,
                         gauss(rng, cfg.calib_trans_m),
                         gauss(rng, cfg.calib_trans_m), 0.0))
    cam_rot_err = math.radians(rng.uniform(-cfg.calib_rot_deg, cfg.calib_rot_deg))
    camera_pose = matmul(true_camera, from_rpy_xyz(0.0, 0.0, cam_rot_err,
                         gauss(rng, cfg.calib_trans_m),
                         gauss(rng, cfg.calib_trans_m), 0.0))

    # Perception noise + occlusion + hallucination
    est_pose = pose_delta(true_pose,
                          gauss(rng, cfg.pos_sigma_m), gauss(rng, cfg.pos_sigma_m),
                          gauss(rng, cfg.pos_sigma_m * 0.7),
                          math.radians(gauss(rng, cfg.ang_sigma_deg * 0.5)),
                          math.radians(gauss(rng, cfg.ang_sigma_deg * 0.5)),
                          math.radians(gauss(rng, cfg.ang_sigma_deg)))
    hallucinated = rng.random() < cfg.false_detect_prob
    if hallucinated:
        ang = rng.uniform(0, 2 * math.pi)
        shift = rng.uniform(0.025, 0.060)
        est_pose = pose_delta(est_pose, shift * math.cos(ang), shift * math.sin(ang),
                              0.0, 0.0, 0.0, math.radians(rng.uniform(-25, 25)))

    occlusion = rng.uniform(0.25, 0.60) if rng.random() < cfg.occlusion_prob else 0.0
    depth_holes = rng.random() < cfg.depth_hole_prob
    depth_valid = clamp(1.0 - occlusion - (0.18 if depth_holes else 0.0), 0.15, 1.0)
    confidence = clamp(1.0 - cfg.pos_sigma_m / 0.012 - occlusion * 0.75
                       - (0.12 if depth_holes else 0.0)
                       - (0.35 if hallucinated else 0.0), 0.08, 0.99)

    true_mass = spec.mass_kg * rng.uniform(*cfg.mass_scale_range)
    true_friction = clamp(spec.friction * rng.uniform(*cfg.friction_range) / 0.65, 0.15, 0.85)
    friction_est = clamp(true_friction + gauss(rng, 0.04 * (1.0 + cfg.pos_sigma_m / 0.005)),
                         0.12, 0.90)

    # 4-frame observation history for temporal policies (ACT / Diffusion).
    # Uses an independent RNG stream so L1/V2 seeds and results stay unchanged.
    hist_rng = random.Random(seed * 104729 + 7)
    pose_history = []
    for _ in range(4):
        pose_history.append(pose_delta(
            true_pose,
            gauss(hist_rng, cfg.pos_sigma_m), gauss(hist_rng, cfg.pos_sigma_m),
            gauss(hist_rng, cfg.pos_sigma_m * 0.7),
            math.radians(gauss(hist_rng, cfg.ang_sigma_deg * 0.5)),
            math.radians(gauss(hist_rng, cfg.ang_sigma_deg * 0.5)),
            math.radians(gauss(hist_rng, cfg.ang_sigma_deg))))

    obs = Observation(
        episode_id=seed, object_id=spec.object_id, object_class=spec.object_class,
        estimated_pose=est_pose, perception_confidence=confidence,
        occlusion_ratio=occlusion, depth_valid_ratio=depth_valid,
        camera_pose=camera_pose,
        tray_bounds=(TRAY_CENTER[0] - TRAY_HALF[0], TRAY_CENTER[0] + TRAY_HALF[0],
                     TRAY_CENTER[1] - TRAY_HALF[1], TRAY_CENTER[1] + TRAY_HALF[1]),
        place_target=PLACE_TARGET, friction_estimate=friction_est,
        mass_estimate_kg=spec.mass_kg * 1.05,
        extras={'distractors': distractors, 'domain': domain_name,
                'pose_history': pose_history},
    )
    return Episode(seed, domain_name, spec, true_pose, est_pose, camera_pose,
                   true_camera, true_mass, true_friction, confidence, occlusion,
                   depth_valid, hallucinated, distractors, obs)


def required_grip_force(mass_kg: float, friction: float, lateral_offset_m: float) -> float:
    """Dynamic grip force with friction-cone degradation under eccentric grasp.

    Traffic acceleration factor 3.0 covers lift + transport transients;
    eccentricity reduces the effective friction coefficient of the finger pads.
    """
    eccentric = 1.0 + 1.5 * lateral_offset_m / 0.020
    return mass_kg * G * 1.30 * eccentric / max(2.0 * friction, 1e-3)


def execute_action(ep: Episode, action, planning_time_s: float, plan_ok: bool,
                   variant: str) -> dict:
    """Execute one action against ground-truth physics and produce a trial record."""
    cfg = DOMAINS[ep.domain]
    rng = random.Random(ep.seed * 7919 + 13)
    distractors = ep.distractors

    # Compute true misalignment between selected grasp and true object center
    gx, gy, gz = action.grasp_pose[0][3], action.grasp_pose[1][3], action.grasp_pose[2][3]
    tx, ty, tz = ep.true_pose[0][3], ep.true_pose[1][3], ep.true_pose[2][3]

    # Approach segment collision rejection (planning layer)
    ox, oy = action.metadata.get('approach_offset', (0.0, 0.0))
    approach_start = (gx + ox, gy + oy, gz + 0.10)
    approach_end = (gx, gy, gz)
    if segment_collides(approach_start, approach_end, distractors):
        # Planning-layer rejection: never execute a colliding trajectory.
        return _trial(ep, action, variant, False, 'PLAN_FAIL', planning_time_s,
                      False, 0.0, 0.0, 0.25 + planning_time_s + 1.2, 0, 0)

    # Visual servo reduces perception residual when the estimate is inliers
    residual = math.hypot(gx - tx, gy - ty)
    if action.visual_servo and not ep.hallucinated and residual < 0.030:
        gx = tx + (gx - tx) * 0.20
        gy = ty + (gy - ty) * 0.20
        gz = tz + GRIP_FINGER_OFFSET_Z + (gz - tz - GRIP_FINGER_OFFSET_Z) * 0.20

    # Actuator execution error
    gx += gauss(rng, cfg.exec_sigma_m)
    gy += gauss(rng, cfg.exec_sigma_m)
    gz += gauss(rng, cfg.exec_sigma_m * 0.6)

    lateral = math.hypot(gx - tx, gy - ty)
    vertical = abs(gz - (tz + GRIP_FINGER_OFFSET_Z))
    f_req = required_grip_force(ep.true_mass_kg, ep.true_friction, lateral)
    f_cmd = action.grip_force_n

    safety_holds = 0
    if f_cmd > 48.0:
        safety_holds += 1
        return _trial(ep, action, variant, False, 'SAFETY_HOLD', planning_time_s,
                      plan_ok, 1000 * lateral, 0.0, 0.0, 0, safety_holds)

    if vertical > 0.020:
        reason = 'GRASP_MISS'
    elif lateral > 0.022 or f_req > f_cmd:
        reason = 'GRASP_SLIP'
    else:
        reason = 'OK'

    # Place accuracy: grasp offset + transport + placement execution error
    place_err_x = (gx - tx) + gauss(rng, cfg.exec_sigma_m * 0.8)
    place_err_y = (gy - ty) + gauss(rng, cfg.exec_sigma_m * 0.8)
    place_err_z = gauss(rng, cfg.exec_sigma_m * 0.7)
    pose_err_mm = 1000.0 * math.sqrt(place_err_x ** 2 + place_err_y ** 2 + place_err_z ** 2)
    if ep.obj.symmetric:
        pose_err_mm *= 0.72  # ADD-S symmetry concession
    angle_err_deg = cfg.ang_sigma_deg * 0.60 + (18.0 if ep.hallucinated else 0.0)

    if reason == 'OK' and (pose_err_mm > 10.0 or angle_err_deg > 8.0):
        reason = 'PLACE_ERROR'
    if not plan_ok:
        reason = 'PLAN_FAIL'

    # Cycle time model (motion phases + perception + planning + communication latency)
    motion_base = 1.2 + 0.4 + 0.9 + 2.4 + 0.8
    retry_time = action.retries * 3.6
    cycle = 0.25 + planning_time_s + motion_base + retry_time + 3 * cfg.latency_ms / 1000.0
    return _trial(ep, action, variant, reason == 'OK', reason, planning_time_s,
                  plan_ok, round(pose_err_mm, 3), round(angle_err_deg, 3),
                  round(cycle, 3), 0, safety_holds,
                  required_force_n=round(f_req, 2), lateral_offset_m=round(lateral, 5))


def _trial(ep: Episode, action, variant: str, success: bool, reason: str,
           planning_time_s: float, plan_ok: bool, pose_error_mm: float,
           angle_error_deg: float, cycle_time_s: float, collisions: int,
           safety_holds: int, **extra) -> dict:
    row = {
        'episode_id': ep.seed,
        'policy': variant,
        'domain': ep.domain,
        'object_class': ep.obj.object_class,
        'grasp_id': action.grasp_id,
        'success': success,
        'failure_reason': reason,
        'pose_error_mm': round(pose_error_mm, 3),
        'angle_error_deg': round(angle_error_deg, 3),
        'cycle_time_s': round(cycle_time_s, 3),
        'planning_time_s': round(planning_time_s, 4),
        'plan_ok': plan_ok,
        'collisions': collisions,
        'safety_holds': safety_holds,
        'confidence': round(ep.confidence, 3),
        'occlusion': round(ep.occlusion_ratio, 3),
        'true_friction': round(ep.true_friction, 3),
        'true_mass_kg': round(ep.true_mass_kg, 4),
        'hallucinated': ep.hallucinated,
        'grip_force_n': action.grip_force_n,
        'visual_servo': action.visual_servo,
        'retries': action.retries,
    }
    row.update(extra)
    return row
