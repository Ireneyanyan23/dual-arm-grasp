"""M6 Gazebo physics re-run configuration, aligned with L1 proxy (sim.py).

All domains, objects, workcell geometry and grip-force formulas are copied from
``experiments/l1_single_arm/sim.py`` so that the Gazebo rigid-body run is
directly comparable to the L1/V2 proxy evaluation on the same episode seeds.

Physics additions specific to M6 (not present in the proxy):
  * ODE quickstep solver, 1 kHz step, 50 iterations
  * Coulomb friction (mu / mu2) on table, tray, object surfaces and finger pads
  * Soft (compliant) finger-pad contact: kp / kd / max_vel
  * D435i-like depth camera Gaussian noise + depth-hole dropout
  * Wrist 6-axis force/torque sensor Gaussian noise
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random

# ---------------------------------------------------------------------------
# Workcell geometry (identical to experiments/l1_single_arm/sim.py)
# ---------------------------------------------------------------------------
TRAY_CENTER = (-0.32, 0.18, 0.78)
TRAY_HALF = (0.15, 0.12)
TRAY_WALL_H = 0.030
TABLE_Z = 0.76
PLACE_TARGET = (0.25, 0.30, 0.80)
GRIP_MAX_FORCE_N = 12.0
GRIP_ADAPTIVE_FORCE_N = 22.0
GRIP_SAFETY_LIMIT_N = 48.0
GRIP_OPENING_M = 0.085
GRIP_FINGER_OFFSET_Z = 0.020
G = 9.81

WORLD_NAME = 'dual_arm_m6'
EPISODE_SEED = 20261228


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
    # Gazebo-specific physical/knobs for this domain
    depth_stddev_m: float
    ft_force_stddev_n: float
    ft_torque_stddev_nm: float
    solver_iterations: int
    contact_kp_scale: float


DOMAINS: dict[str, DomainConfig] = {
    'N0': DomainConfig('N0', '标称环境', 0.0010, 0.6, 0.0005, 0.2,
                       0.0006, (0.55, 0.72), (1.00, 1.00), 0.00, 0.00, 0.00, 0,
                       0.0008, 0.02, 0.002, 60, 1.00),
    'N1': DomainConfig('N1', '轻度扰动', 0.0020, 1.2, 0.0012, 0.5,
                       0.0012, (0.45, 0.72), (1.00, 1.08), 0.04, 0.01, 0.04, 10,
                       0.0015, 0.05, 0.005, 50, 0.90),
    'N2': DomainConfig('N2', '中度扰动', 0.0035, 2.4, 0.0022, 1.0,
                       0.0020, (0.34, 0.72), (1.00, 1.18), 0.10, 0.03, 0.10, 25,
                       0.0028, 0.12, 0.012, 40, 0.75),
    'N3': DomainConfig('N3', '强压力扰动', 0.0055, 4.0, 0.0038, 1.8,
                       0.0030, (0.26, 0.72), (1.00, 1.30), 0.18, 0.06, 0.18, 50,
                       0.0045, 0.25, 0.025, 30, 0.60),
}


@dataclass(frozen=True)
class ObjectSpec:
    object_id: str
    object_class: str
    size_m: tuple[float, float, float]
    mass_kg: float
    friction: float
    symmetric: bool = False
    # Gazebo collision shape and friction tier model name
    shape: str = 'box'
    model_prefix: str = 'm6_cube'


OBJECTS: tuple[ObjectSpec, ...] = (
    ObjectSpec('cube_01', 'cube', (0.045, 0.045, 0.045), 0.12, 0.65,
               False, 'box', 'm6_cube'),
    ObjectSpec('cyl_01', 'cylinder', (0.044, 0.044, 0.060), 0.18, 0.55,
               True, 'cylinder', 'm6_cyl'),
    ObjectSpec('key_01', 'hex_key', (0.062, 0.030, 0.026), 0.09, 0.72,
               False, 'box', 'm6_key'),
)

# Friction tiers instantiated as separate SDF model variants; each trial
# selects the tier closest to its ground-truth friction (Gazebo Classic cannot
# change per-link mu at runtime without respawning the model).
FRICTION_TIERS: tuple[float, ...] = (0.30, 0.45, 0.60, 0.75)

# Material / contact parameters for ODE (SI units).
SURFACE_CONTACT = {
    'table': {'mu': 0.60, 'mu2': 0.60, 'kp': 5.0e6, 'kd': 1.0e3, 'max_vel': 0.05},
    'tray': {'mu': 0.55, 'mu2': 0.55, 'kp': 3.0e6, 'kd': 8.0e2, 'max_vel': 0.05},
    'finger_pad': {'mu': 0.78, 'mu2': 0.55, 'kp': 2.0e6, 'kd': 6.0e2, 'max_vel': 0.02},
    'ground': {'mu': 0.80, 'mu2': 0.80, 'kp': 5.0e6, 'kd': 1.0e3, 'max_vel': 0.05},
}

PHYSICS = {
    'engine': 'ode',
    'step_s': 0.001,
    'iterations': 60,
    'real_time_factor': 1.0,
    'gravity': (0.0, 0.0, -9.81),
}

CAMERA = {
    'width': 640,
    'height': 480,
    'horizontal_fov_rad': 1.0472,
    'near_m': 0.10,
    'far_m': 3.00,
    'pose_xyz': (0.0, -0.05, 1.35),
    'pose_rpy': (math.pi, 0.0, 0.0),
    'topic': '/m6/camera',
}

# Acceptance thresholds relative to the L1 proxy (must be pre-registered
# before collecting Gazebo data to avoid post-hoc metric shopping).
ACCEPTANCE = {
    'min_trials_per_domain': 20,
    'depth_stddev_relative_err_max': 0.35,
    'depth_valid_ratio_min': 0.70,
    'ft_force_stddev_relative_err_max': 0.40,
    'grip_force_margin_min_n': 1.0,
    'max_unexpected_penetration_m': 0.004,
    'proxy_success_gap_max_pp': 25.0,
}


def required_grip_force(mass_kg: float, friction: float, lateral_offset_m: float) -> float:
    """Identical to L1 sim.required_grip_force (keeps the comparison exact)."""
    eccentric = 1.0 + 1.5 * lateral_offset_m / 0.020
    return mass_kg * G * 1.30 * eccentric / max(2.0 * friction, 1e-3)


def friction_tier(mu: float) -> float:
    return min(FRICTION_TIERS, key=lambda t: abs(t - mu))


def generate_episodes(domain: str, trials: int, seed: int = EPISODE_SEED) -> list[dict]:
    """Deterministic episode plan shared by the Gazebo runner and offline tests.

    Mirrors ``experiments/l1_single_arm/sim.py:generate_episode`` ground truth:
    object selection, tray spawn pose, mass, friction and required grip force.
    """
    cfg = DOMAINS[domain]
    out = []
    for i in range(trials):
        ep_seed = seed + i * 17 + list(DOMAINS).index(domain) * 100003
        rng = random.Random(ep_seed)
        spec = OBJECTS[ep_seed % len(OBJECTS)]
        distractors = [
            (TRAY_CENTER[0] - 0.095, TRAY_CENTER[1] - 0.072, 0.022),
            (TRAY_CENTER[0] + 0.105, TRAY_CENTER[1] + 0.075, 0.020),
        ]
        for _ in range(60):
            ox = TRAY_CENTER[0] + rng.uniform(-TRAY_HALF[0] + 0.045, TRAY_HALF[0] - 0.045)
            oy = TRAY_CENTER[1] + rng.uniform(-TRAY_HALF[1] + 0.045, TRAY_HALF[1] - 0.045)
            if all(math.hypot(ox - dx, oy - dy) > dr + 0.040 for dx, dy, dr in distractors):
                break
        yaw = rng.uniform(-math.pi, math.pi)
        roll = math.radians(rng.uniform(-4.0, 4.0))
        tilt = math.radians(rng.uniform(-4.0, 4.0))
        true_mass = spec.mass_kg * rng.uniform(*cfg.mass_scale_range)
        true_friction = max(0.15, min(0.85,
                            spec.friction * rng.uniform(*cfg.friction_range) / 0.65))
        # Nominal lateral grasp offset comes from perception noise in this domain
        lateral = abs(rng.gauss(0.0, cfg.pos_sigma_m))
        f_req = required_grip_force(true_mass, true_friction, lateral)
        f_cmd = min(GRIP_ADAPTIVE_FORCE_N, max(GRIP_MAX_FORCE_N, math.ceil(f_req + 2.0)))
        if f_cmd > GRIP_SAFETY_LIMIT_N:
            f_cmd = GRIP_SAFETY_LIMIT_N
        out.append({
            'episode_id': ep_seed,
            'trial_index': i,
            'domain': domain,
            'object_id': spec.object_id,
            'object_class': spec.object_class,
            'shape': spec.shape,
            'model_prefix': spec.model_prefix,
            'size_m': list(spec.size_m),
            'true_pose_xyz': [round(ox, 6), round(oy, 6),
                              round(TRAY_CENTER[2] + spec.size_m[2] / 2, 6)],
            'true_pose_rpy': [round(roll, 6), round(tilt, 6), round(yaw, 6)],
            'true_mass_kg': round(true_mass, 6),
            'true_friction': round(true_friction, 4),
            'friction_tier': friction_tier(true_friction),
            'exec_sigma_m': cfg.exec_sigma_m,
            'lateral_offset_m': round(lateral, 6),
            'required_grip_force_n': round(f_req, 3),
            'command_grip_force_n': round(f_cmd, 3),
            'depth_stddev_m': cfg.depth_stddev_m,
            'depth_hole_prob': cfg.depth_hole_prob,
            'ft_force_stddev_n': cfg.ft_force_stddev_n,
            'ft_torque_stddev_nm': cfg.ft_torque_stddev_nm,
        })
    return out
