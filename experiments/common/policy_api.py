"""Shared observation/action contract for L1/L2/L3 and the A+B comparison.

Both the deterministic geometric planner (A baseline) and future learned
policies (B: ACT / Diffusion Policy) consume the same `Observation` and emit
the same `Action`. This is the seam that makes the comparison meaningful.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class Observation:
    """Perception output plus task context, all in robot base frame."""
    episode_id: int
    object_id: str
    object_class: str
    estimated_pose: list[list[float]]      # 4x4 T_base_object (noisy)
    perception_confidence: float           # [0, 1]
    occlusion_ratio: float                 # [0, 1]
    depth_valid_ratio: float               # [0, 1]
    camera_pose: list[list[float]]         # 4x4 T_base_camera (calibrated)
    tray_bounds: tuple[float, float, float, float]
    place_target: tuple[float, float, float]
    friction_estimate: float               # online/online-ish estimate
    mass_estimate_kg: float
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class Action:
    """Selected grasp and execution parameters."""
    grasp_pose: list[list[float]]          # 4x4 T_base_tcp
    grasp_id: str
    grip_force_n: float
    visual_servo: bool = False
    retries: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


class Policy(Protocol):
    """A policy maps one observation to one action."""

    name: str

    def act(self, obs: Observation) -> Action:
        ...
