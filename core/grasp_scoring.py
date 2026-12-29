"""Grasp candidate scoring used by the perception/planning boundary.

All inputs are intentionally plain Python so the scoring policy can be unit
tested without ROS 2 or numpy, then reused inside a ROS 2 node.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from transforms import Pose, rotation3


@dataclass
class Weights:
    confidence: float = 0.35
    ik_margin: float = 0.25
    clearance: float = 0.20
    approach: float = 0.10
    cross_arm: float = 0.10
    clearance_target_m: float = 0.03


@dataclass
class GraspCandidate:
    grasp_id: str
    object_id: str
    arm: str                     # "left", "right" or "any"
    pose: Pose                   # grasp TCP pose in base frame
    confidence: float = 0.0      # model / geometric confidence in [0, 1]
    ik_ok: bool = True
    ik_margin: float = 1.0       # [0, 1], distance to joint limits / singularities
    clearance_m: float = 0.0     # min distance from gripper fingers to obstacles
    approach_alignment: float = 1.0   # [0, 1], alignment with desired approach
    cross_arm_cost: float = 0.0  # [0, 1], interference risk with the other arm

    def __post_init__(self) -> None:
        if self.arm not in ("left", "right", "any"):
            raise ValueError(f"Invalid arm: {self.arm}")


def compute_approach_alignment(grasp_pose: Pose,
                               desired_dir: tuple[float, float, float] = (0.0, 0.0, -1.0)
                               ) -> float:
    """Alignment of the grasp approach axis (+Z of TCP) with desired_dir."""
    r = rotation3(grasp_pose)
    axis = (r[0][2], r[1][2], r[2][2])
    dot = sum(axis[i] * desired_dir[i] for i in range(3))
    norm = math.sqrt(sum(desired_dir[i] ** 2 for i in range(3)))
    return max(0.0, min(1.0, (dot / norm + 1.0) / 2.0))


def score_grasp(candidate: GraspCandidate, weights: Weights = Weights()) -> float:
    """Return a normalized score in [0, 1]; unreachable candidates score 0."""
    if not candidate.ik_ok:
        return 0.0
    conf = max(0.0, min(1.0, candidate.confidence))
    ik = max(0.0, min(1.0, candidate.ik_margin))
    clearance = max(0.0, min(1.0, candidate.clearance_m / max(weights.clearance_target_m, 1e-6)))
    approach = max(0.0, min(1.0, candidate.approach_alignment))
    cross = max(0.0, min(1.0, candidate.cross_arm_cost))
    total = (weights.confidence * conf
             + weights.ik_margin * ik
             + weights.clearance * clearance
             + weights.approach * approach
             - weights.cross_arm * cross)
    return max(0.0, min(1.0, total))


def select_top_k(candidates: list[GraspCandidate], k: int = 3,
                 weights: Weights = Weights()) -> list[tuple[GraspCandidate, float]]:
    """Return the top-k reachable grasp candidates with their scores."""
    scored = [(c, score_grasp(c, weights)) for c in candidates if c.ik_ok]
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:max(0, k)]
