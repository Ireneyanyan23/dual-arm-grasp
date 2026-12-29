"""Dual-arm task allocation: 2 x K cost matrix with exhaustive optimum.

For K <= 6 candidates the exact optimum over (arm -> grasp) assignments is
cheap (O(K^2)) and preferable to a greedy heuristic because it considers the
coupling cost of both arms moving simultaneously.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from grasp_scoring import GraspCandidate, score_grasp


@dataclass
class AllocationWeights:
    score: float = 1.0
    travel: float = 0.25          # penalty for joint-space travel from current pose
    imbalance: float = 0.05       # mild penalty when one arm stays idle
    min_score: float = 0.35       # reject low-confidence grasps
    joint_cross_penalty: float = 0.60  # coupling cost when both arms overlap


@dataclass
class AllocationResult:
    assignments: dict[str, GraspCandidate | None]
    scores: dict[str, float]
    total_cost: float
    status: str                   # "OK", "SINGLE_ARM", "NO_FEASIBLE_GRASP"

    @property
    def feasible(self) -> bool:
        return self.status in ("OK", "SINGLE_ARM")


def _arm_cost(candidate: GraspCandidate, arm: str,
              travel_cost: dict[str, float], weights: AllocationWeights) -> float:
    if not candidate.ik_ok or candidate.arm not in ("any", arm):
        return float("inf")
    s = score_grasp(candidate)
    if s < weights.min_score:
        return float("inf")
    travel = travel_cost.get(arm, 0.0)
    return -(weights.score * s) + weights.travel * max(0.0, min(1.0, travel))


def allocate_parallel(candidates: list[GraspCandidate],
                      travel_cost: dict[str, float] | None = None,
                      weights: AllocationWeights = AllocationWeights(),
                      require_both_arms: bool = False,
                      joint_cost_fn: Callable[[GraspCandidate | None,
                                               GraspCandidate | None], float] | None = None
                      ) -> AllocationResult:
    """Assign at most one grasp candidate per arm, minimizing total cost.

    Args:
        candidates: top-K grasp candidates from perception.
        travel_cost: normalized (0..1) joint-space travel estimate per arm.
        require_both_arms: when True, reject plans where an arm is idle.
    """
    travel = travel_cost or {"left": 0.0, "right": 0.0}
    arms = ("left", "right")
    cost_matrix = {arm: [_arm_cost(c, arm, travel, weights) for c in candidates]
                   for arm in arms}

    best_cost = float("inf")
    best: dict[str, int | None] = {"left": None, "right": None}
    # Enumerate (left choice, right choice) including None; exclude using the
    # same grasp candidate for both arms.
    choices = [None] + list(range(len(candidates)))
    for left_idx in choices:
        for right_idx in choices:
            if left_idx is not None and right_idx is not None and left_idx == right_idx:
                continue
            used = [i for i in (left_idx, right_idx) if i is not None]
            if require_both_arms and len(used) < 2:
                continue
            total = 0.0
            if left_idx is not None:
                total += cost_matrix["left"][left_idx]
            if right_idx is not None:
                total += cost_matrix["right"][right_idx]
            if len(used) == 1:
                total += weights.imbalance
            if joint_cost_fn is not None and len(used) == 2:
                total += joint_cost_fn(candidates[left_idx], candidates[right_idx])
            if total < best_cost:
                best_cost = total
                best = {"left": left_idx, "right": right_idx}

    assignments: dict[str, GraspCandidate | None] = {}
    scores: dict[str, float] = {}
    for arm, idx in best.items():
        assignments[arm] = candidates[idx] if idx is not None else None
        scores[arm] = score_grasp(candidates[idx]) if idx is not None else 0.0

    active = sum(1 for c in assignments.values() if c is not None)
    status = ("NO_FEASIBLE_GRASP" if active == 0
              else "OK" if active == 2 else "SINGLE_ARM")
    return AllocationResult(assignments, scores, best_cost if active > 0 else float("inf"), status)


def choose_handover_roles(giver_cost: dict[str, float],
                          receiver_cost: dict[str, float]) -> tuple[str, str]:
    """Pick (giver, receiver) arm pair minimizing combined handover cost."""
    options = [("left", "right", giver_cost["left"] + receiver_cost["right"]),
               ("right", "left", giver_cost["right"] + receiver_cost["left"])]
    giver, receiver, _ = min(options, key=lambda item: item[2])
    return giver, receiver
