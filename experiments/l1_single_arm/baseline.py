"""Deterministic geometric planning baseline for L1 (A-main track).

V1: 6D pose -> 16 grasp candidates -> core.score_grasp Top-1 -> fixed grip force
    -> no wrist visual servo, no re-grasp.
V2: failure-driven revision from the V1 failure回流 analysis:
    * friction-aware adaptive grip force,
    * wrist visual-servo correction on inlier estimates,
    * confidence-triggered re-grasp rehearsal,
    * Top-K collision-checked replanning.
"""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

_HERE = Path(__file__).resolve()
for _p in (_HERE.parents[2] / 'core', _HERE.parents[1] / 'common'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from transforms import from_rpy_xyz  # noqa: E402
from grasp_scoring import GraspCandidate, Weights, score_grasp, select_top_k  # noqa: E402
from policy_api import Action, Observation  # noqa: E402
from sim import (GRIP_ADAPTIVE_FORCE_N, GRIP_FINGER_OFFSET_Z, GRIP_MAX_FORCE_N,  # noqa: E402
                 PLACE_TARGET, required_grip_force,
                 ik_margin, obstacle_clearance, segment_collides)

WEIGHTS = Weights(confidence=0.35, ik_margin=0.25, clearance=0.20,
                  approach=0.10, cross_arm=0.10)


def _candidate_poses(obs: Observation
                     ) -> list[tuple[str, list[list[float]], float, tuple[float, float]]]:
    """8 yaw angles x 2 approach directions, each with a distinct approach offset."""
    p = obs.estimated_pose
    x, y, z = p[0][3], p[1][3], p[2][3]
    base_yaw = math.atan2(p[1][0], p[0][0])
    out = []
    for k in range(8):
        yaw = base_yaw + k * math.pi / 4.0
        for tilt_name, tilt, offset in (('top', 0.0, (0.0, 0.0)),
                                        ('tilted', math.radians(14.0),
                                         (0.032 * math.cos(yaw), 0.032 * math.sin(yaw)))):
            tcp = from_rpy_xyz(math.pi, tilt, yaw,
                               x, y, z + GRIP_FINGER_OFFSET_Z)
            out.append((f'{tilt_name}_y{k}', tcp, 1.0 if tilt == 0.0 else 0.72, offset))
    return out


def _transit_clear(pose: list[list[float]],
                   distractors: list[tuple[float, float, float]],
                   approach_offset: tuple[float, float] = (0.0, 0.0)) -> bool:
    """Check approach, lift and transit segments for the selected candidate."""
    gx, gy, gz = pose[0][3], pose[1][3], pose[2][3]
    ox, oy = approach_offset
    approach = (gx + ox, gy + oy, gz + 0.10)
    lift = (gx, gy, gz + 0.16)
    p0 = (PLACE_TARGET[0], PLACE_TARGET[1], PLACE_TARGET[2] + 0.12)
    return (not segment_collides(approach, (gx, gy, gz), distractors)
            and not segment_collides((gx, gy, gz), lift, distractors)
            and not segment_collides(lift, p0, distractors))


class GeometricBaselinePolicy:
    """Implements Policy protocol; variant selects V1 or V2 behaviour."""

    def __init__(self, variant: str = 'v1', seed: int = 1000) -> None:
        if variant not in ('v1', 'v2'):
            raise ValueError('variant must be v1 or v2')
        self.name = f'geo_{variant}'
        self.variant = variant
        self.seed = seed

    def act(self, obs: Observation) -> Action:
        rng = random.Random(obs.episode_id * 31 + self.seed)
        distractors = obs.extras.get('distractors', [])
        cands: list[GraspCandidate] = []
        offsets: dict[str, tuple[float, float]] = {}
        raw = _candidate_poses(obs)
        for gid, pose, tilt_quality, offset in raw:
            offsets[gid] = offset
            ok, margin = ik_margin(pose)
            clearance = obstacle_clearance(pose, distractors)
            conf = obs.perception_confidence * tilt_quality
            cands.append(GraspCandidate(
                grasp_id=gid, object_id=obs.object_id, arm='left', pose=pose,
                confidence=conf, ik_ok=ok, ik_margin=margin,
                clearance_m=clearance,
                approach_alignment=1.0 if gid.startswith('top') else 0.78,
                cross_arm_cost=0.0,
            ))

        # Re-rank all reachable candidates; collision-free ones are preferred.
        # This mirrors MoveIt 2 replanning over the Top-K rather than blindly
        # executing a colliding Top-1 grasp.
        scored = [(c, score_grasp(c, WEIGHTS)) for c in cands if c.ik_ok]
        scored.sort(key=lambda item: item[1], reverse=True)
        plan_time = 0.12 + 0.012 * len(cands) + rng.uniform(0.02, 0.08)
        if self.variant == 'v2':
            plan_time += 0.06

        chosen, score = None, 0.0
        plan_ok = False
        for cand, sc in scored[: (3 if self.variant == 'v2' else 1)]:
            if _transit_clear(cand.pose, distractors, offsets[cand.grasp_id]):
                chosen, score, plan_ok = cand, sc, True
                break
        if chosen is None:
            for cand, sc in scored:
                if _transit_clear(cand.pose, distractors, offsets[cand.grasp_id]):
                    chosen, score, plan_ok = cand, sc, True
                    plan_time += 0.05  # replanning overhead
                    break
        if chosen is None:
            chosen = scored[0][0] if scored else cands[0]
            score = scored[0][1] if scored else 0.0
            plan_ok = False

        if self.variant == 'v1':
            force = GRIP_MAX_FORCE_N
            servo = False
            retries = 0
        else:
            # Friction-aware force selection bounded by hardware limit
            f_req_est = required_grip_force(obs.mass_estimate_kg,
                                            max(obs.friction_estimate, 0.20), 0.004)
            force = min(GRIP_ADAPTIVE_FORCE_N, max(GRIP_MAX_FORCE_N, f_req_est * 1.35))
            servo = obs.perception_confidence > 0.45 and obs.depth_valid_ratio > 0.45
            # Confidence-triggered re-grasp rehearsal (costs cycle time)
            retries = 1 if (obs.perception_confidence < 0.72 or obs.occlusion_ratio > 0.10) else 0

        return Action(
            grasp_pose=chosen.pose, grasp_id=chosen.grasp_id,
            grip_force_n=round(force, 2), visual_servo=servo, retries=retries,
            metadata={
                'score': round(score_grasp(chosen, WEIGHTS), 4),
                'planning_time_s': round(plan_time, 4),
                'plan_ok': plan_ok,
                'candidates': len(cands),
                'approach_offset': offsets.get(chosen.grasp_id, (0.0, 0.0)),
            },
        )
