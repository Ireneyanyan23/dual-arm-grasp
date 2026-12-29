"""Unit tests for B-track learning policies and Pareto frontier."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'l1_single_arm'))
sys.path.insert(0, str(ROOT.parent / 'common'))
sys.path.insert(0, str(ROOT))

from baseline import GeometricBaselinePolicy  # noqa: E402
from policies import (ActionChunkingPolicy, ConditionalDiffusionPolicy,  # noqa: E402
                      build_demos, decode_action, encode_action,
                      encode_observation)
from run_b import pareto_front  # noqa: E402
from sim import generate_episode  # noqa: E402


class TestBPolicies(unittest.TestCase):
    def test_obs_act_encoding_roundtrip(self):
        ep = generate_episode(1234, 'N1')
        act = GeometricBaselinePolicy('v2').act(ep.observation)
        yaw = math.atan2(act.grasp_pose[1][0], act.grasp_pose[0][0])
        v = encode_action(act.grasp_pose, yaw, act.grip_force_n, ep.est_pose)
        self.assertEqual(len(encode_observation(ep.observation)), 10)
        self.assertEqual(len(v), 5)
        from dataclasses import replace
        # Use the same single-frame base as encode_action for a pure roundtrip
        single = replace(ep.observation,
                         extras={k: v for k, v in ep.observation.extras.items()
                                 if k != 'pose_history'})
        decoded = decode_action(single, v, 'test', 0.001)
        self.assertLess(abs(decoded.grasp_pose[0][3] - act.grasp_pose[0][3]), 1e-9)
        self.assertLess(abs(decoded.grasp_pose[1][3] - act.grasp_pose[1][3]), 1e-9)
        self.assertAlmostEqual(decoded.grip_force_n, act.grip_force_n, places=1)

    def test_temporal_history_reduces_pose_noise(self):
        ep = generate_episode(555, 'N3')
        hist = ep.observation.extras['pose_history']
        self.assertEqual(len(hist), 4)
        mx = sum(p[0][3] for p in hist) / len(hist)
        tx = ep.true_pose[0][3]
        self.assertLess(abs(mx - tx), abs(ep.est_pose[0][3] - tx) + 0.02)

    def test_small_training_and_deterministic_inference(self):
        demos = build_demos(n_per_domain=8)
        act = ActionChunkingPolicy()
        diff = ConditionalDiffusionPolicy()
        losses = act.train(demos, epochs=4)
        self.assertEqual(len(losses), 4)
        self.assertLess(losses[-1], losses[0])
        self.assertEqual(len(diff.train(demos, epochs=3)), 3)
        ep = generate_episode(777, 'N0')
        a1 = act.act(ep.observation, 0.001)
        a2 = act.act(ep.observation, 0.001)
        self.assertEqual(a1.grasp_id, a2.grasp_id)
        self.assertEqual(a1.grasp_pose, a2.grasp_pose)

    def test_pareto_frontier_excludes_dominated(self):
        pts = [
            {'policy': 'A', 'success_rate': 90, 'mean_cycle_time_s': 6.0},
            {'policy': 'B', 'success_rate': 80, 'mean_cycle_time_s': 7.0},
            {'policy': 'C', 'success_rate': 70, 'mean_cycle_time_s': 5.5},
        ]
        self.assertEqual(set(pareto_front(pts)), {'A', 'C'})


if __name__ == '__main__':
    unittest.main()
