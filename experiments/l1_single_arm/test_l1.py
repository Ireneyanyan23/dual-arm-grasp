"""Unit tests for the L1 experiment framework (stdlib unittest, no ROS 2)."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / 'common'))
sys.path.insert(0, str(HERE.parent))

from metrics import summarize_trials, wilson_ci  # noqa: E402
from baseline import GeometricBaselinePolicy  # noqa: E402
from run_l1 import run_suite  # noqa: E402
from sim import (DOMAINS, GRIP_FINGER_OFFSET_Z, TRAY_CENTER,
                 execute_action, generate_episode, ik_margin)  # noqa: E402


class TestL1Simulator(unittest.TestCase):
    def test_episode_reproducibility(self):
        a = generate_episode(4242, 'N2')
        b = generate_episode(4242, 'N2')
        self.assertEqual(a.true_pose, b.true_pose)
        self.assertEqual(a.est_pose, b.est_pose)
        self.assertAlmostEqual(a.true_friction, b.true_friction, places=12)

    def test_object_stays_in_tray_and_clear_of_distractors(self):
        for seed in range(100):
            ep = generate_episode(seed, 'N0')
            x, y, z = ep.true_pose[0][3], ep.true_pose[1][3], ep.true_pose[2][3]
            self.assertLess(abs(x - TRAY_CENTER[0]), 0.15)
            self.assertLess(abs(y - TRAY_CENTER[1]), 0.12)
            self.assertGreater(z, 0.78)
            for dx, dy, dr in ep.distractors:
                self.assertGreater(math.hypot(x - dx, y - dy), dr + 0.035)

    def test_perception_noise_monotonic_across_domains(self):
        def mean_err(name: str) -> float:
            errs = []
            for seed in range(300, 360):
                ep = generate_episode(seed, name)
                errs.append(math.hypot(ep.est_pose[0][3] - ep.true_pose[0][3],
                                       ep.est_pose[1][3] - ep.true_pose[1][3]))
            return sum(errs) / len(errs)
        e = [mean_err(d) for d in ('N0', 'N1', 'N2', 'N3')]
        self.assertLess(e[0], e[1])
        self.assertLess(e[1], e[2])
        self.assertLess(e[2], e[3])

    def test_ik_model_rejects_far_and_low_targets(self):
        from transforms import translation
        self.assertTrue(ik_margin(translation(-0.32, 0.18, 0.80))[0])
        self.assertFalse(ik_margin(translation(2.0, 0.0, 0.80))[0])
        self.assertFalse(ik_margin(translation(-0.32, 0.18, 0.30))[0])


class TestBaselineAndMetrics(unittest.TestCase):
    def test_action_contract(self):
        ep = generate_episode(7, 'N1')
        action = GeometricBaselinePolicy('v2').act(ep.observation)
        self.assertIn(action.grasp_id, [f'{t}_y{k}' for t in ('top', 'tilted') for k in range(8)])
        self.assertGreater(action.grip_force_n, 0)
        self.assertIn('approach_offset', action.metadata)
        self.assertAlmostEqual(action.grasp_pose[2][3] - ep.est_pose[2][3],
                               GRIP_FINGER_OFFSET_Z, places=9)

    def test_nominal_v2_meets_gate_and_no_collisions(self):
        trials, _ = run_suite(['v2'], ['N0'], 60, 20261228)
        s = summarize_trials(trials)
        self.assertGreaterEqual(s['success_rate'], 95.0)
        self.assertEqual(s['collisions'], 0)
        self.assertLessEqual(s['mean_pose_error_mm'], 3.0)
        self.assertLessEqual(s['mean_cycle_time_s'], 12.0)

    def test_v2_beats_v1_under_stress(self):
        v1, _ = run_suite(['v1'], ['N3'], 60, 20261228)
        v2, _ = run_suite(['v2'], ['N3'], 60, 20261228)
        self.assertGreater(summarize_trials(v2)['success_rate'],
                           summarize_trials(v1)['success_rate'])

    def test_failure_replay_reproducibility(self):
        ep = generate_episode(20261258, 'N0')
        policy = GeometricBaselinePolicy('v1')
        action = policy.act(ep.observation)
        r1 = execute_action(ep, action, action.metadata['planning_time_s'],
                            action.metadata['plan_ok'], 'v1')
        r2 = execute_action(ep, action, action.metadata['planning_time_s'],
                            action.metadata['plan_ok'], 'v1')
        self.assertEqual(r1, r2)

    def test_wilson_interval_bounds(self):
        z = 1.96
        bound = 100.0 * z * z / (50 + z * z)
        self.assertEqual(wilson_ci(0, 50), (0.0, round(bound, 2)))
        lo, hi = wilson_ci(50, 50)
        self.assertAlmostEqual(lo, 100.0 - bound, places=2)
        self.assertEqual(hi, 100.0)
        lo, hi = wilson_ci(25, 50)
        self.assertLess(lo, 50.0)
        self.assertGreater(hi, 50.0)
        self.assertAlmostEqual(lo + hi, 100.0, places=1)

    def test_domain_configs_ordered(self):
        sigmas = [DOMAINS[d].pos_sigma_m for d in ('N0', 'N1', 'N2', 'N3')]
        self.assertEqual(sigmas, sorted(sigmas))


if __name__ == '__main__':
    unittest.main()
