"""Unit tests for L2 dual-arm parallel allocation experiment."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from run_l2 import generate_scene, ik_for_arm, make_candidates, run_episode  # noqa: E402
from transforms import translation  # noqa: E402


class TestL2(unittest.TestCase):
    def test_scene_reproducibility(self):
        a = generate_scene(20261228, 'N0')
        b = generate_scene(20261228, 'N0')
        self.assertEqual(a, b)

    def test_arm_reachability(self):
        self.assertTrue(ik_for_arm('left', translation(-0.30, 0.18, 0.80))[0])
        self.assertFalse(ik_for_arm('left', translation(0.40, 0.18, 0.80))[0])
        self.assertTrue(ik_for_arm('right', translation(0.40, 0.18, 0.80))[0])

    def test_candidates_cover_both_arms(self):
        cands = make_candidates(generate_scene(101, 'N1'))
        self.assertTrue(any(c.arm == 'left' for c in cands))
        self.assertTrue(any(c.arm == 'right' for c in cands))

    def test_centralized_avoid_cross_interference(self):
        rows = [run_episode(20261228 + i, 'N0', 'centralized') for i in range(30)]
        self.assertEqual(sum(r['cross_interference'] for r in rows), 0)
        self.assertTrue(all(r['success'] for r in rows))

    def test_independent_planner_can_interfere(self):
        rows = [run_episode(20261228 + i, 'N0', 'independent') for i in range(60)]
        self.assertGreater(sum(r['cross_interference'] for r in rows), 0)


if __name__ == '__main__':
    unittest.main()
