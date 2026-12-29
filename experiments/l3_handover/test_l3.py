"""Unit tests for L3 handover experiment."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from run_l3 import HANDOVER_POSE, reachable, run_trial  # noqa: E402


class TestL3(unittest.TestCase):
    def test_handover_pose_reachable_by_both(self):
        self.assertTrue(reachable('left', HANDOVER_POSE))
        self.assertTrue(reachable('right', HANDOVER_POSE))
        self.assertFalse(reachable('left', (0.42, 0.34, 0.80)))
        self.assertTrue(reachable('right', (0.42, 0.34, 0.80)))

    def test_trial_reproducibility(self):
        a = run_trial(20261228, 'N2', 'dual_confirm')
        b = run_trial(20261228, 'N2', 'dual_confirm')
        self.assertEqual(a, b)

    def test_dual_confirm_has_zero_drops(self):
        rows = [run_trial(20261228 + i, d, 'dual_confirm')
                for d in ('N0', 'N1', 'N2', 'N3') for i in range(40)]
        self.assertEqual(sum(r['drops'] for r in rows), 0)
        self.assertGreater(sum(1 for r in rows if r['success']) / len(rows), 0.95)

    def test_naive_release_drops_under_stress(self):
        rows = [run_trial(20261228 + i, 'N3', 'naive_release') for i in range(40)]
        self.assertGreater(sum(r['drops'] for r in rows), 10)
        self.assertLess(sum(1 for r in rows if r['success']) / len(rows), 0.40)


if __name__ == '__main__':
    unittest.main()
