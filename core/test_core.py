"""Unit tests for pure-Python core algorithms (run: python -m unittest discover core)."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from grasp_scoring import (GraspCandidate, Weights, compute_approach_alignment,
                           score_grasp, select_top_k)
from safety_fsm import Event, SafetyLimits, SafetyMonitor, State
from task_allocator import AllocationWeights, allocate_parallel, choose_handover_roles
from transforms import (compose_chain, from_rpy_xyz, hand_eye_to_base, identity4,
                        inverse_pose, matmul, pose_error, solve_ax_xb,
                        transform_point, translation)


class TestTransforms(unittest.TestCase):
    def test_from_rpy_xyz_translation_column(self):
        t = from_rpy_xyz(0.2, -0.4, 1.1, 0.3, -0.5, 0.8)
        self.assertAlmostEqual(t[0][3], 0.3, places=9)
        self.assertAlmostEqual(t[1][3], -0.5, places=9)
        self.assertAlmostEqual(t[2][3], 0.8, places=9)

    def test_inverse_and_compose(self):
        t = from_rpy_xyz(0.2, -0.4, 1.1, 0.3, -0.5, 0.8)
        self.assertLess(pose_error(matmul(t, inverse_pose(t)), identity4())[0], 1e-9)
        self.assertLess(pose_error(matmul(t, inverse_pose(t)), identity4())[1], 1e-9)

    def test_point_transform(self):
        t = compose_chain(translation(1, 0, 0), from_rpy_xyz(0, 0, math.pi / 2))
        x, y, z = transform_point(t, (1, 0, 0))
        self.assertAlmostEqual(x, 1.0, places=9)
        self.assertAlmostEqual(y, 1.0, places=9)
        self.assertAlmostEqual(z, 0.0, places=9)

    def test_hand_eye_chain(self):
        t_base_cam = from_rpy_xyz(0.1, 0.2, -0.3, 0.5, 0.2, 1.2)
        t_cam_obj = from_rpy_xyz(0, 0, 0.5, 0.02, -0.01, 0.6)
        expected = matmul(t_base_cam, t_cam_obj)
        got = hand_eye_to_base(t_base_cam, t_cam_obj)
        self.assertLess(pose_error(expected, got)[0], 1e-9)

    def test_solve_ax_xb_eye_to_hand(self):
        # X: T_base_camera (unknown hand-eye transform)
        x_true = from_rpy_xyz(0.18, -0.25, 0.42, 0.55, -0.32, 1.15)
        a_poses, b_poses = [], []
        robot_rpys = [(0.2, 0.1, 0.3), (-0.3, 0.4, -0.5), (0.5, -0.2, 0.9),
                      (-0.1, -0.6, 1.4), (0.4, 0.5, -1.1)]
        for i, (r, p, y) in enumerate(robot_rpys):
            a = from_rpy_xyz(r, p, y, 0.1 * i, 0.05 * i, 0.02 * i)
            b = matmul(inverse_pose(x_true), matmul(a, x_true))  # B = X^-1 A X
            a_poses.append(a)
            b_poses.append(b)
        x_est = solve_ax_xb(a_poses, b_poses)
        pos_err, ang_err = pose_error(x_true, x_est)
        self.assertLess(pos_err, 1e-5)
        self.assertLess(ang_err, 1e-3)

    def test_solve_ax_xb_requires_diversity(self):
        with self.assertRaises(ValueError):
            solve_ax_xb([identity4()], [identity4()])


class TestGraspScoring(unittest.TestCase):
    def _cand(self, **kwargs):
        base = dict(grasp_id="g1", object_id="obj1", arm="any", pose=identity4(),
                    confidence=0.9, ik_ok=True, ik_margin=0.8,
                    clearance_m=0.04, approach_alignment=0.95, cross_arm_cost=0.0)
        base.update(kwargs)
        return GraspCandidate(**base)

    def test_unreachable_scores_zero(self):
        c = self._cand(ik_ok=False)
        self.assertEqual(score_grasp(c), 0.0)

    def test_better_candidate_ranks_higher(self):
        good = self._cand(grasp_id="good", confidence=0.95, clearance_m=0.05)
        bad = self._cand(grasp_id="bad", confidence=0.5, clearance_m=0.005,
                         cross_arm_cost=0.8)
        top = select_top_k([bad, good], k=1)
        self.assertEqual(len(top), 1)
        self.assertEqual(top[0][0].grasp_id, "good")
        self.assertGreater(top[0][1], 0.5)

    def test_approach_alignment(self):
        self.assertAlmostEqual(compute_approach_alignment(identity4(), (0, 0, -1)), 0.0)
        flipped = from_rpy_xyz(math.pi, 0, 0)
        self.assertAlmostEqual(compute_approach_alignment(flipped, (0, 0, -1)), 1.0, places=6)

    def test_top_k_gates_ik(self):
        cands = [self._cand(grasp_id=f"g{i}", ik_ok=(i % 2 == 0)) for i in range(6)]
        top = select_top_k(cands, k=10)
        self.assertEqual(len(top), 3)
        self.assertTrue(all(c.ik_ok for c, _ in top))


class TestTaskAllocator(unittest.TestCase):
    def _cand(self, name, arm="any", conf=0.9, cross=0.0):
        return GraspCandidate(grasp_id=name, object_id="obj", arm=arm,
                              pose=identity4(), confidence=conf, ik_ok=True,
                              ik_margin=0.8, clearance_m=0.04,
                              cross_arm_cost=cross)

    def test_assigns_two_distinct_candidates(self):
        cands = [self._cand("a", conf=0.95), self._cand("b", conf=0.9),
                 self._cand("c", conf=0.4)]
        res = allocate_parallel(cands)
        self.assertTrue(res.feasible)
        self.assertEqual(res.status, "OK")
        self.assertIsNotNone(res.assignments["left"])
        self.assertIsNotNone(res.assignments["right"])
        self.assertNotEqual(res.assignments["left"].grasp_id,
                            res.assignments["right"].grasp_id)

    def test_arm_specific_constraint_and_travel(self):
        cands = [self._cand("left_only", arm="left", conf=0.8),
                 self._cand("right_only", arm="right", conf=0.95)]
        res = allocate_parallel(cands, {"left": 0.8, "right": 0.1})
        self.assertEqual(res.assignments["left"].grasp_id, "left_only")
        self.assertEqual(res.assignments["right"].grasp_id, "right_only")

    def test_no_feasible_grasp(self):
        bad = GraspCandidate(grasp_id="bad", object_id="obj", arm="any",
                             pose=identity4(), confidence=0.0, ik_ok=True,
                             ik_margin=0.0, clearance_m=0.0,
                             approach_alignment=0.0, cross_arm_cost=1.0)
        res = allocate_parallel([bad])
        self.assertFalse(res.feasible)
        self.assertEqual(res.status, "NO_FEASIBLE_GRASP")

    def test_require_both_arms(self):
        res = allocate_parallel([self._cand("only")], require_both_arms=True)
        self.assertEqual(res.status, "NO_FEASIBLE_GRASP")

    def test_handover_roles(self):
        giver, receiver = choose_handover_roles({"left": 0.2, "right": 0.9},
                                                {"left": 0.8, "right": 0.3})
        self.assertEqual((giver, receiver), ("left", "right"))


class TestSafetyFSM(unittest.TestCase):
    def setUp(self):
        self.limits = SafetyLimits(
            joint_min={"left": [-3.0] * 6},
            joint_max={"left": [3.0] * 6},
            max_force_n=50.0,
            max_velocity_scale=0.5,
            watchdog_timeout_s=0.2,
        )
        self.monitor = SafetyMonitor(self.limits)

    def _arm_and_run(self, now=10.0):
        self.assertTrue(self.monitor.dispatch(Event.ARM))
        self.assertTrue(self.monitor.dispatch(Event.START))
        self.monitor.heartbeat(now)

    def test_nominal_sequence(self):
        self._arm_and_run()
        result = self.monitor.tick(10.05, joints={"left": [0] * 6}, force_n=20.0,
                                   velocity_scale=0.3)
        self.assertEqual(result, "OK")
        self.assertTrue(self.monitor.dispatch(Event.COMPLETE))
        self.assertEqual(self.monitor.state, State.ARMED)

    def test_joint_limit_forces_hold(self):
        self._arm_and_run()
        result = self.monitor.tick(10.05, joints={"left": [3.5] + [0] * 5})
        self.assertEqual(result, "HOLD")
        self.assertEqual(self.monitor.state, State.HOLD)
        self.assertIn("JOINT_LIMIT", self.monitor.last_fault)

    def test_force_and_velocity_limits(self):
        self._arm_and_run()
        self.assertEqual(self.monitor.tick(10.05, force_n=60.0), "HOLD")
        self.assertTrue(self.monitor.dispatch(Event.RESUME))
        self.monitor.heartbeat(10.06)
        self.assertEqual(self.monitor.tick(10.07, velocity_scale=0.9), "HOLD")

    def test_watchdog_timeout(self):
        self._arm_and_run(now=10.0)
        self.assertEqual(self.monitor.tick(10.3, velocity_scale=0.3), "HOLD")
        self.assertEqual(self.monitor.last_fault, "WATCHDOG_TIMEOUT")

    def test_hardware_estop_and_manual_recovery(self):
        self._arm_and_run()
        self.assertEqual(self.monitor.tick(10.05, hardware_estop=True), "ESTOP")
        self.assertEqual(self.monitor.state, State.ESTOP)
        self.assertFalse(self.monitor.dispatch(Event.RESUME))
        self.assertTrue(self.monitor.reset_from_estop())
        self.assertEqual(self.monitor.state, State.IDLE)


if __name__ == "__main__":
    unittest.main(verbosity=2)
