"""Unit tests for M6 Gazebo physics configuration, world model and analyzer."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import config as m6  # noqa: E402
import analyze  # noqa: E402

RUNNER = ROOT / 'src' / 'dual_arm_bringup' / 'scripts' / 'm6_trial_runner.py'
WORLD = ROOT / 'src' / 'dual_arm_bringup' / 'worlds' / 'm6_workcell.sdf'
XACRO = ROOT / 'src' / 'dual_arm_description' / 'urdf' / 'm6_dual_arm.urdf.xacro'


def load_runner():
    spec = importlib.util.spec_from_file_location('m6_trial_runner', RUNNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class M6ConfigTests(unittest.TestCase):
    def test_domains_match_l1_proxy(self):
        l1 = ROOT / 'experiments' / 'l1_single_arm' / 'sim.py'
        spec = importlib.util.spec_from_file_location('l1_sim', l1)
        mod = importlib.util.module_from_spec(spec)
        sys.modules['l1_sim'] = mod
        spec.loader.exec_module(mod)
        self.assertEqual(set(m6.DOMAINS), set(mod.DOMAINS))
        for name, cfg in m6.DOMAINS.items():
            ref = mod.DOMAINS[name]
            self.assertEqual(cfg.pos_sigma_m, ref.pos_sigma_m)
            self.assertEqual(cfg.friction_range, ref.friction_range)
            self.assertEqual(cfg.mass_scale_range, ref.mass_scale_range)
            self.assertGreater(cfg.depth_stddev_m, 0.0)
            self.assertGreater(cfg.ft_force_stddev_n, 0.0)
        self.assertEqual(m6.TABLE_Z, mod.TABLE_Z)
        self.assertEqual(m6.TRAY_CENTER, mod.TRAY_CENTER)
        self.assertEqual(m6.PLACE_TARGET, mod.PLACE_TARGET)

    def test_grip_force_formula_matches_l1(self):
        # mass=0.12, mu=0.65, lateral=0.01 -> eccentric = 1 + 1.5*0.5 = 1.75
        expected = 0.12 * 9.81 * 1.30 * 1.75 / (2 * 0.65)
        self.assertAlmostEqual(m6.required_grip_force(0.12, 0.65, 0.01), expected, places=6)

    def test_episode_plan_is_deterministic_and_bounded(self):
        a = m6.generate_episodes('N2', 12)
        b = m6.generate_episodes('N2', 12)
        self.assertEqual(a, b)
        cfg = m6.DOMAINS['N2']
        for ep in a:
            self.assertIn(ep['object_class'], {'cube', 'cylinder', 'hex_key'})
            self.assertGreaterEqual(ep['true_mass_kg'], 0.05)
            self.assertLessEqual(ep['true_mass_kg'], 0.30)
            self.assertGreaterEqual(ep['true_friction'], 0.15)
            self.assertLessEqual(ep['true_friction'], 0.85)
            self.assertEqual(ep['friction_tier'], m6.friction_tier(ep['true_friction']))
            self.assertLessEqual(ep['command_grip_force_n'], m6.GRIP_SAFETY_LIMIT_N)
            self.assertGreater(ep['command_grip_force_n'], 0.0)
            self.assertTrue(abs(ep['true_pose_xyz'][0] - m6.TRAY_CENTER[0]) <= m6.TRAY_HALF[0])
            self.assertTrue(abs(ep['true_pose_xyz'][1] - m6.TRAY_CENTER[1]) <= m6.TRAY_HALF[1])
            self.assertGreater(ep['true_pose_xyz'][2], m6.TABLE_Z)
        self.assertTrue(cfg.depth_stddev_m > m6.DOMAINS['N0'].depth_stddev_m)


class M6WorldModelTests(unittest.TestCase):
    def test_sdf_world_is_valid_xml_with_required_physics(self):
        root = ET.parse(WORLD).getroot()
        # Gazebo Classic 11 (Ubuntu 22.04) supports up to SDF 1.7.
        self.assertEqual(root.attrib['version'], '1.7')
        world = root.find('world')
        self.assertEqual(world.attrib['name'], m6.WORLD_NAME)
        phys = world.find('physics')
        self.assertEqual(phys.attrib['type'], m6.PHYSICS['engine'])
        self.assertEqual(float(phys.findtext('max_step_size')), m6.PHYSICS['step_s'])
        self.assertGreaterEqual(int(phys.findtext('ode/solver/iterations')), 30)
        text = WORLD.read_text(encoding='utf-8')
        for token in ('<mu>0.80</mu>',
                      '<kp>5000000</kp>', '<kd>1000</kd>',
                      '<type>gaussian</type>', '<stddev>0.0008</stddev>',
                      'libgazebo_ros_camera.so', 'libgazebo_ros_state.so',
                      'source_tray', 'place_tray',
                      'distractor_01', 'distractor_02'):
            self.assertIn(token, text)

    def test_xacro_has_soft_pads_and_wrist_ft(self):
        text = XACRO.read_text(encoding='utf-8')
        ET.fromstring(text)  # xacro root is well-formed XML
        for token in ('finger_pad_contact', 'pad_mu', 'pad_kp', 'pad_kd',
                      'force_torque', 'gaussian', 'libgazebo_ros_ft_sensor.so',
                      '${prefix}_joint_6', '<joint_name>${prefix}_joint_6</joint_name>',
                      '<xacro:wrist_ft prefix="left"/>',
                      '<xacro:wrist_ft prefix="right"/>'):
            self.assertIn(token, text)

    def test_runner_episode_sdf_matches_episode(self):
        runner = load_runner()
        ep = m6.generate_episodes('N0', 1)[0]
        xml = runner.episode_sdf(ep)
        root = ET.fromstring(xml)
        self.assertEqual(root.attrib['version'], '1.7')
        model = root.find('model')
        self.assertEqual(model.attrib['name'], f"{ep['object_id']}_m6")
        self.assertAlmostEqual(float(model.findtext('link/inertial/mass')),
                               ep['true_mass_kg'], places=5)
        # Finger pads use mu=2.0 (ODE takes min of both surfaces), so the
        # episode SDF floors object mu to keep the low-force grip physically
        # viable; ground-truth friction_tier is still recorded per episode.
        sdf_mu = float(model.findtext('link/collision/surface/friction/ode/mu'))
        self.assertGreaterEqual(sdf_mu, max(2.0, ep['friction_tier']))
        self.assertIn('<friction><ode>', xml)


class M6AnalyzerTests(unittest.TestCase):
    def test_empty_input_reports_not_run(self):
        rows = []
        summary = analyze.summarize(rows)
        self.assertEqual(summary['N0']['status'], 'NOT_RUN')
        md, html = analyze.render(summary, {}, [], len(rows))
        self.assertIn('NOT RUN', md)
        self.assertIn('<h1>', html)
        self.assertIn('<table>', html)

    def test_synthetic_fixture_summary_and_checks(self):
        # In-memory fixture only for unit testing report/acceptance math.
        rows = [{
            'domain': 'N0', 'success': True, 'pose_error_mm': 2.5,
            'cycle_time_s': 8.1, 'peak_wrench_n': 3.2,
            'failure_reason': 'OK', 'gazebo_errors': 0,
            'depth': {'stddev_m': 0.0009},
        } for _ in range(20)]
        summary = analyze.summarize(rows)
        self.assertEqual(summary['N0']['trials'], 20)
        self.assertEqual(summary['N0']['success_rate'], 100.0)
        self.assertAlmostEqual(summary['N0']['depth_stddev_relative_err'], 0.125, places=3)
        checks = analyze.acceptance_checks({'N0': summary['N0']},
                                           {'N0': {'success_rate': 100.0}})
        self.assertTrue(all(c['pass'] for c in checks))
        self.assertIn('depth_noise_fidelity', [c['check'] for c in checks])
        # Full four-domain strict check must flag the three uncollected domains.
        all_checks = analyze.acceptance_checks(summary, {'N0': {'success_rate': 100.0}})
        self.assertEqual(sum(1 for c in all_checks if not c['pass']), 3)


if __name__ == '__main__':
    unittest.main()
