import math
import unittest
from types import SimpleNamespace

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg


from robot_rl.tasks.velocity.mdp.observations import gait_phase


class TestMicroDuckVelocity(unittest.TestCase):
    def test_phase_wrap(self):
        env = SimpleNamespace(step_dt=0.02, episode_length_buf=torch.tensor([0, 15, 30]))
        expected = torch.tensor([[0., 1.], [0., -1.], [0., 1.]])
        torch.testing.assert_close(gait_phase(env, 0.6), expected)

    def test_legacy(self):
        cfg = load_env_cfg("Mjlab-Velocity-Flat-MicroDuck-Legacy", play=True)
        for group in cfg.observations.values():
            self.assertNotIn("gait_phase", group.terms)

    def test_control_and_reset(self):
        cfg = load_env_cfg("Mjlab-Velocity-Flat-MicroDuck", play=True)
        self.assertEqual(cfg.scene.num_envs, 1)
        cfg.scene.num_envs = 2
        cfg.episode_length_s = 0.04
        env = ManagerBasedRlEnv(cfg, device="cpu")
        self.addCleanup(env.close)
        obs, _ = env.reset()
        self.assertEqual(obs["actor"].shape, (2, 41))
        self.assertEqual(obs["critic"].shape, (2, 44))
        initial = torch.tensor([[0., 1.], [0., 1.]])
        torch.testing.assert_close(obs["actor"][:, 39:41], initial)
        self.assertAlmostEqual(env.step_dt, 0.02)
        robot = env.scene["robot"]
        legs, _ = robot.find_joints("(left|right)_.*")
        actions = torch.zeros(2, 10)
        actions[1] = 0.1
        obs, reward, done, timeout, _ = env.step(actions)
        angle = math.tau / 30
        phase = torch.tensor([math.sin(angle), math.cos(angle)]).expand(2, -1)
        for group in ("actor", "critic"):
            torch.testing.assert_close(obs[group][:, 39:41], phase)
        self.assertFalse((done | timeout).any())
        self.assertTrue(torch.isfinite(reward).all())
        expected = robot.data.default_joint_pos.clone()
        expected[:, legs] += 0.25 * actions
        torch.testing.assert_close(robot.data.joint_pos_target, expected)
        obs, _, _, timeout, _ = env.step(actions)
        self.assertTrue(timeout.all())
        self.assertTrue(torch.isfinite(obs["actor"]).all())
        torch.testing.assert_close(obs["actor"][:, 39:41], initial)
