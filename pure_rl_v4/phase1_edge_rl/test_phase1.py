"""Unit tests for Phase 1 RichBeamFeatures, DuelingEdgeValueNetwork, and baseline parity."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "04-算法设计与实现" / "清扫臂覆盖训练工程_20261104"
FIXED = ROOT / "06-论文写作" / "2026-11-10-小论文实验验证" / "实验记录" / "面积栅格加权复算"
sys.path[:0] = [str(ROOT), str(ENGINE)]

from phase1_edge_rl.dueling_edge_dqn import DuelingEdgeDQN, DuelingEdgeValueNetwork, FloatTransition
from phase1_edge_rl.rich_features import FEATURE_COUNT, FEATURE_NAMES, RichBeamFeatures
from valve_rl.baselines import run_baseline
from valve_rl.environment import CoverageEnv
from valve_rl.physics import ExecutionConfig
from valve_rl.tasks import TaskSpec, build_tasks
from valve_rl.topology import compress_grid


class Phase1Tests(unittest.TestCase):
    def test_rich_features_do_not_mutate_env_and_distinguish_post_action_frontier(self):
        # T-shaped grid: stem from (0,0)->(0,2) then branches down (0,2)->(2,2) and right (0,2)->(0,5)
        grid = np.array(
            [
                [0, 0, 0, 0, 0, 0],
                [1, 1, 0, 1, 1, 1],
                [1, 1, 0, 1, 1, 1],
            ],
            dtype=np.uint8,
        )
        task = TaskSpec("t_grid", compress_grid(grid), grid, "n:0:0", {})
        env = CoverageEnv(task, ExecutionConfig(lateral_clean_radius=0))
        feat = RichBeamFeatures(env)
        before_state = env.state
        obs0 = feat.observation()
        self.assertEqual(env.state, before_state)
        self.assertEqual(obs0.shape, (4, FEATURE_COUNT))
        self.assertTrue(np.isfinite(obs0).all())

        # Move east to junction (0, 2)
        _, _, _, _, info = env.step(1)
        feat.advance(info)
        obs1 = feat.observation()
        col_post_min = FEATURE_NAMES.index("post_min_frontier_dist")
        col_voronoi = FEATURE_NAMES.index("voronoi_area_frac")
        col_small = FEATURE_NAMES.index("voronoi_is_small_pocket")
        # Legal actions at (0, 2): 1 (east to 0,5), 2 (south to 2,2), 3 (west backtrack to 0,0)
        self.assertGreater(obs1[1, col_post_min], 0.0)
        self.assertGreater(obs1[2, col_post_min], 0.0)
        self.assertAlmostEqual(float(obs1[3, col_voronoi]), 0.0)
        # Moving south (2 cells) vs east (3 cells): both have positive voronoi area
        self.assertGreater(obs1[1, col_voronoi], 0.0)
        self.assertGreater(obs1[2, col_voronoi], 0.0)
        self.assertEqual(float(obs1[3, col_small]), 0.0)

    def test_rich_features_on_prototype_354_terminal_and_clears_all(self):
        tasks = build_tasks(
            ENGINE / "maps" / "valve_hall.yaml",
            starts=[(0, 49)],
            area_path=FIXED / "area_templates.json",
        )
        cfg = ExecutionConfig(
            speed=1.0,
            clean_rate=1.0,
            turn_time=3.0,
            overlap_fraction=0.5,
            repeat_clean=True,
            continuous_service=True,
            lateral_clean_radius=2,
        )
        env = CoverageEnv(tasks["uniform_r0_c49"], cfg, max_steps=600)
        feat = RichBeamFeatures(env)
        rng = np.random.default_rng(42)
        for _ in range(15):
            obs = feat.observation()
            self.assertEqual(obs.shape, (4, FEATURE_COUNT))
            self.assertTrue(np.isfinite(obs).all())
            legal = np.flatnonzero(obs[:, 0] > 0.5)
            np.testing.assert_array_equal(obs[:, 0] > 0.5, env.action_mask())
            a = int(rng.choice(legal))
            _, _, _, _, info = env.step(a)
            feat.advance(info)
            if env.done:
                break
        if not env.done:
            self.assertLess(feat.potential(), 0.0)

    def test_dueling_network_permutation_equivariance_and_advantage_centering(self):
        torch.manual_seed(11)
        net = DuelingEdgeValueNetwork(FEATURE_COUNT, hidden=64).eval()
        obs = torch.rand(5, 4, FEATURE_COUNT)
        obs[:, :, 0] = torch.tensor([1.0, 0.0, 1.0, 1.0])
        obs[:, 1, :] = 0.0
        perm = [2, 0, 3, 1]
        q_orig = net(obs)
        q_perm = net(obs[:, perm])
        torch.testing.assert_close(q_perm, q_orig[:, perm])
        # Illegal slot output is 0
        self.assertTrue(torch.all(q_orig[:, 1] == 0.0))
        # Advantage centering over legal actions
        legal_mean = q_orig[:, [0, 2, 3]].mean(dim=-1, keepdim=True)
        with torch.no_grad():
            mask = obs[..., :1] > 0.5
            h = net.encode(obs)
            mean_ctx = (h * mask).sum(dim=-2, keepdim=True) / mask.sum(dim=-2, keepdim=True)
            max_ctx = h.masked_fill(~mask, -1e9).max(dim=-2, keepdim=True).values
            v = net.value_head(torch.cat((mean_ctx, max_ctx), dim=-1)).squeeze(-1)
        torch.testing.assert_close(legal_mean, v)

        # Unbatched shape (4, F) also works
        q_single = net(obs[0])
        torch.testing.assert_close(q_single, q_orig[0])

    def test_agent_never_picks_illegal_action_and_baseline_parity(self):
        agent = DuelingEdgeDQN(FEATURE_COUNT, seed=7)
        obs = np.zeros((4, FEATURE_COUNT), dtype=np.float32)
        obs[2] = 0.5
        obs[2, 0] = 1.0
        self.assertEqual(agent.choose(obs, 0.0), 2)
        self.assertEqual(agent.choose(obs, 1.0), 2)

        tasks = build_tasks(
            ENGINE / "maps" / "valve_hall.yaml",
            starts=[(0, 49)],
            area_path=FIXED / "area_templates.json",
        )
        cfg = ExecutionConfig(
            speed=1.0,
            clean_rate=1.0,
            turn_time=3.0,
            overlap_fraction=0.5,
            repeat_clean=True,
            continuous_service=True,
            lateral_clean_radius=2,
        )
        nearest_res = [
            run_baseline(CoverageEnv(tasks[t], cfg, max_steps=600), "nearest")
            for t in ("uniform_r0_c49", "weighted_r0_c49")
        ]
        self.assertAlmostEqual(sum(r["elapsed"] for r in nearest_res) / 2.0, 1290.74, places=1)

    def test_decoupled_ot_td_runs_with_zero_margin_weight(self):
        agent = DuelingEdgeDQN(FEATURE_COUNT, seed=19, learning_starts=4, batch_size=2, demo_batch_size=2, learn_every=1)
        obs = np.zeros((4, FEATURE_COUNT), dtype=np.float32)
        obs[0, 0] = 1.0
        obs[1, 0] = 1.0
        next_obs = obs.copy()
        for _ in range(8):
            agent.observe(obs, 0, 1.0, next_obs, False)
        t = FloatTransition(obs, 0, 1.0, next_obs, True, np.zeros(4, dtype=bool), 1, mc_return=10.0)
        added = agent.add_self_demonstration("u", 1000.0, ["e0", "e1"], [t, t])
        self.assertTrue(added)
        loss = agent.learn(margin_weight=0.0, self_td_weight=0.5)
        self.assertIsNotNone(loss)
        self.assertTrue(np.isfinite(loss))


if __name__ == "__main__":
    unittest.main()
