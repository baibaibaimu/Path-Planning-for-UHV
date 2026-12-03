import unittest

import numpy as np
import torch

from beam_features import BeamFeatures, FEATURE_NAMES
from edge_dqn import EdgeDQN, EdgeValueNetwork, pack, shaped_reward
from valve_rl.environment import CoverageEnv
from valve_rl.physics import ExecutionConfig
from valve_rl.tasks import TaskSpec
from valve_rl.topology import compress_grid


class EdgeDQNTests(unittest.TestCase):
    def test_smooth_distance_distinguishes_far_candidates_without_changing_reward_potential(self):
        grid = np.zeros((1, 180), dtype=np.uint8)
        graph = compress_grid(grid, forced_nodes=((0, 5), (0, 10), (0, 15), (0, 170)))
        env = CoverageEnv(TaskSpec("long", graph, grid, "n:0:0", {}), ExecutionConfig())
        base = BeamFeatures(env, onward_enabled=False)
        smooth = BeamFeatures(env, onward_enabled=False, smooth_distance=True)
        for action in (1, 1, 1, 1, 3, 3):
            _, _, _, _, info = env.step(action)
            base.advance(info)
            smooth.advance(info)
            self.assertEqual(base.potential(), smooth.potential())
        self.assertEqual(env.state.node, "n:0:10")
        self.assertAlmostEqual(smooth.potential(), -4.8)
        col = FEATURE_NAMES.index("destination_frontier_distance")
        old, new = base.observation(), smooth.observation()
        np.testing.assert_array_equal(np.delete(old, col, axis=1), np.delete(new, col, axis=1))
        self.assertEqual(float(old[1, col]), 1.)
        self.assertEqual(float(old[3, col]), 1.)
        self.assertAlmostEqual(float(new[1, col]), 155. / 215.)
        self.assertAlmostEqual(float(new[3, col]), 165. / 225.)
        self.assertLess(pack(new)[1, col], pack(new)[3, col])

    def test_remaining_fraction_matches_each_candidate_and_encodes_complete(self):
        grid = np.array([[0, 0, 0], [1, 1, 0], [1, 1, 0]], dtype=np.uint8)
        task = TaskSpec("test", compress_grid(grid), grid, "n:0:0", {})
        env = CoverageEnv(task, ExecutionConfig(lateral_clean_radius=0))
        base = BeamFeatures(env, onward_enabled=False)
        proposed = BeamFeatures(env, onward_enabled=False, remaining_fraction_enabled=True)
        column = FEATURE_NAMES.index("onward_first_clean_area")
        for step in range(2):
            actual = proposed.observation()
            expected = base.observation()
            np.testing.assert_array_equal(np.delete(actual, column, axis=1),
                                          np.delete(expected, column, axis=1))
            self.assertEqual(proposed.potential(), base.potential())
            self.assertTrue(np.all(actual[~env.action_mask(), column] == 0))
            remaining = len(task.graph.surfaces) - len(env.state.covered)
            available = np.flatnonzero(env.action_mask())
            for action in available:
                edge = env.edge_for_action(action)
                will_clean = len(env.predict_transition(edge).newly_covered)
                self.assertAlmostEqual(float(actual[action, column]), will_clean / remaining)
                self.assertEqual(pack(actual)[action, column] == 255, will_clean == remaining)
            selected = int(available[np.argmax(actual[available, column])])
            _, _, _, _, info = env.step(selected)
            proposed.advance(info)
            base.advance(info)
        self.assertTrue(env.done)
        self.assertFalse(proposed.observation().any())

    def test_removing_onward_signal_keeps_other_policy_inputs_and_potential(self):
        grid = np.array([[0, 0, 0], [1, 1, 0], [1, 1, 0]], dtype=np.uint8)
        task = TaskSpec("test", compress_grid(grid), grid, "n:0:0", {})
        env = CoverageEnv(task, ExecutionConfig(lateral_clean_radius=0))
        reference = BeamFeatures(env)
        ablation = BeamFeatures(env, onward_enabled=False)
        reference_obs, ablation_obs = reference.observation(), ablation.observation()
        column = FEATURE_NAMES.index("onward_first_clean_area")
        self.assertGreater(reference_obs[:, column].max(), 0.)
        self.assertTrue(np.all(ablation_obs[:, column] == 0.))
        np.testing.assert_array_equal(np.delete(reference_obs, column, axis=1),
                                      np.delete(ablation_obs, column, axis=1))
        self.assertEqual(reference.potential(), ablation.potential())

    def test_policy_scores_follow_permutation_of_legal_candidates(self):
        torch.manual_seed(8)
        model = EdgeValueNetwork(6)
        obs = torch.rand(3, 4, 6)
        obs[:, :, 0] = torch.tensor([1., 0., 1., 1.])
        obs[:, 1] = 0
        order = [2, 0, 3, 1]
        torch.testing.assert_close(model(obs[:, order]), model(obs)[:, order])

    def test_epsilon_does_not_enable_illegal_slots(self):
        agent = EdgeDQN(6, seed=7)
        obs = np.zeros((4, 6), dtype=np.float32)
        obs[2] = 1.
        self.assertEqual(agent.choose(obs, 0.), 2)
        self.assertEqual(agent.choose(obs, 1.), 2)
        terminal = np.zeros_like(obs)
        agent.observe(obs, 2, 2.5, terminal, True)
        batch = agent.replay.sample(1, .4)
        self.assertTrue(batch.terminals[0])
        self.assertFalse(batch.next_masks.any())
        self.assertAlmostEqual(float(batch.rewards[0]), 2.5)

    def test_discounted_shaping_telescopes_with_terminal_potential(self):
        gamma = .98
        phis = [-2., -3., -1., 0.]
        increments = [shaped_reward(0., phis[i], phis[i+1], gamma) for i in range(3)]
        self.assertAlmostEqual(sum(gamma**i * term for i, term in enumerate(increments)), 2.)


if __name__ == "__main__":
    unittest.main()
