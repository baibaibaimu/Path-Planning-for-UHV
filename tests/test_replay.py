"""Replay, priority, and n-step boundary tests written before implementation."""
import importlib

import numpy as np
import pytest


def replay_module():
    try:
        return importlib.import_module("valve_rl.replay")
    except ModuleNotFoundError as exc:
        if exc.name == "valve_rl.replay":
            pytest.fail("full-map replay module is not implemented")
        raise


def item(module, reward=1., value=0, terminal=False, horizon=1):
    return module.Transition(np.full((8, 3, 4), value, np.uint8), 0, reward,
                             np.full((8, 3, 4), value + 1, np.uint8), terminal,
                             np.array([True, False, True]), horizon)


def buffer(module, prioritized=True, seed=13, capacity=8):
    return module.ReplayBuffer(capacity, (8, 3, 4), 3, prioritized=prioritized, alpha=.6, seed=seed)


def test_nstep_flush_keeps_actual_horizons_and_has_no_episode_leakage():
    module = replay_module()
    acc = module.NStepAccumulator(3, .5)
    emitted = []
    for i, reward in enumerate([1, 2, 4]):
        emitted += acc.append(item(module, value=i).obs, 0, reward, item(module, value=i).next_obs,
                              i == 2, np.zeros(3, dtype=bool) if i == 2 else np.array([True, False, True]))
    assert [r.horizon for r in emitted] == [3, 2, 1]
    assert [r.reward for r in emitted] == [3, 4, 4]
    assert all(r.terminal and not r.next_mask.any() for r in emitted)
    assert all(r.obs.dtype == np.uint8 and r.next_obs.dtype == np.uint8 for r in emitted)
    next_episode = acc.append(item(module).obs, 1, 100, item(module).next_obs, True, np.zeros(3, bool))
    assert len(next_episode) == 1 and next_episode[0].reward == 100 and next_episode[0].horizon == 1


def test_nstep_state_restores_unfinished_tail_and_copies_arrays():
    module = replay_module()
    acc = module.NStepAccumulator(3, .9)
    observation = item(module).obs
    mask = np.array([True, False, True])
    assert acc.append(observation, 0, 2, item(module).next_obs, False, mask) == []
    snapshot = acc.state_dict()
    observation[:] = 255
    mask[:] = False
    restored = module.NStepAccumulator(3, .9)
    restored.load_state_dict(snapshot)
    first, last = restored.append(item(module).obs, 1, 3, item(module).next_obs, True, np.zeros(3, bool))
    assert first.reward == pytest.approx(4.7) and first.horizon == 2
    assert first.obs.max() == 0 and last.horizon == 1
    assert not first.next_mask.any()


def test_priorities_have_one_alpha_power_and_full_buffer_is_normalizer():
    module = replay_module()
    replay = buffer(module)
    for value in range(3):
        replay.add(item(module, value=value))
    replay.update_priorities(np.arange(3), np.array([1., 4., 16.]))
    probabilities = np.array([1., 4., 16.]) ** .6
    probabilities /= probabilities.sum()
    np.testing.assert_allclose(replay.probabilities(), probabilities)
    batch = replay.sample(6000, beta=.4)
    np.testing.assert_allclose(np.bincount(batch.indices, minlength=3) / 6000, probabilities, atol=.025)
    np.testing.assert_allclose(batch.weights, (probabilities.min() / probabilities[batch.indices]) ** .4, rtol=1e-6)
    assert batch.obs.dtype == np.uint8 and batch.next_obs.dtype == np.uint8


def test_uniform_replay_ignores_priority_updates_and_has_weights_one():
    module = replay_module()
    replay = buffer(module, prioritized=False)
    for value in range(4):
        replay.add(item(module, value=value))
    before = replay.state_dict()
    replay.update_priorities(np.arange(4), np.array([1e-6, 1, 1e6, 8.]))
    after = replay.state_dict()
    np.testing.assert_array_equal(before["priorities"], after["priorities"])
    np.testing.assert_array_equal(replay.probabilities(), np.full(4, .25))
    batch = replay.sample(4, beta=1.)
    assert sorted(batch.indices.tolist()) == [0, 1, 2, 3]
    np.testing.assert_array_equal(batch.weights, np.ones(4))


@pytest.mark.parametrize("prioritized", [False, True])
def test_replay_restore_preserves_ring_data_and_next_sample_exactly(prioritized):
    module = replay_module()
    original = buffer(module, prioritized=prioritized, capacity=3)
    for value in range(7):
        original.add(item(module, value=value))
    original.update_priorities(np.arange(3), np.array([2., 7., .1]))
    original.sample(5, beta=.5)
    state = original.state_dict()
    restored = buffer(module, prioritized=prioritized, seed=999, capacity=3)
    restored.load_state_dict(state)
    assert restored.state_dict()["position"] == state["position"]
    assert sorted(restored.state_dict()["obs"][:, 0, 0, 0].tolist()) == [4, 5, 6]
    left, right = original.sample(10, beta=.7), restored.sample(10, beta=.7)
    for field in ("obs", "actions", "rewards", "next_obs", "terminals", "next_masks", "horizons", "indices", "weights", "probabilities"):
        np.testing.assert_array_equal(getattr(left, field), getattr(right, field))


def test_serialized_replay_contains_only_initialized_uint8_observations():
    module = replay_module()
    replay = buffer(module, capacity=100)
    replay.add(item(module))
    state = replay.state_dict()
    assert state["obs"].shape == (1, 8, 3, 4)
    assert state["obs"].dtype == np.uint8
    assert state["next_masks"].shape == (1, 3)
    restored = buffer(module, capacity=99)
    with pytest.raises(ValueError, match="config"):
        restored.load_state_dict(state)


def test_replay_rejects_float_or_wrong_shape_observations():
    module = replay_module()
    replay = buffer(module)
    valid = item(module)
    bad = module.Transition(valid.obs.astype(np.float32), 0, 1., valid.next_obs, False, valid.next_mask, 1)
    with pytest.raises(ValueError, match="uint8"):
        replay.add(bad)
