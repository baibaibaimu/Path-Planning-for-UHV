"""CNN action masking and complete continuation tests, CPU only here."""
import copy
import importlib

import numpy as np
import pytest
import torch


def agent_module():
    try:
        return importlib.import_module("valve_rl.agent")
    except ModuleNotFoundError as exc:
        if exc.name == "valve_rl.agent":
            pytest.fail("full-map CNN agent is not implemented")
        raise


def make_agent(seed=13, device="cpu", **overrides):
    module = agent_module()
    options = dict(observation_shape=(8, 9, 13), num_actions=3, hidden=16, batch_size=2, capacity=16,
                   learning_starts=0, learn_every=1, target_interval=3, n_step=3)
    options.update(overrides)
    return module.DQNAgent(module.AgentConfig(**options), seed=seed, device=device)


def obs(value=0):
    return np.full((8, 9, 13), value, dtype=np.uint8)


@pytest.mark.parametrize("double", [False, True])
def test_masked_bootstrap_excludes_huge_invalid_q_and_zeroes_dead_ends(double):
    module = agent_module()
    online = torch.tensor([[8., 1e25, 2.], [3., 4., 5.], [float("inf"), 9., 1.]])
    target = torch.tensor([[3., 1e30, 20.], [8., 9., 10.], [float("inf"), 9., 1.]])
    masks = torch.tensor([[True, False, True], [False, False, False], [True, True, True]])
    result = module.masked_bootstrap(online, target, masks, torch.tensor([False, False, True]), double)
    torch.testing.assert_close(result, torch.tensor([3. if double else 20., 0., 0.]))


@pytest.mark.parametrize("dueling", [False, True])
def test_network_keeps_three_convolutions_and_a_spatial_pool(dueling):
    agent = make_agent(dueling=dueling)
    network = agent.online
    assert len([layer for layer in network.modules() if isinstance(layer, torch.nn.Conv2d)]) == 3
    assert network.spatial_pool.output_size == (4, 8)
    assert network.spatial_pool.output_size != (1, 1)
    q = network(torch.zeros(2, 8, 9, 13, dtype=torch.uint8))
    assert q.shape == (2, 3) and torch.isfinite(q).all()


def test_deterministic_spatial_pool_matches_adaptive_average_values_and_gradients():
    agent_module()
    module = importlib.import_module("valve_rl.networks")
    custom = module.DeterministicAdaptiveAvgPool2d((4, 8), (7, 11)).double()
    source = torch.randn(2, 3, 7, 11, dtype=torch.float64, requires_grad=True)
    reference_source = source.detach().clone().requires_grad_()
    weights = torch.randn(2, 3, 4, 8, dtype=torch.float64)
    actual = custom(source)
    expected = torch.nn.AdaptiveAvgPool2d((4, 8))(reference_source)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    (actual * weights).sum().backward()
    (expected * weights).sum().backward()
    torch.testing.assert_close(source.grad, reference_source.grad, rtol=1e-12, atol=1e-12)


def test_greedy_evaluation_advances_no_rng_and_masks_all_action_choices():
    agent = make_agent(dueling=False)
    with torch.no_grad():
        for parameter in agent.online.parameters():
            parameter.zero_()
        agent.online.head.bias.copy_(torch.tensor([2., 1e20, 1.]))
    before = copy.deepcopy(agent.state_dict())
    for _ in range(20):
        assert agent.act(obs(), np.array([True, False, True]), epsilon=0.) == 0
    after = agent.state_dict()
    assert before["exploration_rng_state"] == after["exploration_rng_state"]
    assert before["replay"]["rng_state"] == after["replay"]["rng_state"]
    torch.testing.assert_close(before["torch_rng_state"], after["torch_rng_state"], rtol=0, atol=0)
    assert set(agent.act(obs(), np.array([True, False, True]), epsilon=1.) for _ in range(100)) == {0, 2}


@pytest.mark.parametrize("bad", [np.zeros((8, 9, 13), np.float32), np.zeros((7, 9, 13), np.uint8)])
def test_agent_requires_uint8_and_exact_observation_shape(bad):
    agent = make_agent()
    with pytest.raises(ValueError, match="observation"):
        agent.act(bad, np.ones(3, bool), epsilon=0)
    with pytest.raises(ValueError, match="observation"):
        agent.observe(obs(), 0, 1, bad, False, np.ones(3, bool))
    assert agent.observe_count == 0


def test_valid_uint8_observation_may_be_a_noncontiguous_numpy_view():
    agent = make_agent()
    reversed_view = obs(7)[:, :, ::-1]
    assert not reversed_view.flags.c_contiguous
    assert agent.act(reversed_view, np.array([True, False, True]), epsilon=0) in {0, 2}


def test_agent_rejects_empty_current_mask_but_learning_terminal_empty_is_finite():
    agent = make_agent(n_step=1)
    with pytest.raises(ValueError, match="valid action"):
        agent.act(obs(), np.zeros(3, bool), 0)
    for i in range(2):
        agent.observe(obs(i), 0, 2, obs(i + 1), True, np.zeros(3, bool))
    metrics = agent.learn()
    assert {"loss", "mean_abs_td", "beta"} <= metrics.keys()
    assert metrics["unweighted_loss"] > 0
    assert metrics["raw_is_weight_mean"] == pytest.approx(1.)
    assert metrics["effective_is_weight_mean"] == pytest.approx(1.)
    assert metrics["grad_norm"] >= 0 and isinstance(metrics["grad_clipped"], bool)
    assert all(np.isfinite(v) for v in metrics.values())
    assert agent.learn() is None


def test_warmup_cadence_beta_and_target_are_based_on_the_correct_counters():
    agent = make_agent(n_step=1, learning_starts=4, learn_every=2, beta_steps=2, target_interval=2)
    initial_target = [p.clone() for p in agent.target.parameters()]
    metrics = []
    for i in range(8):
        agent.observe(obs(i), 0, 3, obs(i + 1), True, np.zeros(3, bool))
        metrics.append(agent.learn())
        if i < 5:
            for before, target in zip(initial_target, agent.target.parameters()):
                torch.testing.assert_close(before, target, rtol=0, atol=0)
        if i == 5:
            for online, target in zip(agent.online.parameters(), agent.target.parameters()):
                torch.testing.assert_close(online, target, rtol=0, atol=0)
    assert [i for i, result in enumerate(metrics) if result is not None] == [3, 5, 7]
    assert [result["beta"] for result in metrics if result is not None] == pytest.approx([.4, .7, 1.])
    assert agent.observe_count == 8 and agent.update_count == 3


@pytest.mark.parametrize("prioritized", [False, True])
def test_full_resume_has_identical_next_sample_and_gradient_update(prioritized):
    uninterrupted = make_agent(prioritized=prioritized)
    for i in range(7):
        terminal = i == 3
        uninterrupted.observe(obs(i), i % 3, float(i + 1), obs(i + 1), terminal,
                              np.zeros(3, bool) if terminal else np.array([True, False, True]))
        uninterrupted.learn()
    state = uninterrupted.state_dict()
    assert len(state["nstep"]["queue"]) == 2
    restored = make_agent(seed=999, prioritized=prioritized)
    restored.load_state_dict(state)
    left = uninterrupted.replay.sample(4, .6)
    right = restored.replay.sample(4, .6)
    np.testing.assert_array_equal(left.indices, right.indices)
    np.testing.assert_array_equal(left.weights, right.weights)
    np.testing.assert_array_equal(left.obs, right.obs)
    for agent in [uninterrupted, restored]:
        agent.observe(obs(7), 1, 8., obs(8), True, np.zeros(3, bool))
    metrics_left, metrics_right = uninterrupted.learn(), restored.learn()
    assert metrics_left == metrics_right
    for left, right in zip(uninterrupted.online.parameters(), restored.online.parameters()):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    for left, right in zip(uninterrupted.target.parameters(), restored.target.parameters()):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    assert uninterrupted.update_count == restored.update_count
    assert uninterrupted.act(obs(), np.ones(3, bool), .8) == restored.act(obs(), np.ones(3, bool), .8)
    assert all(t.device.type == "cpu" for state in restored.optimizer.state.values() for t in state.values() if torch.is_tensor(t))


def test_state_is_a_snapshot_and_restores_torch_rng_and_rejects_config_mismatch():
    agent = make_agent()
    state = agent.state_dict()
    expected = torch.rand(5)
    restored = make_agent(seed=999)
    restored.load_state_dict(state)
    torch.testing.assert_close(torch.rand(5), expected, rtol=0, atol=0)
    with torch.no_grad():
        next(agent.online.parameters()).add_(1)
    first_key = next(iter(state["online"]))
    assert not torch.equal(state["online"][first_key], agent.online.state_dict()[first_key])
    incompatible = make_agent(gamma=.9)
    with pytest.raises(ValueError, match="config"):
        incompatible.load_state_dict(state)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA-enabled PyTorch environment")
def test_cuda_resume_preserves_next_update_and_optimizer_device():
    uninterrupted = make_agent(device="cuda", n_step=1)
    for i in range(4):
        uninterrupted.observe(obs(i), 0, 2, obs(i + 1), True, np.zeros(3, bool))
        uninterrupted.learn()
    saved = uninterrupted.state_dict()
    assert saved["cuda_rng_states"]
    restored = make_agent(device="cuda", n_step=1, seed=999)
    restored.load_state_dict(saved)
    for agent in [uninterrupted, restored]:
        agent.observe(obs(5), 0, 3, obs(6), True, np.zeros(3, bool))
    assert uninterrupted.learn() == restored.learn()
    for a, b in zip(uninterrupted.online.parameters(), restored.online.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert all(t.device.type == "cuda" for state in restored.optimizer.state.values() for t in state.values() if torch.is_tensor(t))
