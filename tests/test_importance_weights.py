"""IS loss scaling must not alter replay probabilities or bootstrap targets."""
import copy
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from valve_rl import agent as module


def normalizer():
    assert hasattr(module, "normalize_importance_weights"), "IS loss normalization is not implemented"
    return module.normalize_importance_weights


def make_agent(**overrides):
    options = dict(observation_shape=(8, 9, 13), num_actions=3, hidden=16,
                   batch_size=4, capacity=16, learning_starts=0, learn_every=1,
                   target_interval=3, n_step=1, beta_start=.9, beta_steps=100)
    options.update(overrides)
    return module.DQNAgent(module.AgentConfig(**options), seed=13, device="cpu")


def populate(agent):
    for index in range(4):
        obs = np.full(agent.config.observation_shape, 20*index, np.uint8)
        agent.observe(obs, index % 3, float(index+2), obs+1,
                      True, np.zeros(3, dtype=bool))
    agent.replay.update_priorities(np.arange(4), np.array([1e-6, .5, 4., 16.]))


def test_global_preserves_weights_and_storage():
    weights = torch.tensor([.00001, .3, 1.], dtype=torch.float64)
    before = weights.clone()
    actual = normalizer()(weights, "global")
    assert actual is weights
    torch.testing.assert_close(weights, before, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_batch_mean_preserves_ratios_and_does_not_mutate_raw_weights(dtype):
    weights = torch.tensor([1e-4, 2e-4, 4e-4], dtype=dtype)
    before = weights.clone()
    actual = normalizer()(weights, "batch_mean")
    assert actual is not weights and actual.dtype == weights.dtype
    assert actual.mean().item() == pytest.approx(1., rel=.001)
    torch.testing.assert_close(actual/actual[-1], weights/weights[-1])
    torch.testing.assert_close(weights, before, rtol=0, atol=0)


def test_batch_mean_handles_tiny_and_near_overflow_float32_weights():
    for weights in (torch.tensor([1e-40, 2e-40, 4e-40]),
                    torch.tensor([1e38, 2e38, 3e38])):
        actual = normalizer()(weights, "batch_mean")
        assert torch.isfinite(actual).all() and (actual > 0).all()
        assert actual.mean().item() == pytest.approx(1., rel=1e-6)
        torch.testing.assert_close(actual/actual[-1], weights/weights[-1])


@pytest.mark.parametrize("mode", ["global", "batch_mean"])
@pytest.mark.parametrize("bad", [torch.tensor([]), torch.tensor([0., 1.]),
                                 torch.tensor([-1., 1.]), torch.tensor([float("nan")]),
                                 torch.tensor([float("inf")]), torch.tensor([1, 2]),
                                 torch.tensor([True]), torch.tensor([1+0j])])
def test_normalization_rejects_invalid_weights(mode, bad):
    with pytest.raises(ValueError, match="weight"):
        normalizer()(bad, mode)


@pytest.mark.parametrize("bad", ["mean", "", None, True, ["global"]])
def test_agent_and_normalizer_reject_unknown_modes(bad):
    with pytest.raises(ValueError, match="importance_normalization"):
        make_agent(importance_normalization=bad)
    with pytest.raises(ValueError, match="normalization"):
        normalizer()(torch.ones(2), bad)


def test_default_mode_is_global_and_checkpoint_records_it():
    agent = make_agent()
    assert agent.config.importance_normalization == "global"
    assert agent.state_dict()["config"]["importance_normalization"] == "global"


@pytest.mark.parametrize("mode", ["global", "batch_mean"])
def test_real_learn_uses_effective_weights_and_preserves_replay_priorities_formula(mode):
    agent = make_agent(importance_normalization=mode)
    populate(agent)
    rng = copy.deepcopy(agent.replay.rng.bit_generator.state)
    batch = agent.replay.sample(agent.config.batch_size, beta=agent.config.beta_start)
    agent.replay.rng.bit_generator.state = rng
    raw = torch.as_tensor(batch.weights)
    effective = raw if mode == "global" else raw/raw.mean()
    with torch.no_grad():
        q = agent.online(torch.as_tensor(batch.obs)).gather(1, torch.as_tensor(batch.actions)[:, None]).squeeze(1)
        expected = torch.as_tensor(batch.rewards)  # All four actual transitions terminate.
        per_item = F.smooth_l1_loss(q, expected, reduction="none")
        priorities = (expected-q).abs().numpy().astype(np.float64)+agent.config.priority_epsilon
    result = agent.learn()
    assert result["loss"] == pytest.approx(float((per_item*effective).mean()), rel=2e-6)
    assert result["unweighted_loss"] == pytest.approx(float(per_item.mean()), rel=2e-6)
    for label, values in (("raw", raw), ("effective", effective)):
        assert result[f"{label}_is_weight_mean"] == pytest.approx(values.mean().item(), rel=2e-6)
        assert result[f"{label}_is_weight_min"] == pytest.approx(values.min().item(), rel=2e-6)
        assert result[f"{label}_is_weight_max"] == pytest.approx(values.max().item(), rel=2e-6)
    assert 0 < result["raw_is_weight_mean"] < .01
    if mode == "batch_mean":
        assert result["effective_is_weight_mean"] == pytest.approx(1.)
        assert result["loss"] > float((per_item*raw).mean())*100
    # Duplicate sampled identities use the last supplied priority, as before.
    for index, priority in zip(batch.indices, priorities):
        assert agent.replay.priorities[index] == pytest.approx(priority)
    assert result["mean_abs_td"] == pytest.approx(float((expected-q).abs().mean()))
    assert result["grad_norm"] >= 0 and isinstance(result["grad_clipped"], bool)


def test_gradient_metrics_report_preclip_norm_and_actual_clipping():
    agent = make_agent(importance_normalization="batch_mean", grad_clip=1e-6)
    populate(agent)
    result = agent.learn()
    after_norm = torch.linalg.vector_norm(torch.cat([p.grad.flatten() for p in agent.online.parameters() if p.grad is not None]))
    assert result["grad_norm"] > agent.config.grad_clip
    assert result["grad_clipped"] is True
    assert after_norm.item() <= agent.config.grad_clip*1.01


@pytest.mark.parametrize("mode", ["global", "batch_mean"])
def test_resume_retains_mode_sample_optimizer_and_next_update(mode):
    original = make_agent(importance_normalization=mode)
    populate(original)
    original.learn()
    snapshot = original.state_dict()
    restored = make_agent(importance_normalization=mode)
    restored.load_state_dict(snapshot)
    for agent in (original, restored):
        obs = np.zeros(agent.config.observation_shape, np.uint8)
        agent.observe(obs, 1, 4., obs, True, np.zeros(3, bool))
    assert original.learn() == restored.learn()
    for a, b in zip(original.online.parameters(), restored.online.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    incompatible = make_agent(importance_normalization="batch_mean" if mode == "global" else "global")
    with pytest.raises(ValueError, match="config"):
        incompatible.load_state_dict(snapshot)


def legacy_module():
    path = Path(__file__).resolve().parents[2]/"固定起点引导工程_20261028/valve_rl/agent.py"
    if not path.is_file():
        pytest.skip("Immutable preceding project is needed for cross-version equality audit")
    name = "valve_rl._preceding_agent_for_equality_test"
    spec = importlib.util.spec_from_file_location(name, path)
    legacy = importlib.util.module_from_spec(spec)
    sys.modules[name] = legacy
    spec.loader.exec_module(legacy)
    return legacy


def test_default_global_update_is_parameter_exact_with_preceding_implementation():
    old = legacy_module()
    current = make_agent()
    options = dict(current.state_dict()["config"])
    options.pop("importance_normalization")
    options.pop("budget_encoding",None)
    options.pop("budget_scale",None)
    options.pop("demonstration_weight",None)
    options.pop("demonstration_batch_size",None)
    preceding = old.DQNAgent(old.AgentConfig(**options), seed=13, device="cpu")
    for agent in (current, preceding):
        populate(agent)
    for index in range(4):
        fresh = current.learn()
        reference = preceding.learn()
        for field in ("loss", "mean_abs_td", "beta"):
            assert fresh[field] == reference[field]
        for a, b in zip(current.online.parameters(), preceding.online.parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        for a, b in zip(current.target.parameters(), preceding.target.parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        for agent in (current, preceding):
            obs = np.full(agent.config.observation_shape, 80+index, np.uint8)
            agent.observe(obs, 1, 3., obs, True, np.zeros(3, bool))
