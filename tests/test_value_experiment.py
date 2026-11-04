import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from valve_rl.config import BASE_DEFAULTS, validate_config
from valve_rl.agent import AgentConfig, DQNAgent
from valve_rl.physics import BeamEdge, BeamGraph, Surface
from valve_rl.tasks import TaskSpec
from valve_rl.runner import evaluate_agent, make_env


def test_normalization_default_and_invalid_configuration():
    assert BASE_DEFAULTS['agent'].get('importance_normalization') == 'global'
    config = copy.deepcopy(BASE_DEFAULTS)
    config['agent']['importance_normalization'] = 'unknown'
    with pytest.raises(ValueError, match='importance_normalization'):
        validate_config(config)


@pytest.mark.parametrize('finish', [True, False])
def test_terminal_q_audit_measures_exact_selected_action_without_changing_policy(finish):
    nodes = dict(A=(0, 0), B=(0, 1), C=(0, 2))
    edges = dict(ab=BeamEdge('ab', 'A', 'B', 1, ('ab',)))
    surfaces = dict(ab=Surface('ab', 1))
    if not finish:
        edges['bc'] = BeamEdge('bc', 'B', 'C', 1, ('bc',))
        surfaces['bc'] = Surface('bc', 1)
    task = TaskSpec('small', BeamGraph(nodes, edges, surfaces), np.zeros((1, 3), np.uint8), 'A', {'decision_mode': 'node'})
    config = copy.deepcopy(BASE_DEFAULTS)
    config['environment']['max_steps'] = 1
    config['rewards']['frontier_weight'] = 0
    env = make_env(config, task)
    agent = DQNAgent(AgentConfig(env.observation_shape, env.num_actions, hidden=16, capacity=16, batch_size=2), 101, 'cpu')
    with torch.no_grad():
        for parameter in agent.online.parameters():
            parameter.zero_()
        agent.online.value.bias.fill_(7)
    rng_before = copy.deepcopy(agent.exploration_rng.bit_generator.state)
    observation = env.reset()
    action = agent.act(observation, env.action_mask(), 0)
    _, exact_reward, _, _, _ = env.step(action)
    row = evaluate_agent(agent, config, {'small': task}, ['small'], 'full')[0]
    assert row['terminal_selected_q'] == 7
    assert row['terminal_reward'] == pytest.approx(exact_reward)
    assert row['terminal_q_abs_error'] == pytest.approx(abs(7-exact_reward))
    assert row['terminal_steps_remaining'] == 1
    assert row['success'] is finish
    assert row['route'] == env.route
    assert row['elapsed'] == env.summary()['elapsed']
    assert agent.exploration_rng.bit_generator.state == rng_before


def test_learning_scale_report_preserves_missing_fields_and_observed_clip_fraction(tmp_path):
    from valve_rl.learning_diagnostics import learning_scale_report
    directory = tmp_path/'runs/full/seed_101'
    directory.mkdir(parents=True)
    rows = [dict(method='full', seed=101, interaction=10, loss=.001, mean_abs_td=3.,
                 unweighted_loss=2.5, raw_is_weight_mean=.0004, effective_is_weight_mean=1.,
                 grad_norm=12., grad_clipped=True),
            dict(method='full', seed=101, interaction=20, loss=.002, mean_abs_td=2.,
                 unweighted_loss=1.5, raw_is_weight_mean=.0005, effective_is_weight_mean=1.,
                 grad_norm=4., grad_clipped=False),
            dict(method='full', seed=101, interaction=30, loss=.1, mean_abs_td=1.)]
    (directory/'training_updates.jsonl').write_text('\n'.join(json.dumps(r) for r in rows), encoding='utf-8')
    (directory/'validation.jsonl').write_text(json.dumps(dict(method='full', seed=101, interaction=20,
        mean_terminal_q_abs_error=4.2, terminal_q_error_count=2, mean_coverage=.5)), encoding='utf-8')
    report = learning_scale_report(tmp_path)
    item = report['summary'][0]
    assert item['observed_log_rows'] == 3
    assert item['clip_observations'] == 2
    assert item['clip_fraction'] == .5
    assert item['raw_is_weight_mean'] == pytest.approx(.00045)
    assert item['missing_metric_rows'] == 1
    assert (tmp_path/'analysis/learning_updates.csv').is_file()
    assert (tmp_path/'analysis/validation_q_error.csv').is_file()
