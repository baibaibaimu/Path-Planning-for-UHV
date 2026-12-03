"""Fit an existing network to independently replayed optimized routes."""
import argparse
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

TASK_IDS = ('uniform_r0_c49', 'weighted_r0_c49')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--teacher', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--max-updates', type=int, default=1200)
    parser.add_argument('--areas', type=Path, required=True)
    args = parser.parse_args()
    destination = args.out/'optimized_model.pt'
    if destination.exists():
        raise FileExistsError(destination)
    sys.path.insert(0, str(args.root))
    from valve_rl.agent import DQNAgent
    from valve_rl.config import load_config
    from valve_rl.runner import agent_configuration, evaluate_agent, make_env, make_tasks, validate_completed_run
    from valve_rl.storage import checkpoint, read_checkpoint, write_json

    torch.set_num_threads(1)
    config = load_config(args.root / 'configs/arm2.yaml')
    config['area_path'] = args.areas.resolve()
    tasks = make_tasks(config)
    teacher = json.loads(args.teacher.read_text(encoding='utf-8'))
    routes = {task_id: teacher['routes'][task_id]['route'] for task_id in TASK_IDS}
    source_config = load_config(args.root / 'configs/arm2.yaml')
    base, source_sha = validate_completed_run(source_config, args.root/'outputs/arm2', 'full', 101)
    observations, masks, labels = [], [], []
    seen = {}
    for task_id in TASK_IDS:
        env = make_env(config, tasks[task_id])
        obs = env.reset()
        for edge_id in routes[task_id]:
            mask = env.action_mask()
            action = env.action_for_edge(edge_id)
            if not mask[action]:
                raise ValueError(f'Illegal demonstration edge in {task_id}')
            key = hashlib.sha256(obs.tobytes() + mask.tobytes()).hexdigest()
            if seen.setdefault(key, action) != action:
                raise ValueError('Conflicting demonstration labels for the same observation')
            observations.append(obs.copy())
            masks.append(mask.copy())
            labels.append(action)
            obs, _, _, _, _ = env.step(action)
        summary = env.summary()
        if not summary['success'] or summary['route'] != routes[task_id]:
            raise ValueError(f'Demonstration is not a complete route in {task_id}')
        if abs(summary['elapsed'] - teacher['routes'][task_id]['elapsed']) > 1e-7:
            raise ValueError('Demonstration elapsed time differs from the replay')

    actor = DQNAgent(agent_configuration(config, make_env(config, tasks[TASK_IDS[0]]), 'full'), 101, args.device)
    actor.online.load_state_dict(base['online_state_dict'], strict=True)
    inputs = torch.as_tensor(np.stack(observations), device=actor.device)
    legal = torch.as_tensor(np.stack(masks), device=actor.device)
    target = torch.as_tensor(labels, device=actor.device)
    optimizer = torch.optim.Adam(actor.online.parameters(), lr=0.0003)
    batches = np.random.default_rng(2301).integers(len(labels), size=(args.max_updates, 64))
    trace = []
    exact = False
    for update, batch in enumerate(batches, start=1):
        actor.online.train()
        index = torch.as_tensor(batch, device=actor.device)
        logits = actor.online(inputs[index]).masked_fill(~legal[index], -torch.inf)
        loss = F.cross_entropy(logits, target[index])
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.online.parameters(), 10.)
        optimizer.step()
        if update % 100 and update != args.max_updates:
            continue
        actor.online.eval()
        with torch.inference_mode():
            matches = actor.online(inputs).masked_fill(~legal, -torch.inf).argmax(1) == target
            accuracy = float(matches.float().mean())
        rows = evaluate_agent(actor, config, tasks, TASK_IDS, 'full')
        exact = all(row['success'] and row['route'] == routes[row['task_id']] for row in rows)
        trace.append({'updates': update, 'label_accuracy': accuracy, 'exact_routes': exact, 'tasks': rows})
        print(json.dumps({'updates': update, 'label_accuracy': accuracy, 'exact_routes': exact,
                          'coverage': [row['coverage'] for row in rows],
                          'elapsed': [row['elapsed'] for row in rows]}, ensure_ascii=True), flush=True)
        if exact:
            break

    args.out.mkdir(parents=True, exist_ok=True)
    record = {'schema': 'arm2_route_optimization_fit_v1', 'source_model_sha256': source_sha,
              'teacher_sha256': hashlib.sha256(args.teacher.read_bytes()).hexdigest(),
              'area_templates_sha256': hashlib.sha256(args.areas.read_bytes()).hexdigest(),
              'offline_updates': update, 'additional_online_interactions': 0,
              'inherited_online_interactions': base['metadata']['total_online_interactions'],
              'known_standalone_offline_updates_total': 1200 + update,
              'demonstration_rows': len(labels), 'reproduces_teacher': exact,
              'validation': trace, 'final': {row['task_id']: row for row in rows}}
    if not exact:
        write_json(args.out/'policy_fit.json', record)
        raise RuntimeError('The bounded fit did not reproduce both complete teacher routes')
    model = deepcopy(base)
    model['online_state_dict'] = {name: tensor.detach().cpu().clone()
                                  for name, tensor in actor.online.state_dict().items()}
    model['agent_config'] = asdict(actor.config)
    model['metadata']['offline_route_optimization'] = {k:v for k,v in record.items() if k not in ('validation','final')}
    model['metadata']['original_source_fingerprint'] = base['fingerprint']
    model['fingerprint'] = hashlib.sha256(json.dumps(model['metadata']['offline_route_optimization'], sort_keys=True).encode()).hexdigest()
    checkpoint(destination, model)
    recovered = read_checkpoint(destination)
    actor.online.load_state_dict(recovered['online_state_dict'], strict=True)
    checked = evaluate_agent(actor, config, tasks, TASK_IDS, 'full')
    if not all(row['success'] and row['route'] == routes[row['task_id']] for row in checked):
        raise ValueError('Saved model failed independent greedy replay')
    record['model_sha256'] = hashlib.sha256(destination.read_bytes()).hexdigest()
    record['saved_model_replay_verified'] = True
    write_json(args.out/'policy_fit.json', record)


if __name__ == '__main__':
    main()
