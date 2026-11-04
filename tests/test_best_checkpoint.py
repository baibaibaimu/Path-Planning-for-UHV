import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch


def tracker(directory):
    from valve_rl.best_checkpoint import BestCheckpointTracker
    return BestCheckpointTracker(directory, 'fingerprint', 'full', 101, ['a', 'b'])


def records(coverage=(.5, .5), successes=(False, False)):
    return [dict(task_id=task, coverage=value, success=success)
            for task, value, success in zip(('a', 'b'), coverage, successes)]


def put(store, step, coverage=(.5, .5), successes=(False, False)):
    return store.record_validation(step, records(coverage, successes), {'example': 1},
                                   {'weight': torch.tensor([float(step)])}, 'smoke', 'cpu')


def test_best_prefers_success_count_before_coverage_and_writes_lightweight_payload(tmp_path):
    from valve_rl.storage import read_checkpoint
    store = tracker(tmp_path)
    put(store, 10, (.99, .99))
    put(store, 20, (1., .2), (True, False))
    state = store.state_dict()
    best = state['best_validation_record']
    assert best['training_interactions'] == 20
    assert best['success_count'] == 1 and best['mean_coverage'] == .6
    assert best['validation_task_ids'] == ['a', 'b']
    assert best['snapshot'] == 'validation_models/step_000000020.pt'
    snapshot = tmp_path/best['snapshot']
    assert (tmp_path/'best_model.pt').read_bytes() == snapshot.read_bytes()
    assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == best['model_sha256']
    assert json.loads((tmp_path/'best_model.json').read_text(encoding='utf-8')) == best
    payload = read_checkpoint(snapshot)
    assert payload['schema'] == 'evaluation_model_v1'
    assert payload['training_interactions'] == 20
    assert set(payload) == {'schema', 'fingerprint', 'method', 'seed', 'agent_config',
                            'online_state_dict', 'training_interactions', 'metadata'}
    assert payload['metadata']['validation_task_ids'] == ['a', 'b']
    assert payload['metadata']['success_count'] == 1
    assert 'optimizer' not in payload and 'replay' not in payload
    assert len(state['validation_model_records']) == 2


def test_ties_keep_earlier_model_and_each_validation_snapshot_is_preserved(tmp_path):
    store = tracker(tmp_path)
    put(store, 10, (.8, .8))
    first = (tmp_path/'best_model.pt').read_bytes()
    put(store, 20, (.8, .8))
    assert (tmp_path/'best_model.pt').read_bytes() == first
    assert store.state_dict()['best_validation_record']['training_interactions'] == 10
    assert len(list((tmp_path/'validation_models').glob('step_*.pt'))) == 2
    put(store, 30, (.8, .9))
    assert store.state_dict()['best_validation_record']['training_interactions'] == 30


@pytest.mark.parametrize('bad', [
    [dict(task_id='a', coverage=.5, success=False)],
    [dict(task_id='a', coverage=.5, success=False)]*2,
    [dict(task_id='a', coverage=.5, success=False),dict(task_id='other', coverage=.5, success=False)],
    records((float('nan'), .5)), records((float('inf'), .5)), records((1.1, .5)),
    [dict(task_id=['a'], coverage=.5, success=False),dict(task_id='b', coverage=.5, success=False)],
    [dict(task_id='a', coverage=.5, success=1),dict(task_id='b', coverage=.5, success=False)]])
def test_invalid_validation_cannot_create_a_model(tmp_path, bad):
    store = tracker(tmp_path)
    with pytest.raises(ValueError):
        store.record_validation(10, bad, {}, {'w':torch.tensor([1.])}, 'smoke', 'cpu')
    assert store.state_dict()['best_validation_record'] is None
    assert not (tmp_path/'best_model.pt').exists()


def test_resume_rolls_back_future_best_and_manifest_to_checkpoint_authority(tmp_path):
    store = tracker(tmp_path)
    put(store, 10, (.5, .6))
    authoritative = store.state_dict()
    expected = (tmp_path/'best_model.pt').read_bytes()
    put(store, 20, (.99, .99))
    assert store.state_dict()['best_validation_record']['training_interactions'] == 20
    restored = tracker(tmp_path)
    restored.load_state_dict(authoritative, 12)
    assert restored.state_dict() == authoritative
    assert (tmp_path/'best_model.pt').read_bytes() == expected
    manifest = json.loads((tmp_path/'validation_models.json').read_text(encoding='utf-8'))
    assert len(manifest['models']) == 1
    assert manifest['best']['training_interactions'] == 10
    assert (tmp_path/'validation_models/step_000000020.pt').is_file()


@pytest.mark.parametrize('damage', ['missing', 'tamper', 'wrong_state', 'future_state', 'path_escape'])
def test_bad_resume_artifacts_are_rejected_before_replacing_best(tmp_path, damage):
    store = tracker(tmp_path);put(store, 10)
    state = store.state_dict()
    if damage == 'missing': (tmp_path/state['best_validation_record']['snapshot']).unlink()
    elif damage == 'tamper': (tmp_path/state['best_validation_record']['snapshot']).write_bytes(b'tampered')
    elif damage == 'wrong_state': state['best_validation_record']['mean_coverage'] = .9
    elif damage == 'path_escape':
        state['best_validation_record']['snapshot'] = '../outside.pt'
        state['validation_model_records'][0]['snapshot'] = '../outside.pt'
    before = (tmp_path/'best_model.pt').read_bytes()
    with pytest.raises((ValueError, FileNotFoundError)):
        tracker(tmp_path).load_state_dict(state, 5 if damage == 'future_state' else 12)
    assert (tmp_path/'best_model.pt').read_bytes() == before


def test_empty_resume_removes_only_uncommitted_best_alias_and_excludes_orphan(tmp_path):
    store = tracker(tmp_path);put(store, 10)
    restored = tracker(tmp_path)
    empty = {'best_validation_record':None, 'validation_model_records':[]}
    restored.load_state_dict(empty, 0)
    assert restored.state_dict() == empty
    assert not (tmp_path/'best_model.pt').exists()
    assert not (tmp_path/'best_model.json').exists()
    assert (tmp_path/'validation_models/step_000000010.pt').is_file()


def test_tracker_snapshots_are_copied_and_not_live_tensor_aliases(tmp_path):
    store = tracker(tmp_path)
    tensor = torch.tensor([3.])
    store.record_validation(10, records(), {}, {'w':tensor}, 'smoke', 'cpu')
    tensor.fill_(99)
    snapshot = store.state_dict()
    snapshot['validation_model_records'][0]['mean_coverage'] = 0
    assert store.state_dict()['validation_model_records'][0]['mean_coverage'] == .5
    from valve_rl.storage import read_checkpoint
    assert read_checkpoint(tmp_path/'best_model.pt')['online_state_dict']['w'].item() == 3


def test_snapshot_and_restore_do_not_consume_torch_random_state(tmp_path):
    store = tracker(tmp_path)
    before = torch.get_rng_state().clone()
    put(store, 10)
    assert torch.equal(torch.get_rng_state(), before)
    tracker(tmp_path).load_state_dict(store.state_dict(), 10)
    assert torch.equal(torch.get_rng_state(), before)


def test_training_without_validation_records_has_explicit_no_best(tmp_path):
    from valve_rl.config import load_config
    from valve_rl.runner import train_run
    root=Path(__file__).resolve().parents[1]
    config=load_config(root/'configs/smoke.yaml')
    config['training'].update(steps=4,validate_every=32,checkpoint_every=4,log_every=4)
    train_run(config,tmp_path,'full',101,'cpu')
    directory=tmp_path/'runs/full/seed_101'
    complete=json.loads((directory/'complete.json').read_text(encoding='utf-8'))
    assert complete['best_model_sha256'] is None
    assert complete['best_training_interactions'] is None
    assert not (directory/'best_model.pt').exists()
    assert not (directory/'best_model.json').exists()
    manifest=json.loads((directory/'validation_models.json').read_text(encoding='utf-8'))
    assert manifest['best'] is None and manifest['models']==[]


def test_training_and_resume_keep_best_selection_and_model_identity(tmp_path, monkeypatch):
    from valve_rl.config import load_config
    import valve_rl.runner as runner
    from valve_rl.storage import read_checkpoint
    root=Path(__file__).resolve().parents[1]
    config=load_config(root/'configs/smoke.yaml')
    config['training'].update(steps=64,validate_every=16,checkpoint_every=16,log_every=16)
    config['environment']['max_steps']=64
    config['agent'].update(hidden=16,batch_size=4,capacity=128,learning_starts=8,learn_every=2)
    # Only validation scores are injected to exercise a late score regression.
    # All physical training, optimizer, snapshot bytes and resume state are real.
    def validate(agent, cfg, tasks, task_ids, variant):
        value={16:.7,32:.9,48:.8,64:.6}[agent.observe_count]
        return [dict(task_id=t,success=False,coverage=value,elapsed=0.,
                     terminal_q_abs_error=0.) for t in task_ids]
    monkeypatch.setattr(runner,'evaluate_agent',validate)
    result=runner.train_run(config,tmp_path,'full',101,'cpu',stop_after=40)
    assert not result['complete']
    directory=tmp_path/'runs/full/seed_101'
    saved=read_checkpoint(directory/'last.pt')
    assert saved['trainer']['best_validation_record']['training_interactions']==32
    assert len(saved['trainer']['validation_model_records'])==2
    runner.train_run(config,tmp_path,'full',101,'cpu',resume=True)
    complete=json.loads((directory/'complete.json').read_text(encoding='utf-8'))
    selected=json.loads((directory/'best_model.json').read_text(encoding='utf-8'))
    assert selected['training_interactions']==32
    assert complete['best_training_interactions']==32
    assert complete['best_model_sha256']==selected['model_sha256']
    assert len(list((directory/'validation_models').glob('step_*.pt')))==4
    final=read_checkpoint(directory/'final_model.pt')
    assert final['training_interactions']==64
    assert hashlib.sha256((directory/'best_model.pt').read_bytes()).hexdigest()==selected['model_sha256']
