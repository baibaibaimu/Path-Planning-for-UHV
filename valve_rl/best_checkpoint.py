"""Validation-only model selection with checkpoint-authoritative rollback.

Snapshots contain online weights only. They cannot be used to resume learning;
the trainer's complete checkpoint owns which validation records are committed.
"""
import copy
import hashlib
import math
import os
from pathlib import Path
import re
import shutil

import torch

from .storage import checkpoint, read_checkpoint, write_json


SELECTION_RULE = 'maximize success_count then mean_coverage on validation_task_ids; ties retain earliest'
COMPLETE_TIME_SELECTION_RULE = ('maximize success_count then mean_coverage on validation_task_ids; '
    'when every declared task succeeds minimize mean_complete_elapsed; ties retain earliest')


def _step(value, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, int) or value < (0 if allow_zero else 1):
        raise ValueError('validation training_interactions must be a valid nonnegative integer' if allow_zero
                         else 'validation training_interactions must be a positive integer')
    return value


def _elapsed(value):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value <= 0):
        raise ValueError('complete validation elapsed must be positive and finite')
    return float(value)


def validation_score(records, task_ids):
    """Validate the complete declared task set before computing a score."""
    if not isinstance(records, (list, tuple)) or len(records) != len(task_ids):
        raise ValueError('validation records must exactly cover the declared task set')
    if any(not isinstance(row, dict) for row in records):
        raise ValueError('validation records must be mappings')
    observed = [row.get('task_id') for row in records]
    if (any(not isinstance(task_id, str) for task_id in observed)
            or set(observed) != set(task_ids) or len(set(observed)) != len(observed)):
        raise ValueError('validation task IDs are missing, duplicated, or unexpected')
    indexed = {row['task_id']: row for row in records}
    values = []
    successes = 0
    for task_id in task_ids:
        row = indexed[task_id]
        if not isinstance(row.get('success'), bool):
            raise ValueError('validation success must be boolean')
        coverage = row.get('coverage')
        if isinstance(coverage, bool) or not isinstance(coverage, (int, float)):
            raise ValueError('validation coverage must be numeric')
        coverage = float(coverage)
        if not math.isfinite(coverage) or not 0 <= coverage <= 1:
            raise ValueError('validation coverage must be finite and between zero and one')
        if row['success'] and coverage != 1.:
            raise ValueError('successful validation must report complete coverage')
        successes += row['success']
        values.append(coverage)
    return int(successes), sum(values)/len(values)


class BestCheckpointTracker:
    def __init__(self, run_dir, fingerprint, method, seed, validation_task_ids, *,
                 allow_zero=False, rank_full_elapsed=False):
        self.run_dir = Path(run_dir).resolve()
        self.fingerprint, self.method, self.seed = fingerprint, method, int(seed)
        self.task_ids = list(validation_task_ids)
        if type(allow_zero) is not bool or type(rank_full_elapsed) is not bool:
            raise ValueError('validation selection options must be boolean')
        self.allow_zero, self.rank_full_elapsed = allow_zero, rank_full_elapsed
        self.selection_rule = COMPLETE_TIME_SELECTION_RULE if rank_full_elapsed else SELECTION_RULE
        if (not self.task_ids or any(not isinstance(x, str) for x in self.task_ids)
                or len(set(self.task_ids)) != len(self.task_ids)):
            raise ValueError('declare distinct validation task IDs')
        self.best = None
        self.records = []

    def state_dict(self):
        return copy.deepcopy(dict(best_validation_record=self.best,
                                  validation_model_records=self.records))

    def _identity(self):
        return dict(fingerprint=self.fingerprint, method=self.method, seed=self.seed,
                    validation_task_ids=self.task_ids, task_count=len(self.task_ids),
                    selection_rule=self.selection_rule)

    def _score(self, record):
        score = record['success_count'], record['mean_coverage']
        if self.rank_full_elapsed:
            score += (-record['mean_complete_elapsed'] if record['success_count']==len(self.task_ids) else 0.,)
        return score

    def _manifest(self):
        write_json(self.run_dir/'validation_models.json', dict(
            schema='validation_models_manifest_v1', **self._identity(),
            models=self.records, best=self.best))

    def _publish_best(self, best):
        model_path = self.run_dir/'best_model.pt'
        metadata_path = self.run_dir/'best_model.json'
        if best is None:
            # These two generated aliases may refer to an uncommitted future
            # validation after a crash. Snapshots themselves remain for audit.
            model_path.unlink(missing_ok=True)
            metadata_path.unlink(missing_ok=True)
            return
        source = self.run_dir/best['snapshot']
        temporary = model_path.with_name(model_path.name+'.tmp')
        with source.open('rb') as incoming, temporary.open('wb') as outgoing:
            shutil.copyfileobj(incoming, outgoing)
            outgoing.flush()
            os.fsync(outgoing.fileno())
        os.replace(temporary, model_path)
        write_json(metadata_path, best)

    def _validate_record(self, record, maximum_step):
        if not isinstance(record, dict):
            raise ValueError('invalid validation model record')
        if any(record.get(key) != value for key, value in self._identity().items()):
            raise ValueError('validation model identity or selection rule differs')
        step = _step(record.get('training_interactions'), self.allow_zero)
        if step > maximum_step:
            raise ValueError('validation record is newer than the trainer checkpoint')
        expected_path = f'validation_models/step_{step:09d}.pt'
        if record.get('snapshot') != expected_path:
            raise ValueError('validation snapshot path differs from its training step')
        sha = record.get('model_sha256')
        if not isinstance(sha, str) or not re.fullmatch(r'[0-9a-f]{64}', sha):
            raise ValueError('invalid validation model checksum')
        success = record.get('success_count')
        coverage = record.get('mean_coverage')
        if (isinstance(success, bool) or not isinstance(success, int) or not 0 <= success <= len(self.task_ids)
                or isinstance(coverage, bool) or not isinstance(coverage, (int, float))
                or not math.isfinite(coverage) or not 0 <= coverage <= 1):
            raise ValueError('invalid validation score')
        if self.rank_full_elapsed:
            if 'mean_complete_elapsed' not in record:
                raise ValueError('complete validation elapsed is missing')
            if success == len(self.task_ids):
                _elapsed(record['mean_complete_elapsed'])
                if coverage != 1.:
                    raise ValueError('complete validation score requires full coverage')
            elif record['mean_complete_elapsed'] is not None:
                raise ValueError('partial validation has no mean complete elapsed')
        source = self.run_dir/expected_path
        if not source.is_file():
            raise FileNotFoundError(f'committed validation snapshot is missing: {source}')
        if hashlib.sha256(source.read_bytes()).hexdigest() != sha:
            raise ValueError('committed validation snapshot checksum differs')
        saved = read_checkpoint(source)
        expected = dict(schema='evaluation_model_v1', fingerprint=self.fingerprint,
                        method=self.method, seed=self.seed, training_interactions=step)
        if any(saved.get(key) != value for key, value in expected.items()):
            raise ValueError('validation snapshot payload identity differs')
        metadata = saved.get('metadata', {})
        metadata_keys = ('validation_task_ids', 'task_count', 'selection_rule', 'success_count', 'mean_coverage')
        if self.rank_full_elapsed: metadata_keys += ('mean_complete_elapsed',)
        for key in metadata_keys:
            if metadata.get(key) != record[key]:
                raise ValueError('validation snapshot metadata and record disagree')

    def load_state_dict(self, state, maximum_step):
        if (not isinstance(state, dict) or isinstance(maximum_step, bool)
                or not isinstance(maximum_step, int) or maximum_step < 0):
            raise ValueError('invalid validation selection state')
        history = copy.deepcopy(state.get('validation_model_records'))
        best = copy.deepcopy(state.get('best_validation_record'))
        if not isinstance(history, list):
            raise ValueError('validation model records must be a list')
        chosen = None
        previous_step = -1 if self.allow_zero else 0
        for record in history:
            self._validate_record(record, maximum_step)
            if record['training_interactions'] <= previous_step:
                raise ValueError('validation snapshots are not in increasing step order')
            previous_step = record['training_interactions']
            if chosen is None or self._score(record) > self._score(chosen):
                chosen = record
        if best != chosen:
            raise ValueError('saved best validation model disagrees with committed history')
        # Validate the complete transaction before altering any published alias.
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._publish_best(best)
        self.best, self.records = best, history
        self._manifest()

    def record_validation(self, step, records, agent_config, online_state_dict, run_type, device):
        step = _step(step, self.allow_zero)
        if self.records and step <= self.records[-1]['training_interactions']:
            raise ValueError('validation steps must increase')
        success_count, mean_coverage = validation_score(records, self.task_ids)
        extra = {}
        if self.rank_full_elapsed:
            extra['mean_complete_elapsed'] = (sum(_elapsed(row.get('elapsed')) for row in records)/len(records)
                if success_count == len(self.task_ids) else None)
        identity = self._identity()
        payload = dict(schema='evaluation_model_v1', fingerprint=self.fingerprint,
                       method=self.method, seed=self.seed, agent_config=copy.deepcopy(agent_config),
                       online_state_dict={key:value.detach().cpu().clone() for key,value in online_state_dict.items()},
                       training_interactions=step,
                       metadata=dict(device=str(device), run_type=run_type,
                           validation_task_ids=self.task_ids.copy(), success_count=success_count,
                           mean_coverage=mean_coverage, task_count=len(self.task_ids),
                           selection_rule=self.selection_rule, **extra))
        relative = f'validation_models/step_{step:09d}.pt'
        source = self.run_dir/relative
        checkpoint(source, payload)
        record = dict(**identity, training_interactions=step, success_count=success_count,
                      mean_coverage=mean_coverage, model_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                      snapshot=relative, **extra)
        improved = self.best is None or self._score(record) > self._score(self.best)
        if improved:
            self._publish_best(record)
        self.records.append(record)
        if improved:
            self.best = record
        self._manifest()
        return copy.deepcopy(record)
