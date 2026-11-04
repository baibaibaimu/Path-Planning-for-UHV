import json
import pytest


def report_input(root,rows,seeds=(101,202),methods=('full',)):
    protocol=dict(primary_task_ids=['a','b'],task_ids=['a','b','extension'],
                  seeds=list(seeds),expected_methods=list(methods),run_type='smoke')
    (root/'protocol.json').write_text(json.dumps(protocol),encoding='utf-8')
    (root/'evaluations.jsonl').write_text('\n'.join(json.dumps(r) for r in rows)+'\n',encoding='utf-8')


def record(seed,task,coverage,method='full',success=False):
    return dict(method=method,seed=seed,task_id=task,coverage=coverage,
                elapsed=30.,steps=600,success=success,split='test')


def test_planned_full_and_baseline_successes_form_common_set(tmp_path):
    from valve_rl.analysis import analyze_results
    methods=['full','nearest','time_greedy','astar_coverage','dfs']
    (tmp_path/'protocol.json').write_text(json.dumps(dict(expected_methods=methods,seeds=[101],task_ids=['a','b'],primary_task_ids=['a'],run_type='smoke')),encoding='utf-8')
    rows=[dict(method=m,seed=101 if m=='full' else None,task_id=t,success=True,coverage=1.,elapsed=20.) for m in methods for t in ['a','b']]
    (tmp_path/'evaluations.jsonl').write_text('\n'.join(json.dumps(r) for r in rows)+'\n',encoding='utf-8')
    result=analyze_results(tmp_path)
    assert result['complete'] and result['common_task_count']==2


def test_primary_report_separates_fixed_start_from_expansion(tmp_path):
    from valve_rl.diagnostics import primary_task_report
    (tmp_path/'protocol.json').write_text(json.dumps(dict(primary_task_ids=['seen1','seen2'])),encoding='utf-8')
    rows=[dict(method='full',seed=101,task_id=task,success=False,coverage=c,elapsed=30.,steps=600) for task,c in [('seen1',.9),('seen2',.8),('other',.1)]]
    (tmp_path/'evaluations.jsonl').write_text('\n'.join(json.dumps(r) for r in rows)+'\n',encoding='utf-8')
    result=primary_task_report(tmp_path)
    assert len(result['primary_rows'])==2 and len(result['extension_rows'])==1
    assert abs(result['summary'][0]['mean_coverage_pct']-85)<1e-10


def test_missing_task_uses_equal_seed_means_and_is_not_complete(tmp_path):
    from valve_rl.diagnostics import primary_task_report
    report_input(tmp_path,[record(101,'a',.9),record(101,'b',.9),record(202,'a',.1)])
    result=primary_task_report(tmp_path)
    assert result['summary'][0]['mean_coverage_pct'] == pytest.approx(50)
    assert result['run_type']=='smoke' and not result['complete']
    assert any(r['seed']==202 and r['missing_tasks']==['b'] for r in result['missing'])
    assert len(result['per_seed_summary'])==2


def test_entire_missing_seed_is_preserved_as_missing_not_zero_filled(tmp_path):
    from valve_rl.diagnostics import primary_task_report
    report_input(tmp_path,[record(101,'a',.8),record(101,'b',.6)])
    result=primary_task_report(tmp_path)
    assert not result['complete']
    missing=next(r for r in result['per_seed_summary'] if r['seed']==202)
    assert missing['evaluations']==0 and missing['mean_coverage_pct'] is None
    assert missing['missing_tasks']==['a','b']
    assert result['summary'][0]['mean_coverage_pct']==pytest.approx(70)


def test_identical_group_reuse_is_deduplicated_without_inflating_counts(tmp_path):
    from valve_rl.diagnostics import primary_task_report
    rows=[record(101,'a',.8),record(101,'b',.6)]
    rows.append(dict(rows[0],group='shared'))
    report_input(tmp_path,rows,seeds=(101,))
    result=primary_task_report(tmp_path)
    assert result['complete'] and result['duplicate_count']==1
    assert len(result['primary_rows'])==2 and result['summary'][0]['evaluations']==2


def test_conflicting_identity_is_excluded_and_reported_as_missing(tmp_path):
    from valve_rl.diagnostics import primary_task_report
    rows=[record(101,'a',.8),record(101,'b',.6),record(101,'a',.1)]
    report_input(tmp_path,rows,seeds=(101,))
    result=primary_task_report(tmp_path)
    assert not result['complete'] and result['conflicting_records']
    assert [r['task_id'] for r in result['primary_rows']]==['b']
    assert result['missing'][0]['missing_tasks']==['a']


def test_unplanned_seed_method_task_and_non_test_records_do_not_join_summary(tmp_path):
    from valve_rl.diagnostics import primary_task_report
    rows=[record(101,'a',.8),record(101,'b',.6),record(999,'a',0),
          record(101,'a',0,method='no_per'),record(101,'unknown',0),
          dict(record(101,'a',0),split='validation'),record(101,'extension',.1)]
    report_input(tmp_path,rows,seeds=(101,))
    result=primary_task_report(tmp_path)
    assert result['summary'][0]['mean_coverage_pct']==pytest.approx(70)
    assert len(result['primary_rows'])==2 and len(result['extension_rows'])==1
    assert result['unexpected_records'] and not result['complete']


def test_baseline_has_one_seedless_observation_per_primary_task(tmp_path):
    from valve_rl.diagnostics import primary_task_report
    rows=[record(None,'a',1,method='nearest',success=True),
          record(None,'b',1,method='nearest',success=True)]
    report_input(tmp_path,rows,methods=('nearest',))
    result=primary_task_report(tmp_path)
    assert result['complete'] and len(result['per_seed_summary'])==1
    assert result['per_seed_summary'][0]['seed'] is None
    assert result['summary'][0]['evaluations']==result['summary'][0]['successes']==2
