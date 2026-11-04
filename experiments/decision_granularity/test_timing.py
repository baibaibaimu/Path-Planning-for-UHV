import pytest


def test_preparation_is_excluded_and_accelerator_completion_is_included():
    from experiments.decision_granularity.timing import Job,measure_pairs
    now=[0];events=[]
    def prepare():now[0]+=100;events.append('prepare')
    def sync():now[0]+=5;events.append('sync')
    def run():now[0]+=20;events.append('run');return 7
    def validate(result):assert result==7;events.append('validate')
    jobs={mode:Job(prepare,run,validate) for mode in ('node','grid')}
    samples=measure_pairs(jobs,repeats=2,warmups=0,synchronize=sync,clock=lambda:now[0])
    assert [r['mode'] for r in samples]==['node','grid','grid','node']
    assert all(r['seconds']==pytest.approx(25e-9) for r in samples)
    assert events[:5]==['prepare','sync','run','sync','validate']


def test_warmups_are_executed_but_not_reported():
    from experiments.decision_granularity.timing import Job,measure_pairs
    calls=[];now=[0]
    def run(mode):calls.append(mode);now[0]+=10
    jobs={mode:Job(lambda:None,lambda m=mode:run(m),lambda result:None) for mode in ('node','grid')}
    samples=measure_pairs(jobs,repeats=2,warmups=3,clock=lambda:now[0])
    assert len(calls)==10 and len(samples)==4
    assert [r['pair'] for r in samples]==[0,0,1,1]
    assert all(r['seconds']==pytest.approx(10e-9) for r in samples)


def test_statistics_use_all_samples_without_outlier_removal():
    from experiments.decision_granularity.timing import summarize_samples
    raw=[dict(pair=0,mode='node',seconds=1.),dict(pair=0,mode='grid',seconds=4.),
         dict(pair=1,mode='grid',seconds=6.),dict(pair=1,mode='node',seconds=3.)]
    result=summarize_samples(raw)
    assert result['node']['mean_seconds']==2.
    assert result['grid']['mean_seconds']==5.
    assert result['speedup_grid_over_node']==2.5
    assert result['reduction_pct']==60.
    assert result['paired_repeats']==2


@pytest.mark.parametrize('repeats,warmups',[(0,1),(True,1),(1,-1),(1,False)])
def test_invalid_repetition_settings_are_rejected(repeats,warmups):
    from experiments.decision_granularity.timing import Job,measure_pairs
    jobs={mode:Job(lambda:None,lambda:None,lambda result:None) for mode in ('node','grid')}
    with pytest.raises(ValueError):measure_pairs(jobs,repeats=repeats,warmups=warmups)


def test_statistics_reject_unpaired_and_nonfinite_samples():
    from experiments.decision_granularity.timing import summarize_samples
    with pytest.raises(ValueError):summarize_samples([dict(pair=0,mode='node',seconds=1.)])
    with pytest.raises(ValueError):summarize_samples([dict(pair=0,mode='node',seconds=1.),dict(pair=0,mode='grid',seconds=float('nan'))])
