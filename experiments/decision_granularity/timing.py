"""Paired host-clock timings with preparation and result checks outside the clock."""
from dataclasses import dataclass
from math import isfinite
from statistics import mean,median,stdev
from time import perf_counter_ns
from typing import Callable


@dataclass(frozen=True)
class Job:
    prepare: Callable
    run: Callable
    validate: Callable


def measure_pairs(jobs,repeats=30,warmups=3,synchronize=None,clock=perf_counter_ns):
    if type(repeats) is not int or repeats<1 or type(warmups) is not int or warmups<0:
        raise ValueError('positive repeats and nonnegative warmups required')
    if set(jobs)!={'node','grid'}:raise ValueError('exactly one node and one grid job required')
    sync=synchronize or (lambda:None)
    def execute(mode):
        job=jobs[mode];job.prepare();sync();start=clock()
        result=job.run();sync();seconds=(clock()-start)*1e-9
        job.validate(result)
        if not isfinite(seconds) or seconds<=0:raise ValueError('invalid elapsed time')
        return seconds
    for index in range(warmups):
        for mode in (('node','grid') if index%2==0 else ('grid','node')):execute(mode)
    samples=[]
    for pair in range(repeats):
        for order,mode in enumerate(('node','grid') if pair%2==0 else ('grid','node')):
            samples.append(dict(pair=pair,order=order,mode=mode,seconds=execute(mode)))
    return samples


def summarize_samples(samples):
    pairs={};by_mode={'node':[],'grid':[]}
    for row in samples:
        mode=row['mode'];pair=row['pair'];seconds=row['seconds']
        if mode not in by_mode or type(pair) is not int or pair<0 or not isfinite(seconds) or seconds<=0:
            raise ValueError('invalid timing sample')
        seen=pairs.setdefault(pair,set())
        if mode in seen:raise ValueError('duplicate timing sample')
        seen.add(mode);by_mode[mode].append(seconds)
    if not pairs or any(seen!={'node','grid'} for seen in pairs.values()):
        raise ValueError('each timing pair must contain both modes')
    result=dict(paired_repeats=len(pairs))
    for mode,values in by_mode.items():
        result[mode]=dict(samples=len(values),mean_seconds=mean(values),median_seconds=median(values),
            standard_deviation_seconds=stdev(values) if len(values)>1 else 0.,
            min_seconds=min(values),max_seconds=max(values))
    node=result['node']['mean_seconds'];grid=result['grid']['mean_seconds']
    result.update(speedup_grid_over_node=grid/node,reduction_pct=100*(grid-node)/grid)
    return result
