"""Bounded connected route optimization for the two arm coverage tasks."""
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import argparse
import json
import math
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / 'solver_deps'))
import highspy as hs

TASK_IDS = ('uniform_r0_c49', 'weighted_r0_c49')


@dataclass(frozen=True)
class Arc:
    tail: int
    head: int
    edge: str | None
    targets: tuple[str, ...]
    time: tuple[float, float]


def build_arcs(envs):
    from valve_rl.physics import CoverageState

    graph = envs[0].graph
    if any(edge.u == edge.v for edge in graph.edges.values()):
        raise ValueError('The oriented-state model requires two distinct endpoints for each edge')
    start = envs[0].state.node
    arrivals = [(node, origin, eid)
                for eid, edge in sorted(graph.edges.items())
                for node, origin in ((edge.v, edge.u), (edge.u, edge.v))]
    states = [(start, None, None)] + arrivals
    indices = {state: i for i, state in enumerate(states)}
    sink = len(states)
    arcs = []
    for i, (node, origin, previous_edge) in enumerate(states):
        state = CoverageState(node, frozenset(), origin, previous_edge)
        for other, eid in graph.neighbors(node):
            events = [env.predict_transition(eid, state) for env in envs]
            targets = events[0].newly_covered
            if targets != events[1].newly_covered:
                raise ValueError('Area templates disagree on target identities')
            arcs.append(Arc(i, indices[other, node, eid], eid, targets,
                            tuple(event.elapsed for event in events)))
        if i != 0:
            arcs.append(Arc(i, sink, None, (), (0., 0.)))
    return arcs, sink


def route_to_arcs(arcs, route):
    lookup = {(arc.tail, arc.edge): i for i, arc in enumerate(arcs)}
    position = 0
    result = []
    for eid in [*route, None]:
        index = lookup[position, eid]
        result.append(index)
        position = arcs[index].head
    return result


def extract_route(arcs, sink, values):
    outgoing = defaultdict(list)
    for i, value in enumerate(values):
        count = round(value)
        if count < 0 or abs(value - count) > 1e-5:
            raise ValueError('The route variables are not integral')
        outgoing[arcs[i].tail].extend([i] * count)
    stack = [(0, None)]
    trail = []
    while stack:
        state, incoming = stack[-1]
        if outgoing[state]:
            i = outgoing[state].pop()
            stack.append((arcs[i].head, i))
        else:
            stack.pop()
            if incoming is not None:
                trail.append(incoming)
    if any(outgoing.values()):
        raise ValueError('Disconnected support in solver output')
    trail.reverse()
    state = 0
    for i in trail:
        if arcs[i].tail != state:
            raise ValueError('Invalid orientation in reconstructed route')
        state = arcs[i].head
    if state != sink or arcs[trail[-1]].edge is not None:
        raise ValueError('Reconstructed route does not reach its terminal state')
    return [arcs[i].edge for i in trail[:-1]]


def solve(arcs, sink, targets, seed_route, limit, budget):
    n = len(arcs)
    real = [i for i, arc in enumerate(arcs) if arc.edge is not None]
    y = {i: n + j for j, i in enumerate(real)}
    outgoing = defaultdict(list)
    incoming = defaultdict(list)
    service = defaultdict(set)
    for i, arc in enumerate(arcs):
        outgoing[arc.tail].append(i)
        incoming[arc.head].append(i)
        for target in arc.targets:
            service[target].add(i)
    if set(service) != set(targets):
        raise ValueError('At least one target is absent from the transition graph')

    highs = hs.Highs()
    highs.setOptionValue('threads', 2)
    highs.setOptionValue('random_seed', 101)
    highs.setOptionValue('time_limit', float(limit))
    highs.setOptionValue('mip_rel_gap', 0.0)
    # A route of at most budget moves carries one unit of flow for every
    # remaining action. Each occupied arrival consumes one unit per exit.
    total = n + len(real)
    cost = np.array([sum(arc.time)/2 for arc in arcs] + [0.] * len(real))
    highs.addCols(total, cost, np.zeros(total), np.full(total, budget),
                  0, np.zeros(total + 1, dtype=np.int32), [], [])
    highs.changeColsIntegrality(n, np.arange(n, dtype=np.int32), np.ones(n, dtype=np.uint8))
    lowers, uppers, starts, cols, coeffs = [], [], [0], [], []

    def add(row, lower, upper):
        lowers.append(lower)
        uppers.append(upper)
        for column, coefficient in sorted(row.items()):
            cols.append(column)
            coeffs.append(coefficient)
        starts.append(len(cols))

    inf = hs.kHighsInf
    for node in range(sink+1):
        balance = dict.fromkeys(outgoing[node], 1.)
        balance.update(dict.fromkeys(incoming[node], -1.))
        demand = 1 if node == 0 else -1 if node == sink else 0
        add(balance, demand, demand)
    for node in range(1, sink):
        row = {i: -1. for i in outgoing[node]}
        row.update({y[i]: -1. for i in outgoing[node] if i in y})
        row.update({y[i]: 1. for i in incoming[node] if i in y})
        add(row, 0., 0.)
    for i in real:
        add({y[i]: 1., i: -float(budget)}, -inf, 0.)
    # A smaller service set implies any superset, so only keep minimal rows.
    minimal = []
    for row in sorted({frozenset(group) for group in service.values()}, key=lambda s:(len(s), tuple(sorted(s)))):
        if any(previous <= row for previous in minimal):
            continue
        minimal.append(row)
        add(dict.fromkeys(row, 1.), 1., inf)
    add(dict.fromkeys(real, 1.), 1., float(budget))
    status = highs.addRows(len(lowers), lowers, uppers, len(cols), starts, cols, coeffs)
    if status != hs.HighsStatus.kOk:
        raise RuntimeError(f'HiGHS row import failed: {status}')
    path = route_to_arcs(arcs, seed_route)
    solution = np.zeros(total)
    for index, i in enumerate(path):
        solution[i] += 1
        if i in y:
            solution[y[i]] += len(seed_route) - index
    for row, lower, upper, next_row in zip(starts, lowers, uppers, starts[1:]):
        value = sum(solution[cols[k]]*coeffs[k] for k in range(row,next_row))
        if not lower - 1e-6 <= value <= upper + 1e-6:
            raise ValueError('Provided initial route is inconsistent with the connected model')
    highs.setSolution(total, np.arange(total, dtype=np.int32), solution)
    highs.run()
    info = highs.getInfo()
    answer = highs.getSolution()
    if not answer.value_valid:
        return seed_route, {'status': str(highs.getModelStatus()), 'incumbent_available': False}
    route = extract_route(arcs, sink, answer.col_value[:n])
    return route, {'status': str(highs.getModelStatus()), 'incumbent_available': True,
                   'objective': info.objective_function_value, 'lower_bound': info.mip_dual_bound,
                   'relative_gap': info.mip_gap, 'search_nodes': info.mip_node_count,
                   'transitions': n, 'minimal_coverage_constraints': len(minimal),
                   'initial_mean_time': float(solution @ cost), 'solver_version': highs.version()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--seconds', type=int, default=90)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed-report', type=Path, action='append', default=[])
    parser.add_argument('--areas', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.root))
    from valve_rl.config import load_config
    from valve_rl.runner import make_tasks, make_env
    from valve_rl.trajectory_refinement import execute_route

    config = load_config(args.root / 'configs/arm2.yaml')
    config['area_path'] = args.areas.resolve()
    if config['execution'].get('lateral_clean_radius') != 2 or not config['execution']['repeat_clean']:
        raise ValueError('Expected radius 2 with repeat cleaning enabled')
    tasks = make_tasks(config)
    envs = [make_env(config, tasks[tid]) for tid in TASK_IDS]
    arcs, sink = build_arcs(envs)
    archive = args.root / 'outputs/arm2/evaluations.jsonl'
    candidates = [row['route'] for row in map(json.loads, archive.read_text(encoding='utf-8').splitlines())
                  if row['task_id'] in TASK_IDS and row['success']]
    for path in args.seed_report:
        report = json.loads(path.read_text(encoding='utf-8'))
        candidates.extend(row['route'] for row in report['routes'].values())
    scored = []
    for candidate in {tuple(path) for path in candidates}:
        rows = [execute_route(config, tasks[tid], candidate) for tid in TASK_IDS]
        if not all(row['success'] for row in rows):
            continue
        verified = rows[0]['route']
        assert rows[1]['route'] == verified
        objective = sum(row['elapsed'] for row in rows)/2
        fast = sum(sum(arcs[i].time)/2 for i in route_to_arcs(arcs, verified))
        if not math.isclose(fast, objective, abs_tol=1e-7):
            raise ValueError('Precomputed objective failed physical cross-check')
        scored.append((objective, len(verified), verified))
    seed = min(scored)[2]
    started = time.perf_counter()
    route, report = solve(arcs, sink, envs[0].graph.surfaces, seed, args.seconds,
                          config['environment']['max_steps'])
    outputs = {tid: execute_route(config, tasks[tid], route) for tid in TASK_IDS}
    if not all(row['success'] for row in outputs.values()):
        raise ValueError('Solver route failed full simulator replay')
    objective = sum(row['elapsed'] for row in outputs.values())/2
    if report['incumbent_available'] and objective > report['objective'] + 1e-7:
        raise ValueError('Solver underestimated replay cost')
    if report['status'] == str(hs.HighsModelStatus.kOptimal):
        if not math.isclose(objective, report['objective'], rel_tol=0., abs_tol=1e-7):
            raise ValueError('Certified objective differs from the physical replay')
    report.update(mean_time=objective, search_wall_seconds=time.perf_counter()-started,
                  routes=outputs, requested_solver_seconds=args.seconds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({key:value for key,value in report.items() if key != 'routes'}), flush=True)


if __name__ == '__main__':
    main()
