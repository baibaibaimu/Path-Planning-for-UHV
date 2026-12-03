"""Coverage heuristics sharing the learning environment's physical execution.

``astar_coverage`` uses A* for the next unserved target only. It is not an
optimal full-coverage solver. Search predicts routes; only env.step executes them.
"""
from heapq import heappop, heappush
from itertools import count
from math import hypot
from time import perf_counter

from .physics import transition

BASELINE_METHODS = ("nearest", "time_greedy", "astar_coverage", "dfs")


def _shortest_routes(graph, start):
    """Dijkstra connections by physical edge length, preserving parallel edges."""
    distances, routes = {start: 0.}, {start: ()}
    queue = [(0., start)]
    while queue:
        distance, node = heappop(queue)
        if distance != distances[node]:
            continue
        for other, eid in graph.neighbors(node):
            candidate = distance + graph.edges[eid].length
            if candidate < distances.get(other, float("inf")):
                distances[other] = candidate
                routes[other] = routes[node] + (eid,)
                heappush(queue, (candidate, other))
    return routes


def _greedy_route(env, method):
    paths = _shortest_routes(env.graph, env.state.node)
    choices = []
    service_targets = getattr(env, "edge_service_targets", None)
    for eid, edge in sorted(env.graph.edges.items()):
        targets = edge.surface_ids if service_targets is None else service_targets[eid]
        if not set(targets) - env.state.covered:
            continue
        for endpoint in (edge.u, edge.v):
            if endpoint not in paths:
                continue
            route = paths[endpoint] + (eid,)
            state, elapsed, distance, new_area = env.state, 0., 0., 0.
            for next_eid in route:
                event = env.predict_transition(next_eid, state)
                state = event.state
                elapsed += event.elapsed
                distance += event.distance
                new_area += event.new_area
            # Zero-area target identities still require service, even though they
            # contribute no area. Their finite candidate cost must remain usable.
            score = distance if method == "nearest" else elapsed / max(new_area, 1e-12)
            choices.append((score, elapsed, route))
    return min(choices)[2] if choices else ()


def _astar_next_target(env):
    """Shortest-length connection ending in service of any remaining target.

    The Euclidean lower bound is scaled by the smallest length/chord ratio, so
    arbitrary simulated coordinates cannot make it overestimate edge lengths.
    A virtual goal is reached only after actually traversing a service edge.
    """
    graph, covered = env.graph, env.state.covered
    service_targets = getattr(env, "edge_service_targets", None)
    targets = {eid for eid, edge in graph.edges.items()
               if set(edge.surface_ids if service_targets is None else service_targets[eid])-covered}
    if not targets:
        return ()
    endpoints = {node for eid in targets for node in (graph.edges[eid].u, graph.edges[eid].v)}
    ratios = []
    for edge in graph.edges.values():
        a, b = graph.nodes[edge.u], graph.nodes[edge.v]
        chord = hypot(a[0]-b[0], a[1]-b[1])
        if chord:
            ratios.append(edge.length/chord)
    scale = min(ratios, default=0.)

    def heuristic(node):
        p = graph.nodes[node]
        return scale * min(hypot(p[0]-graph.nodes[t][0], p[1]-graph.nodes[t][1]) for t in endpoints)

    sequence = count()
    start = env.state.node
    queue = [(heuristic(start), 0., next(sequence), start, (), False)]
    distances = {start: 0.}
    while queue:
        _, distance, _, node, route, goal = heappop(queue)
        if goal:
            return route
        if distance != distances[node]:
            continue
        for other, eid in graph.neighbors(node):
            candidate = distance + graph.edges[eid].length
            path = route + (eid,)
            if eid in targets:
                heappush(queue, (candidate, candidate, next(sequence), other, path, True))
            if candidate < distances.get(other, float("inf")):
                distances[other] = candidate
                heappush(queue, (candidate+heuristic(other), candidate, next(sequence), other, path, False))
    return ()


def _dfs_edges(graph, start):
    """Deterministic edge DFS with explicit return traversals, including cycles."""
    seen = set()
    stack = [(start, None)]
    while stack:
        node, incoming = stack[-1]
        available = [(other, eid) for other, eid in graph.neighbors(node) if eid not in seen]
        if available:
            other, eid = available[0]
            seen.add(eid)
            yield eid
            stack.append((other, eid))
        else:
            stack.pop()
            if stack and incoming is not None:
                yield incoming


def run_baseline(env, method):
    """Reset and execute one complete attempt, retaining cap/unreachable failures.

    Route IDs and all physical totals come from the environment summary. No
    stationary cleanup, implicit initial service, or post-cap completion occurs.
    """
    if method not in BASELINE_METHODS:
        raise ValueError(f"unknown baseline method: {method}")
    started = perf_counter()
    env.reset()
    planning_seconds = 0.
    capped = False
    reason = None
    dfs = _dfs_edges(env.graph, env.state.node) if method == "dfs" else None
    while not env.summary()["success"]:
        if env.summary()["steps"] >= getattr(env, "max_steps", 600):
            capped, reason = True, "step_cap"
            break
        planning_started = perf_counter()
        if dfs is not None:
            eid = next(dfs, None)
            route = (eid,) if eid is not None else ()
        else:
            route = _astar_next_target(env) if method == "astar_coverage" else _greedy_route(env, method)
        planning_seconds += perf_counter() - planning_started
        if not route:
            reason = "no_reachable_unserved_target"
            break
        stopped = False
        for eid in route:
            action = env.action_for_edge(eid)
            if not bool(env.action_mask()[action]):
                reason, stopped = "no_legal_route", True
                break
            _, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                capped = bool(truncated)
                reason = "step_cap" if truncated else None
                stopped = True
                break
        if stopped:
            break
    result = dict(env.summary())
    result.update(method=method, planning_seconds=planning_seconds,
                  wall_seconds=perf_counter()-started, truncated=capped,
                  failure_reason=None if result["success"] else reason)
    return result
