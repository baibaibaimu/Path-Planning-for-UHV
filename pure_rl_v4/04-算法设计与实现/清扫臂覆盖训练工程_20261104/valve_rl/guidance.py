"""Scalar frontier-distance potentials; no action or route planning interface.

For gamma=1, the shaping increment is Phi(next)-Phi(current). Terminal Phi is
zero. An episode starting adjacent to an unserved target therefore has zero net
shaping, as does any closed state loop. This module does not select actions.
"""
from collections import OrderedDict
import heapq
from math import isfinite

from .physics import BeamGraph, CoverageState


class FrontierPotential:
    """Distance to either endpoint of an edge that may serve an uncovered surface.

    Distances use actual edge lengths on the explicit undirected graph. A
    bounded LRU cache is shared across states with the same covered surface IDs;
    it is derived data and need not be included in a training checkpoint.
    Graph topology and surface identities must remain fixed for this instance.
    """

    def __init__(self, graph: BeamGraph, weight: float = .15, distance_cap: float = 10.,
                 *, service_targets=None):
        if not isfinite(weight) or weight < 0:
            raise ValueError("weight must be finite and nonnegative")
        if not isfinite(distance_cap) or distance_cap <= 0:
            raise ValueError("distance_cap must be finite and positive")
        self.graph = graph
        self.weight = float(weight)
        self.distance_cap = float(distance_cap)
        self._targets = frozenset(graph.surfaces)
        self._service_targets = {
            eid: frozenset(edge.surface_ids if service_targets is None else service_targets[eid])
            for eid, edge in graph.edges.items()}
        self._adjacency = {node: [] for node in graph.nodes}
        for edge in graph.edges.values():
            self._adjacency[edge.u].append((edge.v, float(edge.length)))
            self._adjacency[edge.v].append((edge.u, float(edge.length)))
        self._cache_limit = 1024
        self._distance_cache: OrderedDict[frozenset[str], dict[str, float]] = OrderedDict()

    def _compute_distances(self, covered: frozenset[str]) -> dict[str, float]:
        if self._targets <= covered:
            return dict.fromkeys(self.graph.nodes, 0.)
        frontier = {node for eid, edge in self.graph.edges.items()
                    if self._service_targets[eid] - covered
                    for node in (edge.u, edge.v)}
        distances = dict.fromkeys(self.graph.nodes, self.distance_cap)
        queue = [(0., node) for node in frontier]
        heapq.heapify(queue)
        for node in frontier:
            distances[node] = 0.
        while queue:
            distance, node = heapq.heappop(queue)
            if distance != distances[node]:
                continue
            for other, length in self._adjacency[node]:
                candidate = distance + length
                if candidate < distances[other]:
                    distances[other] = candidate
                    heapq.heappush(queue, (candidate, other))
        return distances

    def distance(self, state: CoverageState) -> float:
        """Return the capped shortest distance, or cap if no frontier is reachable."""
        if state.node not in self.graph.nodes:
            raise ValueError("state is at an unknown node")
        covered = frozenset(state.covered)
        if not covered <= self._targets:
            raise ValueError("coverage contains an unknown surface")
        if covered not in self._distance_cache:
            self._distance_cache[covered] = self._compute_distances(covered)
            if len(self._distance_cache) > self._cache_limit:
                self._distance_cache.popitem(last=False)
        self._distance_cache.move_to_end(covered)
        return self._distance_cache[covered][state.node]

    def potential(self, state: CoverageState, terminal: bool = False) -> float:
        """Return -weight*distance, with exact zero at successful or failed termination."""
        return 0. if terminal else -self.weight * self.distance(state)
