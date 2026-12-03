"""Fixed-width, direction-shared input for local whole-beam actions."""

import heapq

import numpy as np


FEATURE_NAMES = (
    "legal", "beam_length", "first_clean_area", "repeat_clean_area",
    "onward_first_clean_area", "backtrack", "turn", "destination_degree",
    "destination_frontier_distance", "edge_visits", "destination_visits",
    "covered_area_fraction", "remaining_step_fraction",
)
FEATURE_COUNT = len(FEATURE_NAMES)
_ACTION_COUNT = 4
_LENGTH_SCALE = 24.
_AREA_SCALE = 24.
_FRONTIER_CAP = 60.
_FRONTIER_WEIGHT = .08
_VISIT_SCALE = 4.


def _static_distances(adjacency):
    """Distances on the fixed graph, without reconstructing any path."""
    distances = np.full((len(adjacency), len(adjacency)), np.inf, dtype=np.float32)
    for start in range(len(adjacency)):
        row = [float("inf")] * len(adjacency)
        row[start] = 0.
        pending = [(0., start)]
        while pending:
            distance, node = heapq.heappop(pending)
            if distance != row[node]:
                continue
            for other, length in adjacency[node]:
                candidate = distance + length
                if candidate < row[other]:
                    row[other] = candidate
                    heapq.heappush(pending, (candidate, other))
        distances[start] = row
    return distances


class BeamFeatures:
    """Describe legal candidates while leaving execution and reward to the environment.

    Call reset after the environment resets, then advance once after every
    environment step. Coverage progress and visits follow actual transitions.
    Counterfactual area values use the cleaning arm's per-edge service union.
    """

    def __init__(self, env, *, onward_enabled=True, remaining_fraction_enabled=False,
                 smooth_distance=False):
        if env.num_actions != _ACTION_COUNT or env.action_mode != "local":
            raise ValueError("BeamFeatures requires the four local beam actions")
        if onward_enabled and remaining_fraction_enabled:
            raise ValueError("Only one feature may occupy observation column five")
        self.env = env
        self.onward_enabled = onward_enabled
        self.remaining_fraction_enabled = remaining_fraction_enabled
        self.smooth_distance = smooth_distance
        graph = env.graph
        self._node_index = {node: i for i, node in enumerate(graph.nodes)}
        self._edge_index = {edge: i for i, edge in enumerate(graph.edges)}
        self._surface_index = {surface: i for i, surface in enumerate(graph.surfaces)}
        self._surface_areas = np.array([surface.area for surface in graph.surfaces.values()])
        self._total_area = float(self._surface_areas.sum())
        self._area_scale = _AREA_SCALE * self._total_area / len(self._surface_areas)
        num_nodes, num_edges = len(graph.nodes), len(graph.edges)

        self._adjacent_edges = np.full((num_nodes, _ACTION_COUNT), -1, dtype=np.int32)
        self._destination = np.full_like(self._adjacent_edges, -1)
        self._arrival = np.full_like(self._adjacent_edges, -1)
        self._endpoints = np.empty((num_edges, 2), dtype=np.int32)
        self._lengths = np.empty(num_edges, dtype=np.float64)
        adjacency = [[] for _ in graph.nodes]
        service_sets = []
        surface_edges = [[] for _ in graph.surfaces]
        for edge_id, edge in graph.edges.items():
            edge_index = self._edge_index[edge_id]
            left, right = self._node_index[edge.u], self._node_index[edge.v]
            self._endpoints[edge_index] = left, right
            self._lengths[edge_index] = edge.length
            left_slot = env.actions.action_for_edge(edge.u, edge_id)
            right_slot = env.actions.action_for_edge(edge.v, edge_id)
            self._adjacent_edges[left, left_slot] = edge_index
            self._adjacent_edges[right, right_slot] = edge_index
            self._destination[left, left_slot] = right
            self._destination[right, right_slot] = left
            self._arrival[left, left_slot] = (left_slot + 2) % _ACTION_COUNT
            self._arrival[right, right_slot] = (right_slot + 2) % _ACTION_COUNT
            adjacency[left].append((right, edge.length))
            adjacency[right].append((left, edge.length))
            targets = {self._surface_index[sid] for sid in env.edge_service_targets[edge_id]}
            service_sets.append(targets)
            for target in targets:
                surface_edges[target].append(edge_index)

        self._surface_edges = [np.array(indices, dtype=np.int32) for indices in surface_edges]
        self._surface_incidence_count = np.array([len(indices) for indices in surface_edges])
        self._edge_total_area = np.array([
            self._surface_areas[sorted(targets)].sum() for targets in service_sets
        ])
        self._edge_target_counts = np.array([len(targets) for targets in service_sets])
        self._node_degrees = (self._adjacent_edges >= 0).sum(axis=1)
        self._shortest = _static_distances(adjacency)
        self._onward = {}
        for node, incident_slots in enumerate(self._adjacent_edges):
            for action in np.flatnonzero(incident_slots >= 0):
                edge = incident_slots[action]
                destination = self._destination[node, action]
                adjacent = self._adjacent_edges[destination]
                self._onward[node, action] = [
                    (other, np.array(sorted(service_sets[edge] & service_sets[other]), dtype=np.int32))
                    for other in adjacent if other >= 0 and other != edge
                ]
        self.reset()

    def reset(self):
        self._served = np.zeros(len(self._surface_index), dtype=bool)
        self._remaining_area = self._edge_total_area.copy()
        self._remaining_count = self._edge_target_counts.copy()
        self._covered_area = 0.
        self._covered_count = 0
        self._edge_visits = np.zeros(len(self._edge_index), dtype=np.int32)
        self._node_visits = np.zeros(len(self._node_index), dtype=np.int32)
        self._node_visits[self._node_index[self.env.state.node]] = 1
        self._distance_cache = None

    def advance(self, info):
        self._edge_visits[self._edge_index[info["edge_id"]]] += 1
        self._node_visits[self._node_index[self.env.state.node]] += 1
        if not info["newly_covered"]:
            return
        surfaces = np.array([self._surface_index[sid] for sid in info["newly_covered"]])
        if self._served[surfaces].any():
            raise ValueError("Coverage event was already applied")
        self._served[surfaces] = True
        areas = self._surface_areas[surfaces]
        self._covered_area += float(areas.sum())
        self._covered_count += len(surfaces)
        changed_edges = np.concatenate([self._surface_edges[surface] for surface in surfaces])
        counts = np.bincount(changed_edges, minlength=len(self._edge_index))
        discarded_areas = np.repeat(areas, self._surface_incidence_count[surfaces])
        self._remaining_count -= counts
        self._remaining_area -= np.bincount(
            changed_edges, weights=discarded_areas, minlength=len(self._edge_index)
        )
        self._remaining_area[self._remaining_count == 0] = 0.
        np.maximum(self._remaining_area, 0., out=self._remaining_area)
        self._distance_cache = None

    def _frontier_distances(self):
        """Return raw distances so the observation and reward can encode them separately."""
        if self._distance_cache is not None:
            return self._distance_cache
        remaining_edges = self._remaining_count > 0
        if remaining_edges.any():
            frontier = np.unique(self._endpoints[remaining_edges])
            distances = self._shortest[:, frontier].min(axis=1)
        elif self._covered_count == len(self._surface_index):
            distances = np.zeros(len(self._node_index), dtype=np.float32)
        else:
            distances = np.full(len(self._node_index), np.inf, dtype=np.float32)
        self._distance_cache = distances
        return distances

    def potential(self):
        if self.env.done:
            return 0.
        node = self._node_index[self.env.state.node]
        distance = float(self._frontier_distances()[node])
        return -_FRONTIER_WEIGHT * min(distance, _FRONTIER_CAP)

    def observation(self):
        result = np.zeros((_ACTION_COUNT, FEATURE_COUNT), dtype=np.float32)
        if self.env.done:
            return result
        state = self.env.state
        node = self._node_index[state.node]
        incident = self._adjacent_edges[node]
        previous = -1 if state.previous_edge is None else self._edge_index[state.previous_edge]
        arrival = -1 if previous < 0 else self._arrival[node, np.flatnonzero(incident == previous)[0]]
        frontier = self._frontier_distances()
        area_fraction = min(1., self._covered_area / self._total_area)
        step_fraction = (self.env.max_steps - self.env.steps) / self.env.max_steps
        remaining = len(self._surface_index) - self._covered_count
        for action in np.flatnonzero(incident >= 0):
            edge = incident[action]
            destination = self._destination[node, action]
            new_area = self._remaining_area[edge]
            repeat_area = self._edge_total_area[edge] - new_area if self.env.config.repeat_clean else 0.
            progress_signal = 0.
            if self.onward_enabled:
                onward = 0.
                for other, overlap in self._onward[node, action]:
                    lost_area = self._surface_areas[overlap[~self._served[overlap]]].sum()
                    onward = max(onward, self._remaining_area[other] - lost_area)
                progress_signal = min(1., onward / self._area_scale)
            elif self.remaining_fraction_enabled:
                new_targets = self._remaining_count[edge]
                # The footprint union is an upper bound. Confirm full
                # completion with the physical transition before using byte 255.
                if new_targets == remaining:
                    candidate = self.env.edge_for_action(action)
                    new_targets = len(self.env.predict_transition(candidate).newly_covered)
                if new_targets == remaining:
                    progress_signal = 1.
                elif new_targets:
                    progress_signal = max(1. / 255, min(254. / 255, new_targets / remaining))
            edge_visits = self._edge_visits[edge]
            node_visits = self._node_visits[destination]
            distance = float(frontier[destination])
            if self.smooth_distance:
                distance_feature = 1. - _FRONTIER_CAP / (distance + _FRONTIER_CAP)
            else:
                distance_feature = min(distance, _FRONTIER_CAP) / _FRONTIER_CAP
            result[action] = (
                1., min(1., self._lengths[edge] / _LENGTH_SCALE),
                min(1., new_area / self._area_scale),
                min(1., max(0., repeat_area) / self._area_scale),
                progress_signal,
                edge == previous, arrival >= 0 and action != arrival,
                self._node_degrees[destination] / _ACTION_COUNT,
                distance_feature,
                edge_visits / (edge_visits + _VISIT_SCALE),
                node_visits / (node_visits + _VISIT_SCALE),
                area_fraction, step_fraction,
            )
        return result
