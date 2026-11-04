"""Explicit edge actions with either local compass slots or global edge IDs.

Local row/column directions are north, east, south, west in slots 0, 1, 2, 3.
Choosing one slot executes its entire graph edge. No intermediate decision or
search is introduced here. General multigraphs can use global edge slots.
"""
from __future__ import annotations

import numpy as np

from .physics import BeamGraph


class NodeActions:
    def __init__(self, graph: BeamGraph, mode="local"):
        if mode not in ("local", "global"):
            raise ValueError("action mode must be local or global")
        self.graph, self.mode = graph, mode
        self.edge_ids = tuple(sorted(graph.edges))
        self.size = 4 if mode == "local" else len(self.edge_ids)
        self._by_node = {node: {} for node in graph.nodes}
        self._by_edge = {node: {} for node in graph.nodes}
        for global_slot, edge_id in enumerate(self.edge_ids):
            edge = graph.edges[edge_id]
            if mode == "local" and edge.u == edge.v:
                raise ValueError(f"local actions cannot represent self-loop {edge_id}")
            endpoints = (edge.u, edge.v) if edge.u != edge.v else (edge.u,)
            for node in endpoints:
                action = global_slot if mode == "global" else self._departure_direction(edge, node)
                if action in self._by_node[node]:
                    other = self._by_node[node][action]
                    raise ValueError(f"local direction conflict at {node}: edges {other} and {edge_id} use slot {action}")
                self._by_node[node][action] = edge_id
                self._by_edge[node][edge_id] = action
        self._masks = {}
        for node, choices in self._by_node.items():
            mask = np.zeros(self.size, dtype=bool)
            for action in choices:
                mask[action] = True
            self._masks[node] = mask

    def _departure_direction(self, edge, node):
        points = edge.polyline or (self.graph.nodes[edge.u], self.graph.nodes[edge.v])
        if node != edge.u:
            points = tuple(reversed(points))
        for before, after in zip(points, points[1:]):
            dr, dc = after[0] - before[0], after[1] - before[1]
            if dr == 0 and dc == 0:
                continue
            if dr != 0 and dc != 0:
                raise ValueError(f"local actions cannot represent diagonal departure on {edge.edge_id} from {node}")
            if dr != 0:
                return 0 if dr < 0 else 2
            return 1 if dc > 0 else 3
        raise ValueError(f"local actions cannot represent zero departure direction on {edge.edge_id} from {node}")

    def _validate_node(self, node):
        if not isinstance(node, str) or node not in self._by_node:
            raise ValueError(f"unknown graph node: {node}")

    def mask(self, node) -> np.ndarray:
        self._validate_node(node)
        return self._masks[node].copy()

    def edge_for_action(self, node, action) -> str:
        self._validate_node(node)
        if isinstance(action, (bool, np.bool_)) or not isinstance(action, (int, np.integer)) or not 0 <= action < self.size:
            raise ValueError("action must be an integer inside the declared action slots")
        if int(action) not in self._by_node[node]:
            raise ValueError(f"action {action} is not legal at node {node}")
        return self._by_node[node][int(action)]

    def action_for_edge(self, node, edge_id) -> int:
        self._validate_node(node)
        if not isinstance(edge_id, str) or edge_id not in self.graph.edges:
            raise ValueError(f"unknown graph edge: {edge_id}")
        if edge_id not in self._by_edge[node]:
            raise ValueError(f"edge {edge_id} is not incident to node {node}")
        return self._by_edge[node][edge_id]
