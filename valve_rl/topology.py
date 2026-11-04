"""Lossless four-neighbor compression of 0-free/1-blocked grid geometry.

Each free cell is a unit-area simulated target. This proxy is not a reconstruction
of real 3D steel surfaces. Generic BeamGraph connectivity is always explicit.
"""
from collections import deque
from typing import Iterable

import numpy as np

from .physics import BeamEdge, BeamGraph, Surface


def _node_id(position: tuple[int, int]) -> str:
    return f"n:{position[0]}:{position[1]}"


def _surface_id(position: tuple[int, int]) -> str:
    return f"cell:{position[0]}:{position[1]}"


def _adjacency(grid: np.ndarray):
    array = np.asarray(grid)
    if array.ndim != 2 or not np.isin(array, (0, 1)).all():
        raise ValueError("grid must be a 2D 0-free/1-blocked array")
    free = {tuple(map(int, cell)) for cell in np.argwhere(array == 0)}
    adjacency = {p: sorted((p[0] + dr, p[1] + dc) for dr, dc in ((-1, 0), (0, -1), (0, 1), (1, 0))
                           if (p[0] + dr, p[1] + dc) in free) for p in sorted(free)}
    return adjacency


def _pair(a, b):
    return tuple(sorted((a, b)))


def _graph_from_paths(adjacency, node_positions, paths) -> BeamGraph:
    nodes = {_node_id(p): p for p in sorted(node_positions)}
    surfaces = {_surface_id(p): Surface(_surface_id(p), 1.) for p in sorted(adjacency)}
    edges = {}
    for index, path in enumerate(paths):
        edge_id = f"e:{index:06d}"
        edges[edge_id] = BeamEdge(edge_id, _node_id(path[0]), _node_id(path[-1]),
                                  float(len(path) - 1), tuple(_surface_id(p) for p in path), tuple(path))
    return BeamGraph(nodes, edges, surfaces)


def grid_graph(grid: np.ndarray) -> BeamGraph:
    """Return the uncompressed explicit graph with every free cell as a node."""
    adjacency = _adjacency(grid)
    paths = [(a, b) for a in adjacency for b in adjacency[a] if a < b]
    return _graph_from_paths(adjacency, adjacency.keys(), paths)


def compress_grid(grid: np.ndarray, forced_nodes: Iterable[tuple[int, int]] = ()) -> BeamGraph:
    """Retain endpoints, junctions, corners, isolates, and user-forced cells.

    Chains retain every traversed cell. Edge IDs are independent of endpoint pairs,
    so multiple chains between the same anchors are never silently overwritten.
    Closed components get anchors even if their geometry has no detected corner.
    """
    adjacency = _adjacency(grid)
    forced = set()
    for point in forced_nodes:
        if len(point) != 2 or any(not isinstance(x, (int, np.integer)) for x in point):
            raise ValueError("forced nodes must be integer (row, col) cells")
        point = tuple(map(int, point))
        if point not in adjacency:
            raise ValueError("forced node must be a free grid cell")
        forced.add(point)
    anchors = set(forced)
    for point, neighbors in adjacency.items():
        if len(neighbors) != 2:
            anchors.add(point)
        else:
            a, b = neighbors
            if a[0] + b[0] != 2 * point[0] or a[1] + b[1] != 2 * point[1]:
                anchors.add(point)
    # The four-neighbor embedded geometry normally supplies at least four corner
    # anchors per cycle. Explicit fallback also protects a general closed chain.
    unseen = set(adjacency)
    while unseen:
        seed = min(unseen)
        component = {seed}
        queue = deque([seed])
        unseen.remove(seed)
        while queue:
            point = queue.popleft()
            for other in adjacency[point]:
                if other in unseen:
                    unseen.remove(other)
                    component.add(other)
                    queue.append(other)
        if not component & anchors:
            ordered = sorted(component)
            anchors.add(ordered[0])
            if len(ordered) > 1:
                anchors.add(ordered[len(ordered) // 2])
    visited = set()
    paths = []
    for anchor in sorted(anchors):
        for other in adjacency[anchor]:
            if _pair(anchor, other) in visited:
                continue
            path = [anchor, other]
            visited.add(_pair(anchor, other))
            previous, current = anchor, other
            while current not in anchors:
                following = next(p for p in adjacency[current] if p != previous)
                visited.add(_pair(current, following))
                path.append(following)
                previous, current = current, following
            paths.append(tuple(path))
    return _graph_from_paths(adjacency, anchors, paths)
