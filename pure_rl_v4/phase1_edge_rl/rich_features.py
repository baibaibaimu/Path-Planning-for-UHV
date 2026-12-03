"""Topology-agnostic, float32 candidate-edge features with exact post-action lookahead."""
from __future__ import annotations

import heapq

import numpy as np


FEATURE_NAMES = (
    "legal",
    "exact_elapsed",
    "exact_new_area",
    "exact_repeat_area",
    "efficiency",
    "has_new_coverage",
    "clears_all_remaining",
    "beam_length",
    "backtrack",
    "turn",
    "dest_degree",
    "post_min_frontier_dist",
    "post_mean_frontier_dist",
    "post_max_frontier_dist",
    "voronoi_area_frac",
    "voronoi_is_small_pocket",
    "local_remaining_r10",
    "local_remaining_r20",
    "dest_unserved_incident_frac",
    "edge_visits",
    "dest_visits",
    "covered_area_fraction",
    "remaining_step_fraction",
    "repeat_ratio",
    "is_bridge",
    "post_bridge_rem_frac",
    "nearest_frontier_progress",
)
FEATURE_COUNT = len(FEATURE_NAMES)
_ACTION_COUNT = 4
_LENGTH_SCALE = 12.0
_ELAPSED_SCALE = 15.0
_AREA_CELLS_SCALE = 12.0
_FRONTIER_SCALE = 20.0
_VISIT_SCALE = 4.0
_PBRS_CAP = 60.0


def _static_distances(adjacency: list[list[tuple[int, float]]]) -> np.ndarray:
    """All-pairs shortest-path distances on the compressed graph."""
    n = len(adjacency)
    distances = np.full((n, n), np.inf, dtype=np.float32)
    for start in range(n):
        row = [float("inf")] * n
        row[start] = 0.0
        pending = [(0.0, start)]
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


class RichBeamFeatures:
    """Compute exact, topology-agnostic float32 candidate features for local edge actions."""

    def __init__(self, env, *, phi_weight: float = 0.02, pbrs_cap: float = _PBRS_CAP):
        if env.num_actions != _ACTION_COUNT or env.action_mode != "local":
            raise ValueError("RichBeamFeatures requires the four local beam actions")
        self.env = env
        self.phi_weight = float(phi_weight)
        self.pbrs_cap = float(pbrs_cap)
        graph = env.graph
        self._node_index = {node: i for i, node in enumerate(graph.nodes)}
        self._edge_index = {edge: i for i, edge in enumerate(graph.edges)}
        self._surface_index = {surface: i for i, surface in enumerate(graph.surfaces)}
        self._surface_areas = np.array(
            [surface.area for surface in graph.surfaces.values()], dtype=np.float32
        )
        self._num_surfaces = len(self._surface_index)
        self._total_area = float(self._surface_areas.sum())
        self._mean_cell_area = self._total_area / max(1, self._num_surfaces)
        self._area_norm = _AREA_CELLS_SCALE * self._mean_cell_area

        num_nodes, num_edges = len(graph.nodes), len(graph.edges)
        self._adjacent_edges = np.full((num_nodes, _ACTION_COUNT), -1, dtype=np.int32)
        self._destination = np.full_like(self._adjacent_edges, -1)
        self._lengths = np.empty(num_edges, dtype=np.float32)
        self._edge_ids_by_index = [""] * num_edges
        self._edge_serves_surface = np.zeros((num_edges, self._num_surfaces), dtype=bool)
        adjacency: list[list[tuple[int, float]]] = [[] for _ in range(num_nodes)]
        surface_endpoint_nodes: list[set[int]] = [set() for _ in range(self._num_surfaces)]

        for edge_id, edge in graph.edges.items():
            e_idx = self._edge_index[edge_id]
            self._edge_ids_by_index[e_idx] = edge_id
            u_idx = self._node_index[edge.u]
            v_idx = self._node_index[edge.v]
            self._lengths[e_idx] = float(edge.length)
            u_slot = env.actions.action_for_edge(edge.u, edge_id)
            v_slot = env.actions.action_for_edge(edge.v, edge_id)
            self._adjacent_edges[u_idx, u_slot] = e_idx
            self._adjacent_edges[v_idx, v_slot] = e_idx
            self._destination[u_idx, u_slot] = v_idx
            self._destination[v_idx, v_slot] = u_idx
            adjacency[u_idx].append((v_idx, float(edge.length)))
            adjacency[v_idx].append((u_idx, float(edge.length)))
            for sid in env.edge_service_targets[edge_id]:
                s_idx = self._surface_index[sid]
                self._edge_serves_surface[e_idx, s_idx] = True
                surface_endpoint_nodes[s_idx].add(u_idx)
                surface_endpoint_nodes[s_idx].add(v_idx)

        self._node_degrees = (self._adjacent_edges >= 0).sum(axis=1).astype(np.float32)
        self._shortest = _static_distances(adjacency)
        finite_dists = self._shortest[np.isfinite(self._shortest)]
        self._diameter = float(max(1.0, finite_dists.max() if finite_dists.size else 1.0))

        # Tarjan bridge detection on undirected compressed graph
        self._is_bridge = np.zeros(num_edges, dtype=np.float32)
        adj_edges: list[list[tuple[int, int]]] = [[] for _ in range(num_nodes)]
        for e_idx, edge in enumerate(graph.edges.values()):
            u_idx = self._node_index[edge.u]
            v_idx = self._node_index[edge.v]
            if u_idx != v_idx:
                adj_edges[u_idx].append((v_idx, e_idx))
                adj_edges[v_idx].append((u_idx, e_idx))
        tin = [-1] * num_nodes
        low = [-1] * num_nodes
        timer = [0]

        def dfs_bridge(u: int, pe: int) -> None:
            tin[u] = low[u] = timer[0]
            timer[0] += 1
            for v, e_idx in adj_edges[u]:
                if e_idx == pe:
                    continue
                if tin[v] != -1:
                    low[u] = min(low[u], tin[v])
                else:
                    dfs_bridge(v, e_idx)
                    low[u] = min(low[u], low[v])
                    if low[v] > tin[u]:
                        self._is_bridge[e_idx] = 1.0

        for start_n in range(num_nodes):
            if tin[start_n] == -1:
                dfs_bridge(start_n, -1)

        # Exact shortest-path distance along the graph from each node u to each surface s's own beam location.
        self._node_to_surface_dist = np.full(
            (num_nodes, self._num_surfaces), np.inf, dtype=np.float32
        )
        for edge_id, edge in graph.edges.items():
            u_idx = self._node_index[edge.u]
            v_idx = self._node_index[edge.v]
            du = self._shortest[:, u_idx]
            dv = self._shortest[:, v_idx]
            length = float(edge.length)
            if edge.polyline and len(edge.polyline) >= 2:
                pts = edge.polyline
                cum = [0.0]
                for a, b in zip(pts, pts[1:]):
                    cum.append(cum[-1] + float(np.hypot(b[0] - a[0], b[1] - a[1])))
                poly_len = max(cum[-1], 1e-9)
                pos_to_t = {
                    f"cell:{int(p[0])}:{int(p[1])}": length * (c / poly_len)
                    for p, c in zip(pts, cum)
                }
                for sid in edge.surface_ids:
                    s_idx = self._surface_index[sid]
                    t = pos_to_t.get(sid, 0.5 * length)
                    cand = np.minimum(du + t, dv + (length - t))
                    self._node_to_surface_dist[:, s_idx] = np.minimum(
                        self._node_to_surface_dist[:, s_idx], cand
                    )
            else:
                for sid in edge.surface_ids:
                    s_idx = self._surface_index[sid]
                    cand = np.minimum(du, dv) + 0.5 * length
                    self._node_to_surface_dist[:, s_idx] = np.minimum(
                        self._node_to_surface_dist[:, s_idx], cand
                    )

        # Fallback for any surface not listed in any edge.surface_ids
        for s_idx, endpoints in enumerate(surface_endpoint_nodes):
            if not np.isfinite(self._node_to_surface_dist[:, s_idx]).any() and endpoints:
                ep = sorted(endpoints)
                self._node_to_surface_dist[:, s_idx] = self._shortest[:, ep].min(axis=1)

        self.reset()

    def reset(self) -> None:
        self._served = np.zeros(self._num_surfaces, dtype=bool)
        self._covered_area = 0.0
        self._covered_count = 0
        self._edge_visits = np.zeros(len(self._edge_index), dtype=np.int32)
        self._node_visits = np.zeros(len(self._node_index), dtype=np.int32)
        self._node_visits[self._node_index[self.env.state.node]] = 1

    def advance(self, info: dict) -> None:
        self._edge_visits[self._edge_index[info["edge_id"]]] += 1
        self._node_visits[self._node_index[self.env.state.node]] += 1
        newly = info.get("newly_covered")
        if not newly:
            return
        surfaces = np.array([self._surface_index[sid] for sid in newly], dtype=np.int32)
        if self._served[surfaces].any():
            raise ValueError("Coverage event was already applied")
        self._served[surfaces] = True
        self._covered_area += float(self._surface_areas[surfaces].sum())
        self._covered_count += len(surfaces)

    def potential(self) -> float:
        if self.env.done or self.phi_weight == 0.0:
            return 0.0
        rem = ~self._served
        if not rem.any():
            return 0.0
        node_idx = self._node_index[self.env.state.node]
        d = float(self._node_to_surface_dist[node_idx, rem].min())
        if not np.isfinite(d):
            d = self.pbrs_cap
        return -self.phi_weight * min(d, self.pbrs_cap)

    def observation(self) -> np.ndarray:
        result = np.zeros((_ACTION_COUNT, FEATURE_COUNT), dtype=np.float32)
        if self.env.done:
            return result
        state = self.env.state
        node_idx = self._node_index[state.node]
        incident = self._adjacent_edges[node_idx]
        prev_edge_idx = (
            -1 if state.previous_edge is None else self._edge_index[state.previous_edge]
        )
        area_fraction = float(min(1.0, self._covered_area / self._total_area))
        step_fraction = float((self.env.max_steps - self.env.steps) / self.env.max_steps)
        remaining_count = self._num_surfaces - self._covered_count
        rem_before = ~self._served
        rem_before_areas = self._surface_areas[rem_before]
        rem_before_total = float(rem_before_areas.sum())
        node_dists_before = self._node_to_surface_dist[node_idx, rem_before]
        node_dists_all = self._node_to_surface_dist[node_idx]
        d_min_before = float(node_dists_before.min()) if rem_before_total > 0.0 else 0.0
        if not np.isfinite(d_min_before):
            d_min_before = self._diameter

        for action in np.flatnonzero(incident >= 0):
            e_idx = int(incident[action])
            edge_id = self._edge_ids_by_index[e_idx]
            dest_idx = int(self._destination[node_idx, action])

            # Pure read-only physical transition prediction
            event = self.env.predict_transition(edge_id)

            # Current-state Voronoi share of remaining work in direction of dest
            if rem_before_total > 0.0:
                dest_dists_before = self._node_to_surface_dist[dest_idx, rem_before]
                closer_mask = dest_dists_before < (node_dists_before - 1e-6)
                voronoi_frac = float(rem_before_areas[closer_mask].sum() / rem_before_total)
                voronoi_small = 1.0 if 0.0 < voronoi_frac <= 0.15 else 0.0
            else:
                voronoi_frac = 0.0
                voronoi_small = 0.0

            # Exact post-action remaining surfaces mask
            rem_after = rem_before.copy()
            if event.newly_covered:
                newly_idx = [self._surface_index[sid] for sid in event.newly_covered]
                rem_after[newly_idx] = False

            rem_area_vec = self._surface_areas[rem_after]
            rem_total_area = float(rem_area_vec.sum())

            if rem_total_area > 0.0:
                dest_dists = self._node_to_surface_dist[dest_idx, rem_after]
                finite_mask = np.isfinite(dest_dists)
                if finite_mask.any():
                    fd = dest_dists[finite_mask]
                    fa = rem_area_vec[finite_mask]
                    fa_sum = float(fa.sum())
                    d_min = float(fd.min())
                    d_mean = float((fd * fa).sum() / max(fa_sum, 1e-9))
                    d_max = float(fd.max())
                    post_min_dist = d_min / (d_min + _FRONTIER_SCALE)
                    post_mean_dist = min(1.0, d_mean / self._diameter)
                    post_max_dist = min(1.0, d_max / self._diameter)
                    local_r10 = float(fa[fd <= 10.0].sum() / rem_total_area)
                    local_r20 = float(fa[fd <= 20.0].sum() / rem_total_area)
                else:
                    d_min = self._diameter
                    post_min_dist = 1.0
                    post_mean_dist = 1.0
                    post_max_dist = 1.0
                    local_r10 = 0.0
                    local_r20 = 0.0

                if self._is_bridge[e_idx] > 0.5:
                    cur_after = node_dists_all[rem_after]
                    bridge_mask = dest_dists < (cur_after - 1e-6)
                    post_bridge_rem_frac = float(rem_area_vec[bridge_mask].sum() / rem_total_area)
                else:
                    post_bridge_rem_frac = 0.0

                other_edges = [
                    int(oe) for oe in self._adjacent_edges[dest_idx] if oe >= 0 and oe != e_idx
                ]
                if other_edges:
                    other_rem = self._edge_serves_surface[other_edges][:, rem_after].any(axis=1)
                    dest_unserved_frac = float(other_rem.mean())
                else:
                    dest_unserved_frac = 0.0
            else:
                d_min = 0.0
                post_min_dist = 0.0
                post_mean_dist = 0.0
                post_max_dist = 0.0
                post_bridge_rem_frac = 0.0
                local_r10 = 0.0
                local_r20 = 0.0
                dest_unserved_frac = 0.0

            e_visits = float(self._edge_visits[e_idx])
            d_visits = float(self._node_visits[dest_idx])
            new_area = float(event.new_area)
            rep_area = float(event.repeated_area)
            elapsed = float(event.elapsed)
            work_area = float(event.work_area)
            length = float(self._lengths[e_idx])
            frontier_progress = 0.5 + 0.5 * float(
                np.clip((d_min_before - d_min) / max(length, 1.0), -1.0, 1.0)
            )

            result[action] = (
                1.0,
                elapsed / (elapsed + _ELAPSED_SCALE),
                new_area / (new_area + self._area_norm),
                rep_area / (rep_area + self._area_norm),
                min(1.0, new_area / max(elapsed * self._mean_cell_area, 1e-6)),
                1.0 if event.newly_covered else 0.0,
                1.0 if (remaining_count > 0 and len(event.newly_covered) == remaining_count) else 0.0,
                length / (length + _LENGTH_SCALE),
                1.0 if e_idx == prev_edge_idx else 0.0,
                1.0 if event.node_time > 0.0 else 0.0,
                float(self._node_degrees[dest_idx] / _ACTION_COUNT),
                post_min_dist,
                post_mean_dist,
                post_max_dist,
                voronoi_frac,
                voronoi_small,
                local_r10,
                local_r20,
                dest_unserved_frac,
                e_visits / (e_visits + _VISIT_SCALE),
                d_visits / (d_visits + _VISIT_SCALE),
                area_fraction,
                step_fraction,
                (rep_area / work_area) if work_area > 1e-9 else 0.0,
                float(self._is_bridge[e_idx]),
                post_bridge_rem_frac,
                frontier_progress,
            )
        return result
