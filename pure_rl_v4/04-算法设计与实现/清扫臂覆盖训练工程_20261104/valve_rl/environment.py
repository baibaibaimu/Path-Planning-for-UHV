"""Node-local coverage decisions with physical execution and resumable rewards."""
from __future__ import annotations

from dataclasses import asdict
from collections.abc import Mapping
import hashlib
import json
from math import isfinite

import numpy as np

from .physics import CoverageState, ExecutionConfig, transition
from .actions import NodeActions
from .rewards import RewardConfig, calculate_reward
from .guidance import FrontierPotential
from .tasks import TaskSpec


REWARD_TERMS = ("travel_time", "first_clean", "repeat_clean", "node_time",
                "milestone", "completion", "failure", "frontier_progress")


def _plain(value):
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


class CoverageEnv:
    """Actions follow explicit graph edges and service only unserved surface IDs.

    The first seven channels describe geometry, service, and current/previous
    positions. Two uint8 channels encode the exact remaining action budget as
    low/high bytes. The finite-task cap is a failure, not a continuing episode.
    """
    def __init__(self, task: TaskSpec, execution: ExecutionConfig, max_steps=600,
                 reward_kind="structured", time_scale=1000.0,
                 action_mode="local", reward_config=None, node_extra_times=None):
        if isinstance(max_steps, bool) or not isinstance(max_steps, (int, np.integer)) or not 1 <= max_steps <= 65535:
            raise ValueError("max_steps must be a positive integer no greater than 65535")
        if not isfinite(time_scale) or time_scale <= 0:
            raise ValueError("time_scale must be finite and positive")
        # 'time' is an explicit compatibility alias for the original formula.
        reward_kind = "legacy" if reward_kind == "time" else reward_kind
        if reward_kind not in ("structured", "legacy", "proxy"):
            raise ValueError("reward_kind must be structured, legacy or proxy")
        self.task, self.graph, self.config = task, task.graph, execution
        self.max_steps, self.reward_kind, self.time_scale = int(max_steps), reward_kind, float(time_scale)
        if reward_config is None:
            reward_config = RewardConfig()
        elif isinstance(reward_config, Mapping):
            reward_config = RewardConfig(**dict(reward_config))
        elif not isinstance(reward_config, RewardConfig):
            raise ValueError("reward_config must be a RewardConfig or mapping")
        self.reward_config = reward_config
        # Candidate planners share the same arm-reach upper bound as physical
        # execution. Actual first/repeat work is still decided per transition.
        from .physics import edge_service_targets
        self.edge_service_targets = {eid: edge_service_targets(
            self.graph, eid, lateral_clean_radius=execution.lateral_clean_radius)
            for eid in self.graph.edges}
        # This module supplies a scalar potential only. The selected physical
        # edge still comes exclusively from the caller's action.
        self.guidance = FrontierPotential(
            self.graph, weight=reward_config.frontier_weight,
            distance_cap=reward_config.frontier_distance_cap,
            service_targets=self.edge_service_targets)
        if node_extra_times is None:
            node_extra_times = {}
        if not isinstance(node_extra_times, Mapping):
            raise ValueError("node_extra_times must map node IDs to extra time")
        self.node_extra_times = {}
        for node, value in node_extra_times.items():
            if (node not in self.graph.nodes or isinstance(value, (bool, np.bool_))
                    or not isinstance(value, (int, float, np.number)) or not isfinite(value) or value < 0):
                raise ValueError("node extra time requires a known node and finite nonnegative time")
            self.node_extra_times[node] = float(value)
        self.action_mode = action_mode
        self.decision_mode = task.metadata.get("decision_mode", "node")
        if self.decision_mode not in ("node", "grid"):
            raise ValueError("task decision_mode must be node or grid")
        self.grid = np.asarray(task.grid)
        if self.grid.ndim != 2 or not self.grid.size or not np.isin(self.grid, (0, 1)).all():
            raise ValueError("task grid must be a nonempty 2D 0/1 array")
        if task.start not in self.graph.nodes:
            raise ValueError("task has an unknown deployment node")
        self.actions = NodeActions(self.graph, mode=action_mode)
        self.edge_ids = tuple(self.actions.edge_ids)
        self.num_actions = self.actions.size
        self.observation_shape = (9, *self.grid.shape)
        # This is the global edge listing only. Local execution and replay must
        # always go through action_for_edge/edge_for_action at the current node.
        self._edge_slots = {edge_id: index for index, edge_id in enumerate(self.edge_ids)}
        self._node_slots = {node_id: self._cell(position) for node_id, position in self.graph.nodes.items()}
        self._targets = frozenset(self.graph.surfaces)
        self.total_area = float(sum(surface.area for surface in self.graph.surfaces.values()))
        if self.total_area <= 0:
            raise ValueError("task requires positive total target area")
        self._surface_cells = self._locate_surfaces()
        self._area_flat = np.zeros(self.grid.size, dtype=np.float64)
        self._target_counts = np.zeros(self.grid.size, dtype=np.int32)
        self._surface_contribution = {}
        for surface_id, cells in self._surface_cells.items():
            indices = np.array([np.ravel_multi_index(cell, self.grid.shape) for cell in cells], dtype=np.int64)
            contribution = self.graph.surfaces[surface_id].area / len(indices)
            self._surface_contribution[surface_id] = (indices, contribution)
            self._area_flat[indices] += contribution
            self._target_counts[indices] += 1
        local_area_max = float(self._area_flat.max())
        scale = task.metadata.get("observation_area_scale", local_area_max)
        if (isinstance(scale, bool) or not isinstance(scale, (int, float, np.number))
                or not isfinite(scale) or scale <= 0 or scale < local_area_max):
            raise ValueError("observation_area_scale must be finite, positive and cover the maximum raster cell area")
        self._area_max = float(scale)
        self._static = np.zeros(self.observation_shape, dtype=np.uint8)
        self._static[0] = (self.grid == 0).astype(np.uint8) * 255
        for row, col in self._node_slots.values():
            self._static[1, row, col] = 255
        self._static[2] = self._quantize(self._area_flat.reshape(self.grid.shape))
        # Relocation changes these display/source locations, not task identity.
        # Content hashes and every other metadata field remain authoritative.
        signature_metadata = {key: value for key, value in task.metadata.items()
                              if key not in ("map_path", "area_path")}
        payload = dict(task_id=task.task_id, graph=asdict(self.graph), grid=self.grid.tolist(),
                       start=task.start, metadata=signature_metadata)
        self.task_signature = hashlib.sha256(json.dumps(_plain(payload), sort_keys=True,
                                                       separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        self.reset()

    def _cell(self, position):
        if len(position) != 2 or any(not isfinite(value) or int(value) != value for value in position):
            raise ValueError("raster coordinates must be integer grid cells")
        row, col = (int(value) for value in position)
        if not (0 <= row < self.grid.shape[0] and 0 <= col < self.grid.shape[1]) or self.grid[row, col] != 0:
            raise ValueError("graph/surface raster coordinate must be a free grid cell")
        return row, col

    def _locate_surfaces(self):
        explicit = self.task.metadata.get("surface_cells", {})
        result = {}
        for surface_id in self.graph.surfaces:
            if surface_id in explicit:
                positions = explicit[surface_id]
                if len(positions) == 2 and all(isinstance(value, (int, float, np.number)) for value in positions):
                    positions = [positions]
                result[surface_id] = tuple(sorted({self._cell(point) for point in positions}))
            elif surface_id.startswith("cell:"):
                try:
                    result[surface_id] = (self._cell(tuple(int(part) for part in surface_id.split(":")[1:])),)
                except (TypeError, ValueError) as error:
                    raise ValueError("invalid cell surface ID") from error
            else:
                # Generic graph tests may explicitly associate one surface with
                # several edge cells. Distribute its area, preserving the sum.
                positions = set()
                for edge in self.graph.edges.values():
                    if surface_id in edge.surface_ids:
                        positions.update(self._cell(point) for point in (edge.polyline or (self.graph.nodes[edge.u], self.graph.nodes[edge.v])))
                result[surface_id] = tuple(sorted(positions))
            if not result[surface_id]:
                raise ValueError("each target surface needs a raster cell association")
        return result

    def _quantize(self, values):
        return np.rint(np.clip(values / self._area_max, 0., 1.) * 255).astype(np.uint8)

    def reset(self):
        self.state = CoverageState(self.task.start, frozenset())
        self.steps, self.done = 0, False
        self.route, self.events = [], []
        self._totals = {key: 0. for key in ("elapsed", "distance", "moving", "cleaning", "overlap", "node_time", "work_area", "repeated_area", "new_area")}
        self._episode_return = 0.
        self._reward_terms = {name: 0. for name in REWARD_TERMS}
        self._milestones_paid = frozenset()
        self.guidance_positive_return = 0.
        self.guidance_negative_return = 0.
        self.guidance_nonzero_steps = 0
        self._remaining_flat = self._area_flat.copy()
        self._served_counts = np.zeros_like(self._target_counts)
        return self.observation()

    def observation(self):
        observation = self._static.copy()
        observation[3] = ((self._target_counts > 0) & (self._target_counts == self._served_counts)).reshape(self.grid.shape).astype(np.uint8) * 255
        observation[4] = self._quantize(self._remaining_flat.reshape(self.grid.shape))
        observation[5][self._node_slots[self.state.node]] = 255
        if self.state.previous_node is not None:
            observation[6][self._node_slots[self.state.previous_node]] = 255
        remaining = max(0, self.max_steps - self.steps)
        observation[7].fill(remaining & 255)
        observation[8].fill((remaining >> 8) & 255)
        return observation

    def action_mask(self):
        return np.zeros(self.num_actions, dtype=bool) if self.done else self.actions.mask(self.state.node)

    def action_for_edge(self, edge_id):
        """Resolve a physical edge into the action slots at the current node."""
        return self.actions.action_for_edge(self.state.node, edge_id)

    def edge_for_action(self, action):
        """Resolve a legal local/global action without executing or moving."""
        if isinstance(action, (bool, np.bool_)) or not isinstance(action, (int, np.integer)):
            raise ValueError("action must be an integer legal edge slot")
        return self.actions.edge_for_action(self.state.node, int(action))

    def predict_transition(self, edge_id, state=None):
        """Pure physical prediction, sharing the exact node surcharge of step."""
        state = self.state if state is None else state
        return transition(self.graph, state, edge_id, self.config,
                          node_extra_time=self.node_extra_times.get(state.node, 0.))

    def _legacy_reward(self, event, success, truncated):
        terms = {name: 0. for name in REWARD_TERMS}
        if self.reward_kind == "legacy":
            terms["travel_time"] = -(event.elapsed-event.node_time) / self.time_scale
            terms["node_time"] = -event.node_time / self.time_scale
        else:
            # The historical proxy charges distance and a fixed decision cost;
            # it does not estimate a physical node-operation time.
            terms["travel_time"] = -.005 * event.distance - .01
        terms["first_clean"] = 4. * event.new_area / self.total_area
        if success:
            terms["completion"] = 5.
        elif truncated:
            terms["failure"] = -5.
        return sum(terms.values()), terms, self._milestones_paid

    def step(self, action):
        if self.done:
            raise ValueError("cannot step a finished episode")
        edge_id = self.edge_for_action(action)
        potential_before = (self.guidance.potential(self.state)
                            if self.reward_kind == "structured" else 0.)
        before = self._totals["new_area"] / self.total_area
        event = self.predict_transition(edge_id)
        self.state = event.state
        self.events.append(event)
        self.route.append(edge_id)
        self.steps += 1
        for name in self._totals:
            self._totals[name] += getattr(event, name)
        for surface_id in event.newly_covered:
            positions, contribution = self._surface_contribution[surface_id]
            self._remaining_flat[positions] -= contribution
            self._served_counts[positions] += 1
        success = self.state.covered >= self._targets
        terminated = bool(success)
        truncated = not terminated and self.steps >= self.max_steps
        self.done = terminated or truncated
        potential_after = (self.guidance.potential(self.state, terminal=self.done)
                           if self.reward_kind == "structured" else 0.)
        if self.reward_kind == "structured":
            reward, terms, new_paid = calculate_reward(
                event, before, self._totals["new_area"] / self.total_area,
                bool(success), bool(truncated), self.reward_config, self._milestones_paid,
                potential_before=potential_before, potential_after=potential_after)
        else:
            reward, terms, new_paid = self._legacy_reward(event, success, truncated)
        self._milestones_paid = frozenset(new_paid)
        for name in REWARD_TERMS:
            self._reward_terms[name] += float(terms[name])
        frontier_progress = float(terms["frontier_progress"])
        if frontier_progress > 0:
            self.guidance_positive_return += frontier_progress
            self.guidance_nonzero_steps += 1
        elif frontier_progress < 0:
            self.guidance_negative_return += frontier_progress
            self.guidance_nonzero_steps += 1
        self._episode_return += reward
        info = dict(self.summary())
        info.update(edge_id=edge_id, stage_elapsed=event.elapsed, new_area=event.new_area,
                    newly_covered=list(event.newly_covered), event=_plain(asdict(event)),
                    reward_terms=dict(terms), reward_terms_total=self._reward_terms.copy(),
                    potential_before=float(potential_before), potential_after=float(potential_after),
                    frontier_progress=frontier_progress,
                    end_reason="full_coverage" if terminated else "episode_step_limit" if truncated else None,
                    finite_task_terminal=self.done)
        return self.observation(), float(reward), terminated, bool(truncated), info

    def summary(self):
        success = self.state.covered >= self._targets
        coverage = 1. if success else min(1., self._totals["new_area"] / self.total_area)
        return dict(success=bool(success), coverage=float(coverage), elapsed=self._totals["elapsed"], steps=self.steps,
                    route=self.route.copy(), final_node=self.state.node,
                    **{name: self._totals[name] for name in ("distance", "moving", "cleaning", "overlap", "node_time", "work_area", "repeated_area")},
                    covered=sorted(self.state.covered), reward_terms=self._reward_terms.copy(),
                    milestones_paid=sorted(self._milestones_paid), cell_steps=self._totals["distance"],
                    decision_mode=self.decision_mode, action_mode=self.action_mode,
                    guidance_positive_return=self.guidance_positive_return,
                    guidance_negative_return=self.guidance_negative_return,
                    guidance_nonzero_steps=self.guidance_nonzero_steps)

    def state_dict(self):
        return _plain(dict(schema_version=3, task_id=self.task.task_id, task_signature=self.task_signature,
                           config=asdict(self.config), max_steps=self.max_steps, reward_kind=self.reward_kind,
                           action_mode=self.action_mode, decision_mode=self.decision_mode,
                           reward_config=asdict(self.reward_config), node_extra_times=self.node_extra_times.copy(),
                           time_scale=self.time_scale, state=asdict(self.state), steps=self.steps, done=self.done,
                           route=self.route.copy(), events=[asdict(event) for event in self.events],
                           totals=self._totals.copy(), episode_return=self._episode_return,
                           reward_terms=self._reward_terms.copy(), milestones_paid=sorted(self._milestones_paid),
                           guidance_positive_return=self.guidance_positive_return,
                           guidance_negative_return=self.guidance_negative_return,
                           guidance_nonzero_steps=self.guidance_nonzero_steps,
                           cell_steps=self._totals["distance"]))

    def load_state_dict(self, payload):
        """Validate provenance and all saved statistics before atomically resuming.

        Replaying the saved explicit edges reconstructs cached raster channels and
        rejects inconsistent coverage, totals, event history, or termination.
        It is trajectory validation; no search or action substitution occurs.
        """
        if not isinstance(payload, dict) or payload.get("schema_version") != 3:
            raise ValueError("unsupported environment snapshot")
        if payload.get("task_signature") != self.task_signature or payload.get("task_id") != self.task.task_id:
            raise ValueError("snapshot task source or geometry/area differs")
        expected = dict(config=_plain(asdict(self.config)), max_steps=self.max_steps,
                        reward_kind=self.reward_kind, time_scale=self.time_scale,
                        action_mode=self.action_mode, decision_mode=self.decision_mode,
                        reward_config=_plain(asdict(self.reward_config)), node_extra_times=self.node_extra_times)
        if any(payload.get(name) != value for name, value in expected.items()):
            raise ValueError("snapshot environment config differs")
        route = payload.get("route")
        if not isinstance(route, list) or len(route) > self.max_steps:
            raise ValueError("snapshot trajectory has an invalid route")
        candidate = CoverageEnv(self.task, self.config, self.max_steps, self.reward_kind, self.time_scale,
                                action_mode=self.action_mode, reward_config=self.reward_config,
                                node_extra_times=self.node_extra_times)
        try:
            for edge_id in route:
                candidate.step(candidate.action_for_edge(edge_id))
        except (KeyError, ValueError, TypeError) as error:
            raise ValueError("snapshot trajectory is not executable") from error
        if candidate.state_dict() != payload:
            raise ValueError("snapshot trajectory and saved state/statistics disagree")
        self.__dict__.update(candidate.__dict__)
        return self.observation()
