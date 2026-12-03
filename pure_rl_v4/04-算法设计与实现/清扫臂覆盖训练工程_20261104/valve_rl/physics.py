"""Small deterministic coverage and execution-time model for simulated research.

Surface identity, physical connectivity, and projected coordinates are separate.
Grid traversal can service a configurable lateral cell footprint. Generic edges
retain explicit surface service; neither model establishes real robot rates.
"""
from dataclasses import dataclass
from math import hypot, isclose, isfinite
from typing import Iterable


def _nonnegative(value: float, label: str) -> None:
    if not isfinite(value) or value < 0:
        raise ValueError(f"{label} must be finite and nonnegative")


def _validate_cleaning_radius(value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("lateral_clean_radius must be a nonnegative integer")


@dataclass(frozen=True)
class Surface:
    surface_id: str
    area: float

    def __post_init__(self):
        if not self.surface_id:
            raise ValueError("surface_id must be nonempty")
        _nonnegative(self.area, "surface area")


@dataclass(frozen=True)
class BeamEdge:
    edge_id: str
    u: str
    v: str
    length: float
    surface_ids: tuple[str, ...]
    polyline: tuple[tuple[int, int], ...] = ()

    def __post_init__(self):
        if not self.edge_id:
            raise ValueError("edge_id must be nonempty")
        _nonnegative(self.length, "edge length")
        if self.polyline and len(self.polyline) < 2:
            raise ValueError("a polyline needs at least two points")


@dataclass(frozen=True)
class BeamGraph:
    nodes: dict[str, tuple[float, float]]
    edges: dict[str, BeamEdge]
    surfaces: dict[str, Surface]

    def __post_init__(self):
        for node_id, position in self.nodes.items():
            if not node_id or len(position) != 2 or not all(isfinite(x) for x in position):
                raise ValueError("nodes require nonempty IDs and finite 2D coordinates")
        for surface_id, surface in self.surfaces.items():
            if surface_id != surface.surface_id:
                raise ValueError("surface mapping keys must match surface IDs")
        for edge_id, edge in self.edges.items():
            if edge_id != edge.edge_id or edge.u not in self.nodes or edge.v not in self.nodes:
                raise ValueError("edges require matching IDs and explicit existing endpoints")
            if not set(edge.surface_ids) <= self.surfaces.keys():
                raise ValueError("edge references an unknown surface")
            if edge.polyline:
                if tuple(edge.polyline[0]) != tuple(self.nodes[edge.u]) or tuple(edge.polyline[-1]) != tuple(self.nodes[edge.v]):
                    raise ValueError("polyline endpoints must match explicit endpoint coordinates")
                if not all(len(p) == 2 and all(isfinite(x) for x in p) for p in edge.polyline):
                    raise ValueError("polyline points must be finite 2D coordinates")

    def neighbors(self, node: str) -> list[tuple[str, str]]:
        if node not in self.nodes:
            raise ValueError(f"unknown node: {node}")
        result = []
        for edge_id, edge in self.edges.items():
            if edge.u == node:
                result.append((edge.v, edge_id))
            elif edge.v == node:
                result.append((edge.u, edge_id))
        return sorted(result)


@dataclass(frozen=True)
class CoverageState:
    node: str
    covered: frozenset[str]
    previous_node: str | None = None
    previous_edge: str | None = None


@dataclass(frozen=True)
class ExecutionConfig:
    speed: float = .1
    clean_rate: float = .5
    turn_time: float = 30.
    overlap_fraction: float = 1.
    repeat_clean: bool = False
    continuous_service: bool = True
    lateral_clean_radius: int = 0

    def __post_init__(self):
        _validate_cleaning_radius(self.lateral_clean_radius)
        if not isfinite(self.speed) or self.speed <= 0:
            raise ValueError("speed must be finite and positive")
        if not isfinite(self.clean_rate) or self.clean_rate <= 0:
            raise ValueError("clean_rate must be finite and positive")
        _nonnegative(self.turn_time, "turn_time")
        if not isfinite(self.overlap_fraction) or not 0 <= self.overlap_fraction <= 1:
            raise ValueError("overlap_fraction must be in [0, 1]")


@dataclass(frozen=True)
class StepResult:
    state: CoverageState
    elapsed: float
    moving: float
    cleaning: float
    overlap: float
    node_time: float
    distance: float
    work_area: float
    new_area: float
    repeated_area: float
    newly_covered: tuple[str, ...]


def _validate_state(graph: BeamGraph, state: CoverageState) -> None:
    if state.node not in graph.nodes:
        raise ValueError("state is at an unknown node")
    if not state.covered <= graph.surfaces.keys():
        raise ValueError("coverage contains an unknown surface")
    if (state.previous_node is None) != (state.previous_edge is None):
        raise ValueError("previous_node and previous_edge must be supplied together")
    if state.previous_edge is not None:
        edge = graph.edges.get(state.previous_edge)
        if edge is None or {edge.u, edge.v} != {state.previous_node, state.node}:
            raise ValueError("previous traversal must follow an explicit edge")


def _oriented_points(graph: BeamGraph, edge: BeamEdge, start: str):
    points = edge.polyline or (graph.nodes[edge.u], graph.nodes[edge.v])
    return points if edge.u == start else tuple(reversed(points))


def _tangent(points, *, incoming: bool):
    vectors = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:])]
    if incoming:
        vectors.reverse()
    return next((v for v in vectors if hypot(*v) > 0), None)


def _turn_time(graph: BeamGraph, state: CoverageState, edge: BeamEdge, cfg: ExecutionConfig) -> float:
    if state.previous_edge is None:
        return 0.
    incoming = _tangent(_oriented_points(graph, graph.edges[state.previous_edge], state.previous_node), incoming=True)
    outgoing = _tangent(_oriented_points(graph, edge, state.node), incoming=False)
    if incoming is None or outgoing is None:
        return 0.
    scale = hypot(*incoming) * hypot(*outgoing)
    cross = (incoming[0] * outgoing[1] - incoming[1] * outgoing[0]) / scale
    dot = (incoming[0] * outgoing[0] + incoming[1] * outgoing[1]) / scale
    return 0. if dot > 0 and isclose(cross, 0., abs_tol=1e-9) else cfg.turn_time


def _service(graph: BeamGraph, state: CoverageState, surface_ids: Iterable[str], cfg: ExecutionConfig):
    targets = set(surface_ids)
    if not targets <= graph.surfaces.keys():
        raise ValueError("service references an unknown surface")
    newly_covered = tuple(sorted(targets - state.covered))
    new_area = sum(graph.surfaces[sid].area for sid in newly_covered)
    repeated_area = sum(graph.surfaces[sid].area for sid in sorted(targets & state.covered)) if cfg.repeat_clean else 0.
    return newly_covered, new_area, repeated_area


def _unit_grid_points(edge: BeamEdge):
    """Recognize cell-target polylines without inferring generic connectivity."""
    points = edge.polyline
    if not points or not all(all(value == int(value) for value in point) for point in points):
        return None
    if not all(abs(b[0] - a[0]) + abs(b[1] - a[1]) == 1 for a, b in zip(points, points[1:])):
        return None
    points = tuple((int(point[0]), int(point[1])) for point in points)
    if set(edge.surface_ids) != {f"cell:{row}:{col}" for row, col in points}:
        return None
    return points


def _lateral_footprint(graph: BeamGraph, point, direction, radius: int):
    row, col = point
    dr, dc = direction
    # Only existing targets are serviced. A non-target cell between two targets
    # is not treated as an occluder, and no movement edge is introduced.
    return frozenset(surface_id for offset in range(-radius, radius + 1)
                     if (surface_id := f"cell:{row - offset * dc}:{col + offset * dr}") in graph.surfaces)


def edge_service_targets(graph: BeamGraph, edge_id: str, *, lateral_clean_radius: int = 0) -> frozenset[str]:
    """Return a coverage upper bound for filtering, never an execution event.

    Every endpoint pose of every unit segment contributes its perpendicular
    footprint. Traversal orientation does not change this union. Radius zero
    and non-grid edges preserve their explicit service target identities.
    """
    _validate_cleaning_radius(lateral_clean_radius)
    if edge_id not in graph.edges:
        raise ValueError(f"unknown edge: {edge_id}")
    edge = graph.edges[edge_id]
    points = _unit_grid_points(edge) if lateral_clean_radius else None
    if points is None:
        return frozenset(edge.surface_ids)
    targets = set()
    for a, b in zip(points, points[1:]):
        direction = (b[0] - a[0], b[1] - a[1])
        targets.update(_lateral_footprint(graph, a, direction, lateral_clean_radius))
        targets.update(_lateral_footprint(graph, b, direction, lateral_clean_radius))
    return frozenset(targets)


def _arm_service_segments(graph: BeamGraph, state: CoverageState, edge: BeamEdge, points, radius: int):
    points = points if edge.u == state.node else tuple(reversed(points))
    incoming = None
    if state.previous_edge is not None:
        previous = graph.edges[state.previous_edge]
        previous_points = _unit_grid_points(previous)
        if previous_points is not None:
            previous_points = (previous_points if previous.u == state.previous_node
                               else tuple(reversed(previous_points)))
            a, b = previous_points[-2:]
            incoming = (b[0] - a[0], b[1] - a[1])
    segments = []
    internal_turns = 0
    for index, (a, b) in enumerate(zip(points, points[1:])):
        direction = (b[0] - a[0], b[1] - a[1])
        departure = _lateral_footprint(graph, a, direction, radius)
        if incoming is not None:
            departure -= _lateral_footprint(graph, a, incoming, radius)
            if index and incoming != direction:
                internal_turns += 1
        segments.append(departure | _lateral_footprint(graph, b, direction, radius))
        incoming = direction
    return tuple(segments), internal_turns


def _arm_transition(graph: BeamGraph, state: CoverageState, edge: BeamEdge,
                    cfg: ExecutionConfig, points, *, clean: bool, node_extra_time: float) -> StepResult:
    segments, internal_turns = _arm_service_segments(graph, state, edge, points, cfg.lateral_clean_radius)
    moving = edge.length / cfg.speed
    segment_moving = moving / len(segments)
    covered = state.covered
    newly_covered = set()
    new_area = repeated_area = overlap = 0.
    for targets in segments:
        newly, segment_new, segment_repeat = _service(
            graph, CoverageState(state.node, covered), targets if clean else (), cfg)
        covered |= frozenset(newly)
        newly_covered.update(newly)
        new_area += segment_new
        repeated_area += segment_repeat
        if cfg.continuous_service:
            segment_cleaning = (segment_new + segment_repeat) / cfg.clean_rate
            overlap += min(segment_moving, segment_cleaning) * cfg.overlap_fraction
    work_area = new_area + repeated_area
    cleaning = work_area / cfg.clean_rate
    if not cfg.continuous_service:
        overlap = min(moving, cleaning) * cfg.overlap_fraction
    node_time = (_turn_time(graph, state, edge, cfg) + internal_turns * cfg.turn_time
                 + node_extra_time)
    destination = edge.v if state.node == edge.u else edge.u
    next_state = CoverageState(destination, covered, state.node, edge.edge_id)
    return StepResult(next_state, moving + cleaning - overlap + node_time,
                      moving, cleaning, overlap, node_time, edge.length,
                      work_area, new_area, repeated_area, tuple(sorted(newly_covered)))


def _grid_service_segments(graph: BeamGraph, state: CoverageState, edge: BeamEdge):
    """Map each unique grid-cell target to its physical traversal microsegment.

    A later traversal owns destination cells only. The very first traversal also
    owns its origin, assigned to its first microsegment. A shared junction thus
    is not new repeat work simply because the next compressed edge starts there.
    Generic surface graphs deliberately do not use this grid-specific rule.
    """
    if not edge.polyline:
        return None
    points = _oriented_points(graph, edge, state.node)
    if not all(all(value == int(value) for value in point) for point in points):
        return None
    if not all(abs(b[0] - a[0]) + abs(b[1] - a[1]) == 1 for a, b in zip(points, points[1:])):
        return None
    cell_ids = tuple(f"cell:{int(point[0])}:{int(point[1])}" for point in points)
    if set(edge.surface_ids) != set(cell_ids):
        return None
    seen = {cell_ids[0]} if state.previous_edge is not None else set()
    segments = []
    for index in range(len(points) - 1):
        candidates = cell_ids[:2] if index == 0 and state.previous_edge is None else (cell_ids[index + 1],)
        targets = tuple(sid for sid in candidates if sid not in seen)
        seen.update(targets)
        segments.append(targets)
    return tuple(segments)


def transition(graph: BeamGraph, state: CoverageState, edge_id: str,
               cfg: ExecutionConfig, *, clean: bool = True, node_extra_time: float = 0.) -> StepResult:
    """Traverse one explicit undirected edge; tool-off traversal earns no coverage.

    Orientation and optional node operations are serial. Grid continuous service
    overlaps moving and cleaning per unit-cell microsegment, making compressed
    and cellwise traversal of one physical route agree. Generic graphs retain
    the aggregate overlap rule. Covered targets are serviced only if repeat_clean.
    A positive lateral radius services oriented footprints sequentially, retaining
    repeated work within an edge. Every action still reaches its explicit endpoint.
    """
    _nonnegative(node_extra_time, "node_extra_time")
    _validate_state(graph, state)
    if edge_id not in graph.edges:
        raise ValueError(f"unknown edge: {edge_id}")
    edge = graph.edges[edge_id]
    if state.node not in (edge.u, edge.v):
        raise ValueError("edge must be incident to the current node")
    if cfg.lateral_clean_radius:
        points = _unit_grid_points(edge)
        if points is not None:
            return _arm_transition(graph, state, edge, cfg, points, clean=clean,
                                   node_extra_time=node_extra_time)
    destination = edge.v if state.node == edge.u else edge.u
    segments = _grid_service_segments(graph, state, edge)
    targets = edge.surface_ids if segments is None else tuple(sid for part in segments for sid in part)
    newly, new_area, repeated_area = _service(graph, state, targets if clean else (), cfg)
    moving = edge.length / cfg.speed
    work_area = new_area + repeated_area
    cleaning = work_area / cfg.clean_rate
    overlap = min(moving, cleaning) * cfg.overlap_fraction
    if clean and segments is not None and cfg.continuous_service:
        segment_moving = moving / len(segments)
        overlap = 0.
        for part in segments:
            _, segment_new, segment_repeated = _service(graph, state, part, cfg)
            overlap += min(segment_moving, (segment_new + segment_repeated) / cfg.clean_rate) * cfg.overlap_fraction
    node_time = _turn_time(graph, state, edge, cfg) + node_extra_time
    next_state = CoverageState(destination, state.covered | frozenset(newly), state.node, edge_id)
    return StepResult(next_state, moving + cleaning - overlap + node_time,
                      moving, cleaning, overlap, node_time, edge.length,
                      work_area, new_area, repeated_area, newly)


def stop_clean(graph: BeamGraph, state: CoverageState, surface_ids: Iterable[str],
               cfg: ExecutionConfig) -> StepResult:
    """Service specified surfaces incident at the current node while stationary.

    Accessibility is explicit edge incidence; projected coincidence adds nothing.
    Orientation remains the last actual traversal. This helper charges no overlap.
    An isolated grid cell retains its target but needs an explicit service edge.
    """
    _validate_state(graph, state)
    targets = tuple(surface_ids)
    accessible = {sid for _, eid in graph.neighbors(state.node) for sid in graph.edges[eid].surface_ids}
    if not set(targets) <= accessible:
        raise ValueError("stationary target must be accessible on an incident edge")
    newly, new_area, repeated_area = _service(graph, state, targets, cfg)
    work_area = new_area + repeated_area
    cleaning = work_area / cfg.clean_rate
    next_state = CoverageState(state.node, state.covered | frozenset(newly), state.previous_node, state.previous_edge)
    return StepResult(next_state, cleaning, 0., cleaning, 0., 0., 0., work_area, new_area, repeated_area, newly)


def replay_route(graph: BeamGraph, start: CoverageState, route: Iterable[str],
                 cfg: ExecutionConfig, *, clean: bool = True) -> tuple[StepResult, ...]:
    """Replay a route without hidden initial coverage or teleportation."""
    _validate_state(graph, start)
    state = start
    results = []
    for edge_id in route:
        result = transition(graph, state, edge_id, cfg, clean=clean)
        results.append(result)
        state = result.state
    return tuple(results)
