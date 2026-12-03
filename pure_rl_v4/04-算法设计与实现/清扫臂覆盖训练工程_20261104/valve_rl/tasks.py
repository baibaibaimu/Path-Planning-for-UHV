"""Full-map tasks with explicit, reproducible simulation-area provenance.

The provided map supplies planar passability, not CAD surface areas. Default
templates are deliberate simulation proxies. An explicit area JSON can contain
``surface_areas: {surface_id: area}`` shared by all task labels, or
``templates: {uniform: {...}, weighted: {...}, reweighted: {...}, striped: {...}}``.
Explicit values are never multiplied by the default proxy weights.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from math import isfinite
from pathlib import Path

import numpy as np
import yaml

from .physics import BeamGraph, Surface
from .topology import compress_grid, grid_graph

DEFAULT_STARTS = ((0, 49), (6, 4), (9, 24), (15, 49), (18, 4))
AREA_TEMPLATES = ("uniform", "weighted", "reweighted", "striped")


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    graph: BeamGraph
    grid: np.ndarray
    start: str
    metadata: dict


def _position(value):
    if isinstance(value, str):
        parts = value.split(":")
        if len(parts) != 3 or parts[0] != "n":
            raise ValueError("a start must be (row, column) or n:row:column")
        value = tuple(int(part) for part in parts[1:])
    if len(value) != 2 or any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) for x in value):
        raise ValueError("start coordinates must be integer row/column pairs")
    return tuple(int(x) for x in value)


def _read_grid(path):
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("map YAML must be an object")
    if "grid" in data:
        grid = np.asarray(data["grid"])
        if grid.ndim != 2 or not grid.size or not np.isin(grid, (0, 1)).all():
            raise ValueError("map grid must be a nonempty 2D 0/1 array")
        return np.array(grid, dtype=np.uint8)
    rows, cols = data.get("rows"), data.get("cols")
    if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in (rows, cols)):
        raise ValueError("map rows and cols must be positive integers")
    grid = np.zeros((rows, cols), dtype=np.uint8)
    for rectangle in data.get("obstacles", ()):
        if len(rectangle) != 4 or any(isinstance(x, bool) or not isinstance(x, int) for x in rectangle):
            raise ValueError("obstacles must contain four integer bounds")
        r0, c0, r1, c1 = rectangle
        if not (0 <= r0 <= r1 < rows and 0 <= c0 <= c1 < cols):
            raise ValueError("obstacle bounds lie outside the map")
        grid[r0:r1 + 1, c0:c1 + 1] = 1
    return grid


def _validate_areas(mapping, surface_ids):
    if not isinstance(mapping, dict) or set(mapping) != set(surface_ids):
        raise ValueError("explicit area IDs must exactly match every free-cell surface")
    result = {}
    for surface_id, value in mapping.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
            raise ValueError("explicit areas must be finite nonnegative numbers")
        result[surface_id] = float(value)
    return result


def build_tasks(map_path, starts=None, *, area_path=None, decision_mode="node") -> dict[str, TaskSpec]:
    """Build physically identical targets for whole-beam or per-grid decisions.

    Area templates always use the compressed geometric key nodes, independently
    of which decision graph is returned. This holds work, starts and target IDs
    fixed when comparing grid and node action representations.
    """
    if decision_mode not in ("node", "grid"):
        raise ValueError("decision_mode must be node or grid")
    map_path = Path(map_path).resolve()
    grid = _read_grid(map_path)
    start_positions = tuple(_position(value) for value in (DEFAULT_STARTS if starts is None else starts))
    if not start_positions or len(set(start_positions)) != len(start_positions):
        raise ValueError("provide one or more distinct deployment positions")
    compressed = compress_grid(grid, forced_nodes=start_positions)
    geometry = compressed if decision_mode == "node" else grid_graph(grid)
    if not geometry.surfaces:
        raise ValueError("map must have at least one free cell")
    explicit = None
    area_description = None
    if area_path is not None:
        area_path = Path(area_path).resolve()
        payload = json.loads(area_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("area JSON must be an object")
        if "templates" in payload:
            if not isinstance(payload["templates"], dict) or set(payload["templates"]) != set(AREA_TEMPLATES):
                raise ValueError("explicit templates must supply all four area labels")
            explicit = {name: _validate_areas(payload["templates"][name], geometry.surfaces) for name in AREA_TEMPLATES}
            area_description = "explicit per-template values; not automatically CAD-validated"
        else:
            shared = _validate_areas(payload.get("surface_areas", payload), geometry.surfaces)
            explicit = {name: shared for name in AREA_TEMPLATES}
            area_description = "shared explicit values; template labels do not add area variations"
    descriptions = {
        "uniform": "simulation proxy: area=1 for each free-cell surface",
        "weighted": "simulation proxy: area=1+0.3*number of key nodes in the cell's 3x3 neighborhood",
        "reweighted": "simulation proxy: area=1+0.6*column/(cols-1)+0.4*row/(rows-1)",
        "striped": "simulation proxy: area=1+0.5*((row//3+column//5)%2)",
    }
    positions = {surface_id: tuple(map(int, surface_id.split(":")[1:])) for surface_id in geometry.surfaces}
    node_positions = tuple(compressed.nodes.values())
    template_areas = {}
    for template in AREA_TEMPLATES:
        if explicit is not None:
            areas = explicit[template]
        else:
            areas = {}
            for surface_id, (row, col) in positions.items():
                if template == "uniform":
                    value = 1.
                elif template == "weighted":
                    value = 1. + .3 * sum(abs(row - r) <= 1 and abs(col - c) <= 1 for r, c in node_positions)
                elif template == "reweighted":
                    value = 1. + .6 * col / max(1, grid.shape[1] - 1) + .4 * row / max(1, grid.shape[0] - 1)
                else:
                    value = 1. + .5 * ((row // 3 + col // 5) % 2)
                areas[surface_id] = float(value)
        template_areas[template] = areas
    # Free-cell surface IDs have one raster cell each, so this is also the
    # maximum aggregate cell area across all twenty tasks. One shared scale
    # preserves absolute area differences between otherwise identical maps.
    observation_area_scale = max(value for areas in template_areas.values() for value in areas.values())
    tasks = {}
    for template, areas in template_areas.items():
        graph = BeamGraph(geometry.nodes, geometry.edges,
                          {surface_id: Surface(surface_id, value) for surface_id, value in areas.items()})
        for start_index, (row, col) in enumerate(start_positions):
            task_id = f"{template}_r{row}_c{col}"
            metadata = dict(map_path=str(map_path), map_sha256=hashlib.sha256(map_path.read_bytes()).hexdigest(),
                            area_template=template, area_evidence="simulation_proxy" if explicit is None else "user_supplied_unverified",
                            area_description=descriptions[template] if explicit is None else area_description,
                            decision_mode=decision_mode, raw_cell_nodes=len(compressed.surfaces),
                            compressed_nodes=len(compressed.nodes),
                            observation_area_scale=float(observation_area_scale),
                            start_rc=[row, col], start_index=start_index, forced_starts=[list(position) for position in start_positions],
                            area_units="declared simulation area units" if explicit is None else "user-declared area units; calibration not inferred",
                            source_geometry="provided 2D passability grid; no implicit 3D connectivity")
            if area_path is not None:
                metadata.update(area_path=str(area_path), area_sha256=hashlib.sha256(area_path.read_bytes()).hexdigest())
            tasks[task_id] = TaskSpec(task_id, graph, grid, f"n:{row}:{col}", metadata)
    return tasks


def default_splits(tasks):
    """Training and validation share the two original-start training templates."""
    train = []
    for template in ("uniform", "weighted"):
        matches = [task.task_id for task in tasks.values()
                   if task.metadata.get("area_template") == template and task.metadata.get("start_index") == 0]
        if len(matches) != 1:
            raise ValueError("default split needs one original-start uniform and weighted task")
        train.extend(matches)
    return train, train.copy(), list(tasks)
