"""Reproducible synthetic beam networks, without route or policy guidance.

``generated_maps()`` returns ordinary Python/JSON data.  Geometry and exposed
face widths are simulation assignments, not reconstructed CAD measurements.
The three data splits use independent fixed seeds.  Historical archived maps
are deliberately not read by this module.
"""
from __future__ import annotations

from collections import Counter, deque
from hashlib import sha256
import json
from math import fsum, isclose
import random


def _adjacency(grid):
    cells = {(r, c) for r, row in enumerate(grid) for c, value in enumerate(row) if value == 0}
    return {p: tuple(q for q in ((p[0]-1, p[1]), (p[0]+1, p[1]),
                                (p[0], p[1]-1), (p[0], p[1]+1)) if q in cells)
            for p in sorted(cells)}


def _reachable(adjacency, start):
    distances = {start: 0}
    pending = deque([start])
    while pending:
        point = pending.popleft()
        for neighbor in adjacency[point]:
            if neighbor not in distances:
                distances[neighbor] = distances[point] + 1
                pending.append(neighbor)
    return distances


def _canonical_grid(grid):
    """Identify repeated rasters even after reflection, rotation, or padding."""
    free = [(r, c) for r, row in enumerate(grid) for c, value in enumerate(row) if value == 0]
    r0, r1 = min(r for r, _ in free), max(r for r, _ in free)
    c0, c1 = min(c for _, c in free), max(c for _, c in free)
    base = tuple(tuple(row[c0:c1+1]) for row in grid[r0:r1+1])
    versions = []
    for candidate in (base, tuple(zip(*base))):
        for vertical in (candidate, candidate[::-1]):
            for horizontal in (vertical, tuple(row[::-1] for row in vertical)):
                versions.append(json.dumps(horizontal, separators=(",", ":")))
    return min(versions)


def _spaced_coordinates(count, rng, low, high):
    coordinates = [2]
    for _ in range(count-1):
        coordinates.append(coordinates[-1] + rng.randint(low, high))
    return coordinates


def _build(name, split, seed, levels, columns, cross_probability):
    rng = random.Random(seed)
    row_stations = _spaced_coordinates(levels, rng, 3, 5)
    col_stations = _spaced_coordinates(columns, rng, 3, 6)
    vertices = [(r, c) for r in range(levels) for c in range(columns)]
    candidates = []
    for r, c in vertices:
        if r+1 < levels:
            candidates.append(((r, c), (r+1, c), "longitudinal"))
        if c+1 < columns:
            candidates.append(((r, c), (r, c+1), "transverse"))

    # A vertical-biased spanning tree supplies connected structural bays.
    # Random additional members introduce independently varying local cycles.
    parent = {p: p for p in vertices}

    def find(point):
        while point != parent[point]:
            parent[point] = parent[parent[point]]
            point = parent[point]
        return point

    priority = [(rng.random() + (.55 if kind == "transverse" else 0.), a, b, kind)
                for a, b, kind in candidates]
    chosen = set()
    for _, a, b, kind in sorted(priority):
        first, last = find(a), find(b)
        if first != last:
            parent[first] = last
            chosen.add((a, b, kind))
    for member in candidates:
        probability = .70 if member[2] == "longitudinal" else cross_probability
        if member not in chosen and rng.random() < probability:
            chosen.add(member)

    # These are actual free-end beam extensions, not artificial decision nodes.
    extensions = []
    top_columns = rng.sample(range(columns), min(columns, max(2, columns//2)))
    bottom_columns = rng.sample(range(columns), min(columns, max(2, columns//2)))
    for c in top_columns:
        extensions.append(((0, col_stations[c]), (row_stations[0], col_stations[c]), "terminal"))
    for c in bottom_columns:
        extensions.append(((row_stations[-1], col_stations[c]),
                           (row_stations[-1]+2, col_stations[c]), "terminal"))
    # Side branches make terminal positions vary beyond the top and bottom.
    for r in rng.sample(range(levels), min(2, levels)):
        if rng.random() < .75:
            extensions.append(((row_stations[r], 0), (row_stations[r], col_stations[0]), "terminal"))
    for r in rng.sample(range(levels), min(2, levels)):
        if rng.random() < .75:
            extensions.append(((row_stations[r], col_stations[-1]),
                               (row_stations[r], col_stations[-1]+2), "terminal"))

    segments = {}

    def add_member(first, last, kind):
        dr = (last[0] > first[0]) - (last[0] < first[0])
        dc = (last[1] > first[1]) - (last[1] < first[1])
        if bool(dr) == bool(dc):
            raise ValueError("Members must be horizontal or vertical")
        width = rng.uniform(1.15, 1.95) if dr else rng.uniform(.8, 1.6)
        if kind == "terminal":
            width *= .8
        point = first
        while point != last:
            following = (point[0]+dr, point[1]+dc)
            pair = tuple(sorted((point, following)))
            if pair in segments:
                raise ValueError("Duplicate declared beam segment")
            segments[pair] = width
            point = following

    for a, b, kind in sorted(chosen):
        add_member((row_stations[a[0]], col_stations[a[1]]),
                   (row_stations[b[0]], col_stations[b[1]]), kind)
    for first, last, kind in extensions:
        add_member(first, last, kind)

    rows, cols = row_stations[-1]+3, col_stations[-1]+3
    grid = [[1 for _ in range(cols)] for _ in range(rows)]
    raw_areas = {}
    for (first, last), area in sorted(segments.items()):
        for point in (first, last):
            grid[point[0]][point[1]] = 0
            raw_areas[point] = raw_areas.get(point, 0.) + area/2
    adjacency = _adjacency(grid)
    actual_segments = {tuple(sorted((point, other))) for point, neighbors in adjacency.items()
                       for other in neighbors}
    if actual_segments != set(segments):
        raise ValueError("Raster adjacency must match the explicitly declared members")
    if len(_reachable(adjacency, min(adjacency))) != len(adjacency):
        raise ValueError("Disconnected generated graph")

    terminals = sorted(p for p, neighbors in adjacency.items() if len(neighbors) == 1)
    if len(terminals) < 4:
        raise ValueError("Four natural terminal starts are required")
    # Spatially spread deterministic starts, with no graph subdivision.
    selected = [terminals[rng.randrange(len(terminals))]]
    distance_maps = [_reachable(adjacency, selected[0])]
    while len(selected) < 4:
        candidate = max((p for p in terminals if p not in selected),
                        key=lambda p: (min(distances[p] for distances in distance_maps), p))
        selected.append(candidate)
        distance_maps.append(_reachable(adjacency, candidate))

    target_count = len(raw_areas)
    mean_area = fsum(raw_areas.values())/target_count
    weighted = {f"cell:{r}:{c}": area/mean_area for (r, c), area in sorted(raw_areas.items())}
    uniform = dict.fromkeys(weighted, 1.)
    # The legacy loader requires four labels; these are two explicit aliases,
    # not four independent experimental tasks.
    templates = {"uniform": uniform, "weighted": weighted,
                 "reweighted": dict(weighted), "striped": dict(uniform)}
    key_nodes = []
    for point, neighbors in adjacency.items():
        if len(neighbors) != 2:
            key_nodes.append(point)
        else:
            a, b = neighbors
            if a[0]+b[0] != 2*point[0] or a[1]+b[1] != 2*point[1]:
                key_nodes.append(point)
    grid_edges = len(segments)
    return {"name": name, "split": split, "grid": grid,
            "starts": [list(point) for point in selected],
            "area_templates": {"templates": templates},
            "metadata": {"seed": seed, "macro_levels": levels, "macro_columns": columns,
                         "row_stations": row_stations, "column_stations": col_stations,
                         "target_cells": target_count, "grid_edges": grid_edges,
                         "natural_topology_nodes": len(key_nodes),
                         "independent_cycles": grid_edges-target_count+1,
                         "terminal_count": len(terminals),
                         "area_source": "Synthetic segment length times assigned effective face width, half to each endpoint, divided by mean target area",
                         "area_units": "normalized simulation area; not measured square metres",
                         "compatibility_aliases": {"reweighted": "weighted", "striped": "uniform"},
                         "guidance": "none; no routes, policies, or historical maps loaded"}}


def validate_maps(maps):
    """Validate data splits, exact target identities, starts, and uniqueness."""
    counts = Counter(item["split"] for item in maps)
    if counts != {"train": 22, "development": 6, "test": 4}:
        raise ValueError(f"Unexpected split sizes: {dict(counts)}")
    names, canonical = set(), set()
    for item in maps:
        name = item["name"]
        if not name.isascii() or not name.replace("_", "").isalnum() or name in names:
            raise ValueError("Names must be unique ASCII identifiers")
        names.add(name)
        grid = item["grid"]
        if not grid or not grid[0] or any(len(row) != len(grid[0]) for row in grid):
            raise ValueError("Grid must be a nonempty rectangle")
        if any(type(value) is not int or value not in (0, 1) for row in grid for value in row):
            raise ValueError("Grid cells must be Python integers 0 or 1")
        adjacency = _adjacency(grid)
        if len(_reachable(adjacency, min(adjacency))) != len(adjacency):
            raise ValueError("All targets must be connected")
        starts = [tuple(point) for point in item["starts"]]
        if not 3 <= len(starts) <= 5 or len(set(starts)) != len(starts):
            raise ValueError("Require three to five distinct starts")
        if any(point not in adjacency or len(adjacency[point]) != 1 for point in starts):
            raise ValueError("Starts must be natural beam terminals")
        keys = {f"cell:{r}:{c}" for r, c in adjacency}
        templates = item["area_templates"]["templates"]
        if set(templates) != {"uniform", "weighted", "reweighted", "striped"}:
            raise ValueError("Four compatibility template labels are required")
        for values in templates.values():
            if set(values) != keys or any(not (0 < value < float("inf")) for value in values.values()):
                raise ValueError("Areas must positively cover exactly the target cells")
            if not isclose(fsum(values.values()), len(keys), abs_tol=1e-9, rel_tol=1e-12):
                raise ValueError("Each area template must sum to the target count")
        identity = _canonical_grid(grid)
        if identity in canonical:
            raise ValueError("Repeated geometry across generated maps")
        canonical.add(identity)
    return dict(counts)


def generated_maps() -> list[dict]:
    """Return the fixed 22/6/4 map split; no global random state is consumed."""
    specifications = []
    for index in range(18):
        if index < 6:
            levels, columns = 3+(index % 2), 4+(index % 3)
        elif index < 14:
            levels, columns = 4+(index % 2), 6+(index % 3)
        else:
            levels, columns = 6+(index % 2), 9+(index % 3)
        specifications.append((f"train_{index:02d}", "train", 71000+index,
                               levels, columns, (.12, .30, .48)[index % 3]))
    for split, prefix, shapes in (
        ("development", 81000, ((3, 5), (4, 7), (5, 9), (6, 10))),
        ("test", 91000, ((4, 5), (5, 7), (6, 9), (7, 11))),
    ):
        for index, (levels, columns) in enumerate(shapes):
            specifications.append((f"{split}_{index:02d}", split, prefix+index,
                                   levels, columns, (.18, .38, .55, .25)[index]))
    # Preserve the original 26 maps exactly while adding independent large
    # training/development layouts near the historical benchmark scale.
    specifications.extend((
        ("train_18", "train", 72018, 8, 13, .38),
        ("train_19", "train", 72019, 8, 14, .50),
        ("train_20", "train", 72020, 9, 15, .48),
        ("train_21", "train", 72021, 10, 15, .38),
        ("development_04", "development", 82004, 8, 13, .40),
        ("development_05", "development", 82005, 8, 14, .40),
    ))
    maps = [_build(*specification) for specification in specifications]
    for item in maps:
        if item["name"] in {"train_18", "train_19", "train_20", "train_21"}:
            if not 550 <= item["metadata"]["target_cells"] <= 1000:
                raise ValueError("Large training maps must contain 550 to 1000 targets")
        if item["name"] in {"development_04", "development_05"}:
            if not 500 <= item["metadata"]["target_cells"] <= 800:
                raise ValueError("Large development maps must contain 500 to 800 targets")
    validate_maps(maps)
    return maps


if __name__ == "__main__":
    maps = generated_maps()
    # A second complete generation checks determinism and returns fresh objects.
    encoded = json.dumps(maps, sort_keys=True, separators=(",", ":"))
    repeated = json.dumps(generated_maps(), sort_keys=True, separators=(",", ":"))
    if encoded != repeated:
        raise AssertionError("Map generation is not deterministic")
    print(json.dumps({"splits": validate_maps(maps),
                      "dataset_sha256": sha256(encoded.encode()).hexdigest(),
                      "maps": [{"name": item["name"], "shape": [len(item["grid"]), len(item["grid"][0])],
                                **{key: item["metadata"][key] for key in
                                   ("target_cells", "natural_topology_nodes", "independent_cycles", "terminal_count")}}
                               for item in maps]}, indent=2))
