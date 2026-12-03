"""Fixed held-out beam networks for sparse links and area imbalance.

No route solver, training model, demonstration, or existing map is used.
All areas and dimensions are synthetic simulation assignments.  This module
only returns data; importing it never writes or trains anything.
"""
from __future__ import annotations

from hashlib import sha256
import json
from math import fsum, isclose
import random

from beam_maps import _adjacency, _canonical_grid, _reachable, _spaced_coordinates


def _build_stress(name, seed, columns, height, groups, mode, transverse_count):
    rng = random.Random(seed)
    cols = _spaced_coordinates(columns, rng, 3, 6)
    zone_ends = [round(index*columns/groups) for index in range(groups+1)]
    zones = [tuple(range(zone_ends[index], zone_ends[index+1])) for index in range(groups)]
    # Each compartment has complete longitudinal beams and one or two sparse
    # full-width local transverse beams.  A single member joins adjacent zones.
    levels = list(range(6, height-4, 5))
    segments = {}
    bridge_segments = set()
    width_rng = random.Random(seed+730000)

    def multiplier(row, col, zone):
        if mode == "zone_imbalance":
            return (.65, 3.4)[zone] if groups == 2 else (.55, 1.0, 4.0)[zone]
        if mode == "gradient":
            return .45+3.2*col/max(1, cols[-1])
        if mode == "hotspot":
            return 7.0 if zone == groups-1 and row >= height*.52 else .7
        raise ValueError(mode)

    def add_member(a, b, zone, *, bridge=False):
        dr, dc = int(b[0] > a[0]), int(b[1] > a[1])
        if bool(dr) == bool(dc):
            raise ValueError("Members must be axis aligned and increasing")
        width = width_rng.uniform(1.15, 1.8) if dr else width_rng.uniform(.8, 1.4)
        point = a
        while point != b:
            following = point[0]+dr, point[1]+dc
            pair = point, following
            if pair in segments:
                raise ValueError("Repeated declared member segment")
            center_row = (point[0]+following[0])/2
            center_col = (point[1]+following[1])/2
            segments[pair] = width*multiplier(center_row, center_col, zone)
            if bridge:
                bridge_segments.add(pair)
            point = following

    for zone_index, zone in enumerate(zones):
        for index in zone:
            add_member((0, cols[index]), (height-1, cols[index]), zone_index)
        # Disjoint row choices create staggered transverse members across zones.
        local_levels = sorted(rng.sample(levels, transverse_count))
        for row in local_levels:
            add_member((row, cols[zone[0]]), (row, cols[zone[-1]]), zone_index)
        # A few internal partial links give local loops without removing the
        # inter-compartment bottleneck; sparse_cross omits these extra members.
        if name != "stress_sparse_cross":
            spare = [row for row in levels if row not in local_levels]
            for row in rng.sample(spare, min(2, len(spare))):
                first = rng.choice(zone[:-1])
                last = min(first+rng.randint(1, 2), zone[-1])
                add_member((row, cols[first]), (row, cols[last]), zone_index)

    bridge_members = []
    for zone_index in range(groups-1):
        first, last = zones[zone_index][-1], zones[zone_index+1][0]
        row = rng.choice(levels)
        add_member((row, cols[first]), (row, cols[last]), zone_index, bridge=True)
        bridge_members.append({"row": row, "first_column": cols[first], "last_column": cols[last]})

    grid = [[1 for _ in range(cols[-1]+3)] for _ in range(height)]
    raw_areas = {}
    for (first, last), area in sorted(segments.items()):
        for point in (first, last):
            grid[point[0]][point[1]] = 0
            raw_areas[point] = raw_areas.get(point, 0.)+area/2
    adjacency = _adjacency(grid)
    actual = {tuple(sorted((point, neighbor))) for point, neighbors in adjacency.items() for neighbor in neighbors}
    if actual != set(segments):
        raise ValueError("Unintended raster links")
    if len(_reachable(adjacency, min(adjacency))) != len(adjacency):
        raise ValueError("Stress map must be connected")

    # Removing the interior of all declared bridges must reveal exactly the
    # declared compartments. This rejects accidental alternate connections.
    removed = {point for member in bridge_members
               for point in ((member["row"], col) for col in
                             range(member["first_column"]+1, member["last_column"]))}
    without_bridges = {point: tuple(q for q in neighbors if q not in removed)
                       for point, neighbors in adjacency.items() if point not in removed}
    unseen = set(without_bridges)
    components = 0
    while unseen:
        reached = _reachable(without_bridges, min(unseen))
        unseen.difference_update(reached)
        components += 1
    if components != groups:
        raise ValueError("Declared single-bridge compartment structure was not preserved")

    # Place starts at separated natural terminals, including opposite ends.
    terminals = sorted(point for point, neighbors in adjacency.items() if len(neighbors) == 1)
    selected = [terminals[rng.randrange(len(terminals))]]
    distances = [_reachable(adjacency, selected[0])]
    while len(selected) < 4:
        candidate = max((point for point in terminals if point not in selected),
                        key=lambda point: (min(distance[point] for distance in distances), point))
        selected.append(candidate)
        distances.append(_reachable(adjacency, candidate))

    count = len(raw_areas)
    average = fsum(raw_areas.values())/count
    weighted = {f"cell:{r}:{c}": area/average for (r, c), area in sorted(raw_areas.items())}
    uniform = dict.fromkeys(weighted, 1.)
    area_values = list(weighted.values())
    # Exact tree/loop metrics from the explicit unit-segment graph.
    natural_nodes = 0
    for point, neighbors in adjacency.items():
        if len(neighbors) != 2:
            natural_nodes += 1
        else:
            a, b = neighbors
            natural_nodes += int(a[0]+b[0] != 2*point[0] or a[1]+b[1] != 2*point[1])
    return {"name": name, "split": "test", "grid": grid,
            "starts": [list(point) for point in selected],
            "area_templates": {"templates": {"uniform": uniform, "weighted": weighted,
                                                "reweighted": dict(weighted), "striped": dict(uniform)}},
            "metadata": {"seed": seed, "target_cells": count, "grid_edges": len(segments),
                         "natural_topology_nodes": natural_nodes,
                         "independent_cycles": len(segments)-count+1,
                         "terminal_count": len(terminals), "compartments": groups,
                         "bridge_members": bridge_members,
                         "bridge_segment_count": len(bridge_segments),
                         "compartment_components_after_bridge_removal": components,
                         "full_transverse_members_per_compartment": transverse_count,
                         "weighted_min": min(area_values), "weighted_max": max(area_values),
                         "weighted_max_min_ratio": max(area_values)/min(area_values),
                         "area_pattern": mode,
                         "area_source": "Synthetic member width with compartment/position multipliers; half segment area to each endpoint; divided by mean target area",
                         "area_units": "normalized simulation area; not measured square metres",
                         "compatibility_aliases": {"reweighted": "weighted", "striped": "uniform"},
                         "guidance": "none; no route, checkpoint, demonstration, or historical map loaded"}}


def stress_maps() -> list[dict]:
    """Return four fresh, deterministic held-out networks, each 500–1000 cells."""
    specifications = (
        ("stress_bridge_two", 1261101, 14, 41, 2, "zone_imbalance", 2),
        ("stress_bridge_three", 1261102, 16, 45, 3, "zone_imbalance", 2),
        ("stress_sparse_cross", 1261103, 15, 44, 2, "gradient", 1),
        ("stress_area_hotspot", 1261104, 15, 43, 3, "hotspot", 2),
    )
    maps = [_build_stress(*specification) for specification in specifications]
    identities, names = set(), set()
    for item in maps:
        name, grid = item["name"], item["grid"]
        if item["split"] != "test" or name in names or not name.isascii():
            raise ValueError("Stress maps must have unique ASCII names and be test-only")
        names.add(name)
        adjacency = _adjacency(grid)
        if not 500 <= len(adjacency) <= 1000:
            raise ValueError(f"Unexpected stress target count for {name}: {len(adjacency)}")
        if any(type(value) is not int or value not in (0, 1) for row in grid for value in row):
            raise ValueError("Grid must use Python integer cells")
        starts = [tuple(point) for point in item["starts"]]
        if len(starts) != 4 or len(set(starts)) != 4 or any(len(adjacency[p]) != 1 for p in starts):
            raise ValueError("Require four distinct natural terminal starts")
        keys = {f"cell:{r}:{c}" for r, c in adjacency}
        for template in item["area_templates"]["templates"].values():
            if set(template) != keys or any(not 0 < value < float("inf") for value in template.values()):
                raise ValueError("Templates must positively cover every target")
            if not isclose(fsum(template.values()), len(keys), abs_tol=1e-9, rel_tol=1e-12):
                raise ValueError("Templates must be normalized to target count")
        identity = _canonical_grid(grid)
        if identity in identities:
            raise ValueError("Repeated stress geometry")
        identities.add(identity)
    return maps


if __name__ == "__main__":
    from beam_maps import generated_maps
    maps = stress_maps()
    encoded = json.dumps(maps, sort_keys=True, separators=(",", ":"))
    if encoded != json.dumps(stress_maps(), sort_keys=True, separators=(",", ":")):
        raise AssertionError("Stress generation is not deterministic")
    existing = {_canonical_grid(item["grid"]) for item in generated_maps()}
    if any(_canonical_grid(item["grid"]) in existing for item in maps):
        raise AssertionError("Stress graph duplicates an existing generated graph")
    print(json.dumps({"dataset_sha256": sha256(encoded.encode()).hexdigest(),
                      "original_generated_maps_distinct": True,
                      "maps": [{"name": item["name"], "shape": [len(item["grid"]), len(item["grid"][0])],
                                **item["metadata"]} for item in maps]}, indent=2))
