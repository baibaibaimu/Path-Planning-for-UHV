"""Fresh held-out completion tasks with small-area branch tips and bridges.

The protocol fixes geometry/area seeds before any policy is evaluated.  No
evaluation results, model weights, solved routes, or demonstrations are read.
Dimensions, exposed widths, and areas are simulation assignments, not CAD data.
"""
from __future__ import annotations

from hashlib import sha256
import json
from math import fsum, isclose
from pathlib import Path
import random

from beam_maps import _adjacency, _canonical_grid, _reachable


def _build_finish(name, seed, columns, height, groups, low_width, staggered):
    rng = random.Random(seed)
    zone_breaks = [round(index*columns/groups) for index in range(groups+1)]
    zones = [list(range(zone_breaks[i], zone_breaks[i+1])) for i in range(groups)]
    col_stations = [5]
    for index in range(1, columns):
        col_stations.append(col_stations[-1]+rng.randint(9, 13) if index in zone_breaks[1:-1]
                            else col_stations[-1]+rng.randint(4, 6))
    zone_factors = [rng.uniform(.75, 1.5) for _ in zones]
    row_levels = list(range(7, height-5, 6))
    branch_rows = list(range(10, height-5, 6))
    segments, members, low_members, bridge_members = {}, [], [], []

    def add_member(a, b, width, kind, zone):
        dr = (b[0] > a[0])-(b[0] < a[0])
        dc = (b[1] > a[1])-(b[1] < a[1])
        if bool(dr) == bool(dc):
            raise ValueError("A member must be axis aligned")
        point = a
        cells = [point]
        while point != b:
            following = point[0]+dr, point[1]+dc
            pair = tuple(sorted((point, following)))
            if pair in segments:
                raise ValueError("Repeated structural segment")
            segments[pair] = width
            cells.append(following)
            point = following
        member = {"first": list(a), "last": list(b), "length_cells": len(cells)-1,
                  "kind": kind, "zone": zone, "assigned_width": width}
        members.append(member)
        if kind == "low_area_terminal":
            low_members.append({**member, "tip": list(b),
                                "surface_ids": [f"cell:{r}:{c}" for r, c in cells[1:]]})
        if kind == "partition_bridge":
            bridge_members.append(member)

    for zone_index, zone in enumerate(zones):
        factor = zone_factors[zone_index]
        for index in zone:
            first = rng.randint(0, 3) if staggered else 0
            last = height-1-rng.randint(0, 3) if staggered else height-1
            add_member((first, col_stations[index]), (last, col_stations[index]),
                       rng.uniform(1.05, 1.65)*factor, "longitudinal", zone_index)
        chosen_rows = sorted(rng.sample(row_levels, 2))
        for row in chosen_rows:
            add_member((row, col_stations[zone[0]]), (row, col_stations[zone[-1]]),
                       rng.uniform(.85, 1.35)*factor, "local_transverse", zone_index)
        spare_rows = [row for row in row_levels if row not in chosen_rows]
        row = rng.choice(spare_rows)
        first = rng.choice(zone[:-1])
        last = min(first+rng.randint(1, 2), zone[-1])
        add_member((row, col_stations[first]), (row, col_stations[last]),
                   rng.uniform(.85, 1.35)*factor, "partial_transverse", zone_index)

    for index in range(groups-1):
        row = rng.choice(row_levels)
        a, b = zones[index][-1], zones[index+1][0]
        add_member((row, col_stations[a]), (row, col_stations[b]),
                   rng.uniform(1.0, 1.4)*(zone_factors[index]+zone_factors[index+1])/2,
                   "partition_bridge", index)

    # The tips lie 3–4 cells from the supporting longitudinal beam, beyond the
    # two-cell lateral footprint of simply passing along that main beam.  Branch
    # rows are three cells away from every transverse level, so neighboring
    # cross members do not sweep these tips from a parallel pass either.
    left_rows = rng.sample(branch_rows, 2)
    right_rows = rng.sample(branch_rows, 2)
    for side, rows in (("left", left_rows), ("right", right_rows)):
        index, sign, zone = (0, -1, 0) if side == "left" else (columns-1, 1, groups-1)
        for row in rows:
            length = rng.randint(3, 4)
            a = row, col_stations[index]
            b = row, col_stations[index]+sign*length
            add_member(a, b, low_width*rng.uniform(.9, 1.1), "low_area_terminal", zone)
    # Extra short tips face the empty corridor on each side of a bridge. Their
    # different rows prevent the two stubs from introducing an alternate link.
    for index in range(groups-1):
        rows = rng.sample(branch_rows, 2)
        for row, column_index, sign, zone in (
            (rows[0], zones[index][-1], 1, index),
            (rows[1], zones[index+1][0], -1, index+1),
        ):
            length = rng.randint(3, 4)
            add_member((row, col_stations[column_index]),
                       (row, col_stations[column_index]+sign*length),
                       low_width*rng.uniform(.9, 1.1), "low_area_terminal", zone)

    raw_areas = {}
    for (a, b), area in sorted(segments.items()):
        for point in (a, b):
            raw_areas[point] = raw_areas.get(point, 0.)+area/2
    grid = [[1 for _ in range(col_stations[-1]+6)] for _ in range(height)]
    for row, col in raw_areas:
        grid[row][col] = 0
    adjacency = _adjacency(grid)
    actual = {tuple(sorted((p, q))) for p, neighbors in adjacency.items() for q in neighbors}
    if actual != set(segments) or len(_reachable(adjacency, min(adjacency))) != len(adjacency):
        raise ValueError("Generated raster must have exactly the connected declared links")

    bridge_interiors = set()
    for bridge in bridge_members:
        row = bridge["first"][0]
        bridge_interiors.update((row, col) for col in range(bridge["first"][1]+1, bridge["last"][1]))
    cut = {point: tuple(q for q in neighbors if q not in bridge_interiors)
           for point, neighbors in adjacency.items() if point not in bridge_interiors}
    unseen, components = set(cut), 0
    while unseen:
        unseen.difference_update(_reachable(cut, min(unseen)))
        components += 1
    if components != groups:
        raise ValueError("Each compartment must connect only through its declared bridge")

    terminals = sorted(point for point, neighbors in adjacency.items() if len(neighbors) == 1)
    # Include a low-area tip as one deployment condition, then select spatially
    # separated native terminals without adding forced graph subdivision.
    selected = [tuple(low_members[rng.randrange(len(low_members))]["tip"])]
    distances = [_reachable(adjacency, selected[0])]
    while len(selected) < 4:
        candidate = max((point for point in terminals if point not in selected),
                        key=lambda point: (min(distance[point] for distance in distances), point))
        selected.append(candidate)
        distances.append(_reachable(adjacency, candidate))

    count = len(raw_areas)
    area_mean = fsum(raw_areas.values())/count
    weighted = {f"cell:{r}:{c}": area/area_mean for (r, c), area in sorted(raw_areas.items())}
    uniform = dict.fromkeys(weighted, 1.)
    low_ids = sorted({sid for member in low_members for sid in member["surface_ids"]})
    tip_ids = [f"cell:{member['tip'][0]}:{member['tip'][1]}" for member in low_members]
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
                         "compartment_components_after_bridge_removal": components,
                         "low_area_terminal_members": low_members,
                         "low_area_terminal_surface_ids": low_ids,
                         "low_area_terminal_cell_count": len(low_ids),
                         "low_area_terminal_area_fraction": fsum(weighted[sid] for sid in low_ids)/count,
                         "low_area_tip_weights": [weighted[sid] for sid in tip_ids],
                         "weighted_min": min(weighted.values()), "weighted_max": max(weighted.values()),
                         "zone_width_factors": zone_factors, "nominal_low_member_width": low_width,
                         "staggered_longitudinal_ends": staggered,
                         "area_source": "Synthetic unit beam segments times assigned exposed width; half to each endpoint; normalized by mean target-cell area",
                         "area_units": "normalized simulation area; not measured square metres",
                         "compatibility_aliases": {"reweighted": "weighted", "striped": "uniform"},
                         "protocol": "Fresh geometry/area seeds fixed before evaluation; final held-out completion check; never a checkpoint-selection set",
                         "guidance": "none; no route, model, demonstration, or prior evaluation loaded"}}


def finish_maps() -> list[dict]:
    """Return four reproducible, previously unused held-out completion maps."""
    specifications = (
        ("finish_low_spur_two", 1273101, 13, 43, 2, .10, False),
        ("finish_bridge_three", 1273102, 15, 46, 3, .12, False),
        ("finish_staggered_two", 1273103, 14, 45, 2, .09, True),
        ("finish_long_bridge", 1273104, 16, 48, 2, .08, True),
    )
    maps = [_build_finish(*specification) for specification in specifications]
    identities = set()
    for item in maps:
        adjacency = _adjacency(item["grid"])
        starts = [tuple(point) for point in item["starts"]]
        if item["split"] != "test" or not 500 <= len(adjacency) <= 1000:
            raise ValueError("Completion maps must be test-only and have 500–1000 cells")
        if len(starts) != 4 or len(set(starts)) != 4 or any(len(adjacency[point]) != 1 for point in starts):
            raise ValueError("Four natural terminal starts are required")
        keys = {f"cell:{r}:{c}" for r, c in adjacency}
        for template in item["area_templates"]["templates"].values():
            if set(template) != keys or any(not 0 < value < float("inf") for value in template.values()):
                raise ValueError("Areas must positively cover exactly the target cells")
            if not isclose(fsum(template.values()), len(keys), abs_tol=1e-9, rel_tol=1e-12):
                raise ValueError("All area templates must sum to the target count")
        for member in item["metadata"]["low_area_terminal_members"]:
            if member["length_cells"] < 3 or len(adjacency[tuple(member["tip"])]) != 1:
                raise ValueError("Low-area tips must be natural ends beyond a two-cell side sweep")
        identity = _canonical_grid(item["grid"])
        if identity in identities:
            raise ValueError("Repeated completion map geometry")
        identities.add(identity)
    return maps


if __name__ == "__main__":
    from beam_maps import generated_maps
    from beam_stress_maps import stress_maps
    maps = finish_maps()
    encoded = json.dumps(maps, sort_keys=True, separators=(",", ":"))
    if encoded != json.dumps(finish_maps(), sort_keys=True, separators=(",", ":")):
        raise AssertionError("Completion-map generation must be reproducible")
    old = generated_maps()+stress_maps()
    existing = {_canonical_grid(item["grid"]) for item in old}
    # Check the original/extended archived geometries as well, without reading
    # any previous policy results or checkpoints.
    import sys
    base = Path(__file__).resolve().parent
    engine = base.parents[3]/"04-算法设计与实现/清扫臂覆盖训练工程_20261104"
    sys.path.insert(0, str(engine))
    from valve_rl.tasks import _read_grid
    archive_paths = [base.parent/name/"map.json" for name in
                     ("规则顶部梁网验证", "顶部梁网环境_局部加密", "顶部梁网环境_上下分区", "大规模阀厅验证")]
    archive_paths.append(engine/"maps/valve_hall.yaml")
    for path in archive_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Archived geometry missing: {path}")
        existing.add(_canonical_grid(_read_grid(path).tolist()))
    if any(_canonical_grid(item["grid"]) in existing for item in maps):
        raise AssertionError("New geometry duplicates a previously available map")
    report_keys = ("target_cells", "natural_topology_nodes", "independent_cycles", "compartments",
                   "low_area_terminal_cell_count", "low_area_terminal_area_fraction", "weighted_min", "weighted_max")
    print(json.dumps({"dataset_sha256": sha256(encoded.encode()).hexdigest(),
                      "old_geometry_count_checked": len(old)+len(archive_paths),
                      "old_geometry_duplicates": False,
                      "maps": [{"name": item["name"], "shape": [len(item["grid"]), len(item["grid"][0])],
                                "starts": item["starts"], **{key: item["metadata"][key] for key in report_keys}}
                               for item in maps]}, indent=2))
