"""Fresh held-out topologies with shortest-path distances above sixty cells.

Only deterministic geometric generators are reused. No policy, checkpoint,
route solver, demonstration, or evaluation result is consulted. All areas are
normalized synthetic simulation areas, rather than measured square metres.
"""
from __future__ import annotations

from hashlib import sha256
import json
from math import fsum, isclose
from pathlib import Path

from beam_maps import _adjacency, _build, _canonical_grid, _reachable
from beam_finish_maps import _build_finish


def distance_maps() -> list[dict]:
    """Return four fixed test maps with four native terminal deployments each."""
    maps = [
        _build_finish("distance_chain_three", 1284101, 16, 44, 3, .55, False),
        _build_finish("distance_staggered_bridge", 1284102, 15, 46, 2, .60, True),
        _build("distance_irregular_loops", "test", 1284103, 9, 15, .48),
        _build("distance_sparse_long", "test", 1284104, 11, 14, .10),
    ]
    types = ("three compartments joined by a chain of single long bridges",
             "staggered longitudinal ends in two compartments with one bridge",
             "irregular vertical-biased beam lattice with many local loops",
             "elongated sparse transverse network with fewer local loops")
    identities, names = set(), set()
    for item, structure in zip(maps, types):
        name, grid = item["name"], item["grid"]
        if item["split"] != "test" or name in names or not name.isascii():
            raise ValueError("All distance maps must be unique ASCII-named test maps")
        names.add(name)
        if (not grid or not grid[0] or any(len(row) != len(grid[0]) for row in grid)
                or any(type(value) is not int or value not in (0, 1) for row in grid for value in row)):
            raise ValueError("Grid must be rectangular with Python integer 0/1 cells")
        adjacency = _adjacency(grid)
        if not 650 <= len(adjacency) <= 1000:
            raise ValueError(f"Distance map {name} has {len(adjacency)} cells, outside 650–1000")
        starts = [tuple(point) for point in item["starts"]]
        if len(starts) != 4 or len(set(starts)) != 4 or any(len(adjacency[p]) != 1 for p in starts):
            raise ValueError("Four distinct natural terminal starts are required")
        distance_checks = []
        for start in starts:
            distances = _reachable(adjacency, start)
            if len(distances) != len(adjacency):
                raise ValueError("All target cells must be reachable from every start")
            farthest = max(distances, key=lambda point: (distances[point], point))
            eccentricity = distances[farthest]
            if eccentricity <= 60:
                raise ValueError("Every deployment must have targets more than 60 graph units away")
            distance_checks.append({"start": list(start), "farthest_target": list(farthest),
                                    "shortest_graph_distance": eccentricity,
                                    "targets_farther_than_60": sum(value > 60 for value in distances.values()),
                                    "target_fraction_farther_than_60": sum(value > 60 for value in distances.values())/len(distances)})
        keys = {f"cell:{r}:{c}" for r, c in adjacency}
        templates = item["area_templates"]["templates"]
        if set(templates) != {"uniform", "weighted", "reweighted", "striped"}:
            raise ValueError("The four compatibility template labels are required")
        for values in templates.values():
            if set(values) != keys or any(not 0 < value < float("inf") for value in values.values()):
                raise ValueError("Areas must positively cover all target cells")
            if not isclose(fsum(values.values()), len(keys), abs_tol=1e-9, rel_tol=1e-12):
                raise ValueError("Each template must sum to the target-cell count")
        identity = _canonical_grid(grid)
        if identity in identities:
            raise ValueError("Repeated geometry in the distance holdout")
        identities.add(identity)
        longest = max(distance_checks, key=lambda row: row["shortest_graph_distance"])
        item["metadata"].update(
            structure_type=structure,
            distance_checks=distance_checks,
            graph_diameter_lower_bound=longest["shortest_graph_distance"],
            graph_diameter_lower_bound_witness={"first": longest["start"], "last": longest["farthest_target"]},
            distance_units="Unit raster-edge lengths summed along the shortest path; equivalent to compressed beam-edge length, not the number of node decisions",
            normalized_area_min=min(templates["weighted"].values()),
            normalized_area_max=max(templates["weighted"].values()),
            protocol="New fixed seeds selected solely by topology, size and graph distance; test-only holdout; not a checkpoint-selection set",
            guidance="none; no prior evaluation results, policy, checkpoint, route or demonstration loaded",
        )
    return maps


def _check_old_geometries(maps):
    """Read old geometry only; also reject reflected or rotated duplicates."""
    from beam_maps import generated_maps
    from beam_stress_maps import stress_maps
    from beam_finish_maps import finish_maps
    old_maps = generated_maps()+stress_maps()+finish_maps()
    identities = {_canonical_grid(item["grid"]) for item in old_maps}
    import sys
    base = Path(__file__).resolve().parent
    engine = base.parents[3]/"04-算法设计与实现/清扫臂覆盖训练工程_20261104"
    sys.path.insert(0, str(engine))
    from valve_rl.tasks import _read_grid
    archives = [base.parent/name/"map.json" for name in
                ("规则顶部梁网验证", "顶部梁网环境_局部加密", "顶部梁网环境_上下分区", "大规模阀厅验证")]
    archives.append(engine/"maps/valve_hall.yaml")
    for path in archives:
        if not path.is_file():
            raise FileNotFoundError(f"Required archived geometry missing: {path}")
        identities.add(_canonical_grid(_read_grid(path).tolist()))
    if any(_canonical_grid(item["grid"]) in identities for item in maps):
        raise AssertionError("A distance map duplicates a v1/v2/v3 geometry")
    return len(old_maps)+len(archives)


if __name__ == "__main__":
    maps = distance_maps()
    encoded = json.dumps(maps, sort_keys=True, separators=(",", ":"))
    if encoded != json.dumps(distance_maps(), sort_keys=True, separators=(",", ":")):
        raise AssertionError("Distance-map generation must be deterministic")
    checked = _check_old_geometries(maps)
    print(json.dumps({"dataset_sha256": sha256(encoded.encode()).hexdigest(),
                      "old_geometry_count_checked": checked, "old_geometry_duplicates": False,
                      "maps": [{"name": item["name"], "shape": [len(item["grid"]), len(item["grid"][0])],
                                "target_cells": item["metadata"]["target_cells"],
                                "natural_nodes": item["metadata"]["natural_topology_nodes"],
                                "cycles": item["metadata"]["independent_cycles"],
                                "structure_type": item["metadata"]["structure_type"],
                                "graph_diameter_lower_bound": item["metadata"]["graph_diameter_lower_bound"],
                                "distance_checks": item["metadata"]["distance_checks"]} for item in maps]}, indent=2))
