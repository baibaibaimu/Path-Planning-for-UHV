"""Geometry and area guards for the fixed local-beam-deletion experiment."""
import importlib
import numpy as np
import pytest


def helpers():
    return importlib.import_module("run_disturbance")


def ring():
    grid = np.ones((7, 9), dtype=np.uint8)
    grid[0, :] = grid[-1, :] = 0
    grid[:, 0] = grid[:, -1] = 0
    return grid


def test_longest_connected_beam_deletion_preserves_native_starts():
    module = helpers()
    original = ring()
    changed, selection = module.select_deletion(original, [(0, 0), (0, 8)])
    assert selection["length"] == 8
    assert selection["removed_count"] == 7
    assert len(module.components(changed)) == 1
    assert changed[0, 0] == changed[0, 8] == 0
    assert np.array_equal(original, ring())
    repeated, again = module.select_deletion(original, [(0, 0), (0, 8)])
    assert np.array_equal(changed, repeated) and selection == again


def test_bridge_only_geometry_is_rejected_instead_of_changing_rule():
    module = helpers()
    with pytest.raises(ValueError, match="No eligible"):
        module.select_deletion(np.zeros((1, 9), dtype=np.uint8), [(0, 0), (0, 8)])


def test_filtering_preserves_every_retained_area_without_renormalization():
    module = helpers()
    areas = {"templates": {name: {"cell:0:0": 2.5, "cell:0:1": .25, "cell:0:2": 3.}
                           for name in ("uniform", "weighted", "reweighted", "striped")}}
    filtered = module.filter_areas(areas, ["cell:0:1"])
    for name, mapping in filtered["templates"].items():
        assert mapping == {"cell:0:0": 2.5, "cell:0:2": 3.}
        assert areas["templates"][name]["cell:0:1"] == .25
