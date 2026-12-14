"""Pin the vectorised ``_mesh_diagnostics`` against the original loop (IBR-48)."""
from __future__ import annotations

import numpy as np
import pytest

from lrekit.geometry.export import _mesh_diagnostics, _revolve_surface


def old_mesh_diagnostics(triangles: list, weld_tolerance: float = 0.0) -> dict:
    """Measure topology, orientation, and enclosed volume of STL triangles.

    Vertices are first rounded to binary-STL ``float32`` precision so this
    checks the artifact that is actually written, not only the source arrays.
    ``weld_tolerance`` may be used when inspecting third-party meshes whose
    nominally shared vertices differ by a small numerical tolerance.
    """
    from collections import Counter

    edge_counts: Counter = Counter()
    edge_orientation: Counter = Counter()
    signed_volume = 0.0
    degenerate = 0

    def vertex_id(vertex):
        value = np.asarray(vertex, dtype=np.float32)
        if weld_tolerance > 0.0:
            return tuple(
                np.rint(value.astype(float) / weld_tolerance).astype(np.int64)
            )
        return tuple(value.tolist())

    for _normal, v1, v2, v3 in triangles:
        vertices = [
            np.asarray(vertex, dtype=np.float32).astype(float)
            for vertex in (v1, v2, v3)
        ]
        ids = [vertex_id(vertex) for vertex in vertices]
        area_vector = np.cross(vertices[1] - vertices[0],
                               vertices[2] - vertices[0])
        if len(set(ids)) < 3 or np.linalg.norm(area_vector) == 0.0:
            degenerate += 1
            continue
        signed_volume += (
            np.dot(vertices[0], np.cross(vertices[1], vertices[2])) / 6.0
        )
        for start, end in (
            (ids[0], ids[1]), (ids[1], ids[2]), (ids[2], ids[0])
        ):
            key = tuple(sorted((start, end)))
            edge_counts[key] += 1
            edge_orientation[key] += 1 if (start, end) == key else -1

    boundary = sum(count == 1 for count in edge_counts.values())
    nonmanifold = sum(count > 2 for count in edge_counts.values())
    inconsistent = sum(
        edge_counts[key] == 2 and orientation != 0
        for key, orientation in edge_orientation.items()
    )
    return {
        "triangle_count": len(triangles),
        "boundary_edge_count": boundary,
        "nonmanifold_edge_count": nonmanifold,
        "inconsistent_winding_edge_count": inconsistent,
        "degenerate_triangle_count": degenerate,
        "signed_volume_m3": float(signed_volume),
        "volume_m3": float(abs(signed_volume)),
        "watertight": (
            boundary == 0
            and nonmanifold == 0
            and inconsistent == 0
            and degenerate == 0
        ),
    }


def _tri(a, b, c):
    return (np.zeros(3), np.asarray(a, float), np.asarray(b, float),
            np.asarray(c, float))


def _tetra(flip=False):
    p = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    faces = [(0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)]
    if flip:
        faces = [(a, c, b) for a, b, c in faces]
    return [_tri(p[a], p[b], p[c]) for a, b, c in faces]


def _cube():
    v = np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)],
                 float)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
             (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    tris = []
    for a, b, c, d in quads:
        tris += [_tri(v[a], v[b], v[c]), _tri(v[a], v[c], v[d])]
    return tris


def _assert_same(new, ref):
    assert new.keys() == ref.keys()
    for k, val in ref.items():
        if isinstance(val, float):
            assert new[k] == pytest.approx(val, rel=1e-12, abs=1e-15), k
        else:
            assert new[k] == val and type(new[k]) is type(val), k


def test_tetra_analytic():
    d = _mesh_diagnostics(_tetra())
    assert d["triangle_count"] == 4
    assert d["boundary_edge_count"] == 0
    assert d["nonmanifold_edge_count"] == 0
    assert d["inconsistent_winding_edge_count"] == 0
    assert d["degenerate_triangle_count"] == 0
    assert d["volume_m3"] == pytest.approx(1.0 / 6.0)
    assert d["watertight"] is True
    flipped = _mesh_diagnostics(_tetra(flip=True))
    assert flipped["signed_volume_m3"] == pytest.approx(-d["signed_volume_m3"])


def test_cube_analytic():
    d = _mesh_diagnostics(_cube())
    assert d["triangle_count"] == 12
    assert d["volume_m3"] == pytest.approx(1.0)
    assert d["watertight"] is True


def test_open_mesh_and_defects():
    tris = _cube()[:-1]                      # remove one face triangle
    d = _mesh_diagnostics(tris)
    assert d["boundary_edge_count"] == 3 and not d["watertight"]
    bad = _tetra() + [_tri((0, 0, 0), (0, 0, 0), (1, 1, 1)),   # degenerate
                      _tri((0, 0, 0), (1, 0, 0), (2, 0, 0))]  # collinear
    d = _mesh_diagnostics(bad)
    assert d["degenerate_triangle_count"] == 2
    mixed = _tetra()
    mixed[0] = (mixed[0][0], mixed[0][1], mixed[0][3], mixed[0][2])
    assert _mesh_diagnostics(mixed)["inconsistent_winding_edge_count"] == 3
    extra = _tetra() + [_tri((0, 0, 0), (1, 0, 0), (0.5, -1, 0))]
    assert _mesh_diagnostics(extra)["nonmanifold_edge_count"] == 1


def _revolved():
    x = np.linspace(0.0, 1.0, 9)
    y = 0.2 + 0.1 * np.sin(3 * x)
    th = np.linspace(0, 2 * np.pi, 13)
    return _revolve_surface(x, y, th, 12)


@pytest.mark.parametrize("weld", [0.0, 1e-6])
@pytest.mark.parametrize("name", ["tetra", "flipped", "cube", "open", "bad",
                                  "empty", "revolved", "noisy"])
def test_matches_original_loop(name, weld):
    rng = np.random.default_rng(1)
    meshes = {
        "tetra": _tetra(), "flipped": _tetra(True), "cube": _cube(),
        "open": _cube()[:-2],
        "bad": _tetra() + [_tri((0, 0, 0), (0, 0, 0), (1, 1, 1))],
        "empty": [], "revolved": _revolved(),
        "noisy": [_tri(*rng.normal(size=(3, 3)) * 1e-3) for _ in range(40)],
    }
    tris = meshes[name]
    _assert_same(_mesh_diagnostics(tris, weld),
                 old_mesh_diagnostics(tris, weld))
