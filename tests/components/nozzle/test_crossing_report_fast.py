"""IBR-53 W1 (S2): the vectorised crossing audit keeps the reference verdicts.

``variational._link_crossing_report`` is a sweep-line/vectorised rewrite of
the historical O(S^2) loop, which is kept verbatim as
``_link_crossing_report_reference``.  The contract is equality of
``(count, samples)``.  The only documented exception is sign noise of the
reference's floating-point orientation test between segments whose closed
bounding boxes are disjoint (exactly or nearly collinear inputs with
non-representable coordinates): those pairs cannot cross, the new check
does not report them, and every pair the new check reports is a reference
pair.
"""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

import lrekit.components.nozzle.solvers.variational as rv
from lrekit.components.nozzle.geometry import bell_nozzle_contour
from lrekit.components.nozzle.solvers.moc import _make_point, solve_flowfield
from lrekit.components.nozzle.solvers.wall import SplineWall

GAMMA = 1.2
OPTION_SETS = (
    {},
    {"cross_family_only": True},
    {"max_row_gap": 1},
    {"max_row_gap": 0, "endpoint_tol": 1e-3},
    {"endpoint_tol": 0.0},
)


def _pt(x: float, r: float):
    return _make_point(float(x), float(r), 0.1, 2.0, GAMMA)


def _random_links(rng: np.random.Generator, mode: str) -> list[rv.MOCNetLink]:
    n_seg = int(rng.integers(2, 60))
    if mode == "random":
        pool = [_pt(rng.random(), rng.random()) for _ in range(n_seg)]
    elif mode == "dyadic_grid":
        # Exactly representable coordinates: orientation signs are exact, so
        # collinear, touching and T-junction cases are true degeneracies.
        pool = [_pt(rng.integers(0, 16) / 8.0, rng.integers(0, 16) / 8.0)
                for _ in range(n_seg)]
    elif mode == "dyadic_collinear":
        t = rng.integers(0, 64, size=n_seg)
        pool = [_pt(0.25 + ti / 16.0, 0.5 + 3.0 * ti / 16.0) for ti in t]
    elif mode == "duplicates":
        pool = [_pt(rng.random(), rng.random()) for _ in range(max(2, n_seg // 3))]
    else:  # pragma: no cover - test helper misuse
        raise ValueError(mode)
    links = []
    for k in range(n_seg):
        a = pool[int(rng.integers(0, len(pool)))]
        b = pool[int(rng.integers(0, len(pool)))]
        if mode == "duplicates" and rng.random() < 0.4:
            # Distinct object at the same coordinates (shared-endpoint skip
            # by distance) or the identical object (skip by identity).
            b = _pt(a.x, a.r) if rng.random() < 0.5 else a
        links.append(rv.MOCNetLink(
            row=int(rng.integers(0, 6)),
            family="cplus" if rng.random() < 0.5 else "cminus",
            role="interior", parent=a, child=b,
            parent_index=k, child_index=k + 1,
        ))
    return links


@pytest.mark.parametrize("mode", ["random", "dyadic_grid", "dyadic_collinear", "duplicates"])
def test_fast_crossing_report_equals_reference_on_seeded_random_nets(mode):
    rng = np.random.default_rng({"random": 11, "dyadic_grid": 12,
                                 "dyadic_collinear": 13, "duplicates": 14}[mode])
    n_compared = 0
    for _ in range(60):
        links = _random_links(rng, mode)
        for kw in OPTION_SETS:
            ref = rv._link_crossing_report_reference(links, sample_limit=5, **kw)
            new = rv._link_crossing_report(links, sample_limit=5, **kw)
            assert new == ref, (mode, kw)
            n_compared += 1
    assert n_compared == 300


def _reference_pairs(links, **kw) -> set[tuple[int, int]]:
    """Pairs (i, j) in the reference's kept-segment indexing that it counts."""
    kept = [s for s in links if math.hypot(s.child.x - s.parent.x,
                                           s.child.r - s.parent.r) > 1e-14]
    out = set()
    for i in range(len(kept)):
        for j in range(i + 1, len(kept)):
            if rv._links_share_endpoint(kept[i], kept[j]):
                continue
            if kw.get("cross_family_only") and kept[i].family == kept[j].family:
                continue
            gap = kw.get("max_row_gap")
            if gap is not None and abs(kept[i].row - kept[j].row) > gap:
                continue
            a = np.array([kept[i].parent.x, kept[i].parent.r])
            b = np.array([kept[i].child.x, kept[i].child.r])
            c = np.array([kept[j].parent.x, kept[j].parent.r])
            d = np.array([kept[j].child.x, kept[j].child.r])
            if rv._segments_intersect(a, b, c, d):
                out.add((i, j, bool(
                    max(a[0], b[0]) < min(c[0], d[0])
                    or max(c[0], d[0]) < min(a[0], b[0])
                    or max(a[1], b[1]) < min(c[1], d[1])
                    or max(c[1], d[1]) < min(a[1], b[1])
                )))
    return out


def test_non_representable_collinear_differences_are_reference_sign_noise():
    """Documented exception: the reference counts orientation sign noise
    between collinear segments with disjoint boxes; the new check never
    reports a pair the reference does not, and the reference's extra pairs
    all have disjoint bounding boxes (geometrically impossible crossings)."""
    rng = np.random.default_rng(2026)
    n_extra = 0
    for _ in range(40):
        t = rng.random(int(rng.integers(5, 40))) * 10.0
        pool = [_pt(0.1 + 0.3 * ti, 0.2 + 0.7 * ti) for ti in t]
        links = [rv.MOCNetLink(row=0, family="cminus", role="interior",
                               parent=pool[int(rng.integers(0, len(pool)))],
                               child=pool[int(rng.integers(0, len(pool)))],
                               parent_index=k, child_index=k + 1)
                 for k in range(len(pool))]
        ref_count, _ = rv._link_crossing_report_reference(links, endpoint_tol=0.0)
        new_count, _ = rv._link_crossing_report(links, endpoint_tol=0.0)
        pairs = _reference_pairs(links)
        disjoint = sum(1 for p in pairs if p[2])
        assert ref_count == len(pairs)
        assert new_count == ref_count - disjoint
        n_extra += disjoint
    assert n_extra >= 1  # the exception is exercised, not vacuous


def _bezier_wall(theta_n_deg=None, theta_e_deg=None):
    c = bell_nozzle_contour(Rt=0.02, epsilon=10.0, length_pct=80.0, gamma=1.2,
                            theta_n_deg=theta_n_deg, theta_e_deg=theta_e_deg)
    xb, yb = np.asarray(c["x_bell"]), np.asarray(c["y_bell"])
    return SplineWall(xb, yb, slope_start=math.tan(math.radians(c["theta_n"])),
                      slope_end=math.tan(math.radians(c["theta_e"])))


def _perturbed(segs, rng, fraction=0.08, scale=0.6):
    """Move a fraction of the net's nodes by up to ``scale`` x the median
    link length (shared nodes stay shared), creating genuine crossings in a
    net with real MOC structure."""
    med = float(np.median([math.hypot(s.child.x - s.parent.x, s.child.r - s.parent.r)
                           for s in segs]))
    moved: dict[int, object] = {}

    def node(p):
        key = id(p)
        if key not in moved:
            if rng.random() < fraction:
                dx, dr = (rng.random(2) - 0.5) * 2.0 * scale * med
                moved[key] = _make_point(p.x + dx, p.r + dr, p.theta, p.M, 1.2)
            else:
                moved[key] = p
        return moved[key]

    return [rv.MOCNetLink(row=s.row, family=s.family, role=s.role,
                          parent=node(s.parent), child=node(s.child),
                          parent_index=s.parent_index, child_index=s.child_index)
            for s in segs]


@pytest.mark.parametrize(("theta_n_deg", "theta_e_deg"), [(None, None), (30.0, 15.5)])
def test_fast_crossing_report_equals_reference_on_bounded_nets(theta_n_deg, theta_e_deg):
    """Real marched nets (the chart Bezier and the pinned 30/15.5 wall), as
    marched (clean) and with perturbed nodes (many crossings)."""
    wall = _bezier_wall(theta_n_deg, theta_e_deg)
    res = solve_flowfield(0.02, 10.0, 1.2, wall, n_char=10, dtheta_limit_deg=2.0,
                          mass_tol=0.05)
    segs = rv.characteristic_net_segments(res["rows"])
    assert len(segs) > 500
    noisy = _perturbed(segs, np.random.default_rng(7))
    n_crossings = 0
    for links in (segs, noisy):
        for kw in ({}, {"max_row_gap": 1, "endpoint_tol": 1e-6}):
            ref = rv._link_crossing_report_reference(links, sample_limit=8, **kw)
            new = rv._link_crossing_report(links, sample_limit=8, **kw)
            assert new == ref, kw
            n_crossings += ref[0]
    assert n_crossings > 10  # the comparison includes real crossings


def test_fast_crossing_report_scales_to_a_large_bounded_net():
    """A NASA-sized net (~100 data-line points) audits in seconds."""
    wall = _bezier_wall()
    res = solve_flowfield(0.02, 10.0, 1.2, wall, n_char=96, dtheta_limit_deg=0.25,
                          mass_tol=0.05)
    segs = rv.characteristic_net_segments(res["rows"])
    t0 = time.perf_counter()
    count, _ = rv._link_crossing_report(segs, sample_limit=8)
    elapsed = time.perf_counter() - t0
    assert len(segs) > 5000
    assert count >= 0
    assert elapsed < 10.0
