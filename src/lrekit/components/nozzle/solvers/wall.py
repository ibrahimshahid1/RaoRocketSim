"""
wall_model.py – Spline-based wall geometry for MOC nozzle design.

Provides a SplineWall class that the MOC solver queries for:
  - r(x):            wall radius at axial position x
  - theta(x):        wall angle (atan(dr/dx)) at x
  - intersect_char(): where an incoming characteristic hits the wall
"""

from __future__ import annotations
import math
import numpy as np


class SplineWall:
    """
    Cubic Hermite spline wall with clamped endpoint slopes.

    The wall is defined by knot points (x_k, r_k) with computed
    tangent slopes, plus clamped slopes at the endpoints:
      - Start: slope = tan(theta_n)  (inflection)
      - End:   slope ≈ 0             (near-parallel exit)
    """

    def __init__(self, x_knots: np.ndarray, r_knots: np.ndarray,
                 slope_start: float, slope_end: float = 0.0):
        self.x_knots = np.asarray(x_knots, dtype=float)
        self.r_knots = np.asarray(r_knots, dtype=float)
        self.n = len(x_knots)

        self.slopes = self._fritsch_carlson(
            self.x_knots, self.r_knots, slope_start, slope_end
        )

        self.x_start = float(x_knots[0])
        self.x_end = float(x_knots[-1])
        self.slope_basis = "fritsch_carlson"

    @staticmethod
    def _fritsch_carlson(x, y, m0, mn):
        """
        Fritsch-Carlson monotone cubic slopes.
        Guarantees no overshoot between monotonic knots.
        """
        n = len(x)
        m = np.zeros(n)
        m[0] = m0
        m[-1] = mn

        delta = np.zeros(n - 1)
        for i in range(n - 1):
            h = x[i + 1] - x[i]
            if h > 1e-15:
                delta[i] = (y[i + 1] - y[i]) / h

        for i in range(1, n - 1):
            if delta[i - 1] * delta[i] <= 0:
                m[i] = 0.0
            else:
                m[i] = 0.5 * (delta[i - 1] + delta[i])

        for i in range(n - 1):
            if abs(delta[i]) < 1e-15:
                m[i] = 0.0
                m[i + 1] = 0.0
                continue
            alpha = m[i] / delta[i]
            beta = m[i + 1] / delta[i]
            tau = alpha * alpha + beta * beta
            if tau > 9.0:
                s = 3.0 / math.sqrt(tau)
                m[i] = s * alpha * delta[i]
                m[i + 1] = s * beta * delta[i]

        return m

    @classmethod
    def from_solved_nodes(cls, x_knots, r_knots, theta_knots) -> "SplineWall":
        """Cubic Hermite through solved wall nodes with the SOLVED slopes.

        ``theta_knots`` are the flow (= wall) angles a wall construction
        solved at each node (e.g. a Rao BVP's B-D-E wall nodes); the knot
        slopes are ``tan(theta)`` instead of the Fritsch-Carlson secant
        estimate, so the interpolant carries the solved wall curvature.
        No monotonicity limiter is applied: the solved angles are data, and
        a Rao wall legitimately rises above theta_B just past B (IBR-53 W1).
        """
        x = np.asarray(x_knots, dtype=float)
        r = np.asarray(r_knots, dtype=float)
        th = np.asarray(theta_knots, dtype=float)
        if x.ndim != 1 or x.shape != r.shape or x.shape != th.shape:
            raise ValueError("x, r and theta must be 1-D arrays of equal length")
        if x.size < 2:
            raise ValueError("need at least two wall nodes")
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(r))
                and np.all(np.isfinite(th))):
            raise ValueError("wall nodes must be finite")
        if np.any(np.diff(x) <= 0.0):
            raise ValueError("wall node x must be strictly increasing")
        if np.any(np.abs(th) >= 0.5 * math.pi):
            raise ValueError("wall angles must lie in (-90, 90) degrees")
        wall = cls.__new__(cls)
        wall.x_knots = x
        wall.r_knots = r
        wall.n = int(x.size)
        wall.slopes = np.tan(th)
        wall.x_start = float(x[0])
        wall.x_end = float(x[-1])
        wall.slope_basis = "solved_wall_angles"
        return wall

    @classmethod
    def from_controls(cls, control_r: np.ndarray,
                      Nx: float, Ny: float,
                      Ex: float, Ey: float,
                      theta_n: float) -> SplineWall:
        n_ctrl = len(control_r)
        x_knots = np.linspace(Nx, Ex, n_ctrl + 2)
        r_knots = np.concatenate([[Ny], np.asarray(control_r), [Ey]])
        return cls(x_knots, r_knots,
                   slope_start=math.tan(theta_n), slope_end=0.0)

    def _find_segment(self, x: float) -> int:
        if x <= self.x_knots[0]:
            return 0
        if x >= self.x_knots[-1]:
            return self.n - 2
        idx = int(np.searchsorted(self.x_knots, x)) - 1
        return max(0, min(idx, self.n - 2))

    def _hermite_eval(self, seg: int, x: float) -> tuple[float, float]:
        x0 = self.x_knots[seg]
        x1 = self.x_knots[seg + 1]
        r0 = self.r_knots[seg]
        r1 = self.r_knots[seg + 1]
        m0 = self.slopes[seg]
        m1 = self.slopes[seg + 1]

        h = x1 - x0
        if h < 1e-15:
            return r0, m0

        t = (x - x0) / h
        t2 = t * t
        t3 = t2 * t

        r = (2*t3 - 3*t2 + 1)*r0 + (t3 - 2*t2 + t)*h*m0 + \
            (-2*t3 + 3*t2)*r1 + (t3 - t2)*h*m1

        dr_dt = (6*t2 - 6*t)*r0 + (3*t2 - 4*t + 1)*h*m0 + \
                (-6*t2 + 6*t)*r1 + (3*t2 - 2*t)*h*m1
        dr_dx = dr_dt / h

        return float(r), float(dr_dx)

    def r(self, x: float) -> float:
        seg = self._find_segment(x)
        r_val, _ = self._hermite_eval(seg, x)
        return r_val

    def dr_dx(self, x: float) -> float:
        seg = self._find_segment(x)
        _, slope = self._hermite_eval(seg, x)
        return slope

    def theta(self, x: float) -> float:
        return math.atan(self.dr_dx(x))

    def intersect_char(self, x0: float, r0: float,
                       char_slope: float,
                       tol: float = 1e-10, max_iter: int = 30) -> tuple[float, float]:
        """
        Find where a characteristic line from (x0, r0) with given
        slope (dr/dx along the characteristic) intersects this wall.

        Solves: r0 + char_slope*(x - x0) = wall.r(x) for x.
        Uses Newton's method.
        """
        x_guess = x0 + 0.01 * (self.x_end - self.x_start)
        if x_guess > self.x_end:
            x_guess = 0.5 * (x0 + self.x_end)

        for _ in range(max_iter):
            r_char = r0 + char_slope * (x_guess - x0)
            r_wall = self.r(x_guess)
            dr_wall = self.dr_dx(x_guess)

            f = r_char - r_wall
            df = char_slope - dr_wall

            if abs(df) < 1e-15:
                break
            dx = -f / df
            x_guess += dx

            x_guess = max(self.x_start, min(x_guess, self.x_end))

            if abs(dx) < tol:
                break

        x_hit = x_guess
        r_hit = self.r(x_hit)
        return x_hit, r_hit

    def sample(self, n: int = 100) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xs = np.linspace(self.x_start, self.x_end, n)
        rs = np.array([self.r(x) for x in xs])
        thetas = np.array([self.theta(x) for x in xs])
        return xs, rs, thetas
