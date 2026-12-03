"""Continuous curves, polynomial interval extrema, and uniform feasible retiming."""

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import BPoly, PPoly, make_interp_spline


def interval_extrema(poly):
    """Exact polynomial critical points, not just the displayed sample points.

    Tiny roundoff coefficients are dropped in normalized local coordinates so
    millisecond intervals and near-constant pinned joints remain well conditioned.
    """
    dimensions = poly.c.shape[2]
    minimum, maximum = np.full(dimensions, np.inf), np.full(dimensions, -np.inf)
    for k, (start, end) in enumerate(zip(poly.x[:-1], poly.x[1:])):
        width = end - start
        if width <= 0:
            continue
        degree = poly.c.shape[0] - 1
        coeff = poly.c[:, k] * width ** np.arange(degree, -1, -1)[:, None]
        for j in range(dimensions):
            c = coeff[:, j]
            derivative = np.polyder(c)
            tolerance = max(float(np.max(np.abs(derivative), initial=0)), 1.0) * 1e-12
            significant = np.flatnonzero(np.abs(derivative) > tolerance)
            roots = np.roots(derivative[significant[0]:]) if len(significant) else []
            candidates = [0.0, 1.0] + [float(r.real) for r in roots
                if abs(r.imag) < 1e-8 and 0 < r.real < 1]
            values = np.polyval(c, candidates)
            minimum[j] = min(minimum[j], float(np.min(values)))
            maximum[j] = max(maximum[j], float(np.max(values)))
    return minimum, maximum


@dataclass
class TimedCurve:
    poly: PPoly
    duration: float
    scale: float = 1.0
    _extrema_cache: dict = field(default_factory=dict, repr=False)

    def evaluate(self, time, derivative=0):
        values = self.poly(np.clip(np.asarray(time) / self.scale, 0, self.poly.x[-1]), nu=derivative)
        return values / self.scale ** derivative

    def extrema(self, derivative=0):
        if derivative not in self._extrema_cache:
            self._extrema_cache[derivative] = interval_extrema(self.poly.derivative(derivative))
        lo, hi = self._extrema_cache[derivative]
        return lo / self.scale ** derivative, hi / self.scale ** derivative

    def ratios(self, limits):
        return {key: float(np.max(np.maximum(np.abs(lo), np.abs(hi)) / bound))
                for derivative, key, bound in ((1, "velocity", limits.velocity),
                                               (2, "acceleration", limits.acceleration),
                                               (3, "jerk", limits.jerk))
                for lo, hi in [self.extrema(derivative)]}

    def retime(self, limits, period=0.001):
        # Apply scaling from the unscaled polynomial, so repeated calls do not
        # accumulate timing changes. Endpoints and spatial shape are unchanged.
        ratios = TimedCurve(self.poly, float(self.poly.x[-1]), _extrema_cache=self._extrema_cache).ratios(limits)
        scale = max(ratios["velocity"], np.sqrt(ratios["acceleration"]), np.cbrt(ratios["jerk"]))
        duration = max(period, np.ceil(self.poly.x[-1] * scale * (1 + 1e-8) / period) * period)
        return TimedCurve(self.poly, float(duration), float(duration / self.poly.x[-1]), self._extrema_cache)

    def samples(self, period=0.001):
        times = np.linspace(0, self.duration, max(2, int(np.ceil(self.duration / period)) + 1))
        return times, self.evaluate(times), self.evaluate(times, 1), self.evaluate(times, 2)


def recorded_curve(clip, names, baseline):
    """Reconstruct q/v/a at all recorded knots; missing joints are constant."""
    times = clip.times
    if len(times) == 1 or clip.duration <= 0:
        times = np.array([0.0, .001])
    indices = {name: i for i, name in enumerate(names)}
    points = []
    for point in clip.source["points"]:
        q, v, a = np.asarray(baseline).copy(), np.zeros(len(names)), np.zeros(len(names))
        for i, name in enumerate(clip.names):
            if name not in indices:
                continue
            j = indices[name]
            q[j] = point["positions"][i]
            v[j] = point.get("velocities", [0] * len(clip.names))[i]
            a[j] = point.get("accelerations", [0] * len(clip.names))[i]
        points.append([q, v, a])
    if len(points) == 1:
        points *= 2
    poly = PPoly.from_bernstein_basis(BPoly.from_derivatives(times, points, extrapolate=False))
    return TimedCurve(poly, float(times[-1]))


def smooth_path(path):
    q = np.asarray(path, dtype=float)
    if q.ndim != 2 or not len(q) or not np.isfinite(q).all():
        raise ValueError("规划路径必须是非空有限二维数组")
    q = q[np.r_[True, np.linalg.norm(np.diff(q, axis=0), axis=1) > 1e-10]]
    if len(q) == 1:
        q = np.repeat(q, 2, axis=0)
        s = np.array([0.0, 1.0])
    else:
        s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        s /= s[-1]
    zero = np.zeros(q.shape[1])
    spline = make_interp_spline(s, q, k=5, bc_type=([(1, zero), (2, zero)], [(1, zero), (2, zero)]))
    pieces = [PPoly.from_spline((spline.t, spline.c[:, i], spline.k)) for i in range(q.shape[1])]
    # Remove repeated clamped knots, retaining only [0, 1] polynomial intervals.
    x = pieces[0].x
    valid = (np.diff(x) > 0) & (x[:-1] >= 0) & (x[1:] <= 1)
    breaks = np.r_[x[:-1][valid], 1.0]
    poly = PPoly(np.stack([p.c[:, valid] for p in pieces], axis=2), breaks, extrapolate=False)
    return TimedCurve(poly, 1.0)
