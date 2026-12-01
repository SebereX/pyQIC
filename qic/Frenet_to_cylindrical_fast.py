"""Convert a near-axis surface to cylindrical coordinates in batches.

This follows the expansion and interpolation in Frenet_to_cylindrical.py.
Only the evaluation and root search are batched; the surface is unchanged.
"""

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import root_scalar

from .Frenet_to_cylindrical import Frenet_to_cylindrical_residual_func
from .util_interp import PeriodicSpline


def _wrap_angle(angle):
    """Return an angular difference in [-pi, pi), including multi-turn inputs.

    Subtracting complete turns leaves small differences unchanged, avoiding
    the cancellation of adding and then subtracting pi near a root.
    """
    return angle - 2 * np.pi * np.floor((angle + np.pi) / (2 * np.pi))


class _SplineBundle:
    """Evaluate scalar splines together, preserving their order in the result.

    SciPy supports several coefficient columns on one BSpline. Splines with
    identical knots, degree and period can therefore share an evaluation.
    Including the period keeps the usual and half-helicity wrapping distinct.
    The last output axis indexes the input splines; preceding axes index phi.
    """

    def __init__(self, splines):
        groups = {}
        self.callables = []
        for i, wrapped in enumerate(splines):
            if not isinstance(wrapped, PeriodicSpline):
                self.callables.append((i, wrapped))
                continue
            spline = wrapped.sp_temp
            # Compare knot values rather than array identities: separately
            # constructed splines often have the same interpolation grid.
            key = (float(wrapped.period), spline.k, spline.extrapolate, spline.t.tobytes())
            groups.setdefault(key, []).append(i)
        self.size = len(splines)
        self.groups = []
        for indices in groups.values():
            first = splines[indices[0]]
            spline = first.sp_temp
            coefficients = np.stack([splines[i].sp_temp.c for i in indices], axis=-1)
            combined = BSpline(spline.t, coefficients, spline.k, extrapolate=spline.extrapolate)
            self.groups.append((indices, combined, first.period))

    def __call__(self, phi, derivative=False):
        values = np.empty(phi.shape + (self.size,))
        derivatives = np.empty_like(values) if derivative else None
        for indices, spline, period in self.groups:
            wrapped = np.mod(phi, period)
            values[..., indices] = spline(wrapped)
            if derivative:
                derivatives[..., indices] = spline(wrapped, nu=1)
        # Also support user-supplied callables. Only the Newton derivative is
        # approximated here; convergence still uses the original function.
        for i, function in self.callables:
            values[..., i] = function(phi)
            if derivative:
                h = 1e-5
                derivatives[..., i] = (function(phi + h) - function(phi - h)) / (2 * h)
        return values, derivatives


def _surface_harmonics(q, r, theta):
    """Separate the expansion into angular weights and spline coefficients.

    Each term is (radial power, attribute suffix, theta dependence), matching
    the r1/r2/r3 expressions in the original converter. Interpolation is linear,
    so we can spline each harmonic once and combine it for any theta row.
    """
    terms = [(1, '1c', np.cos(theta)), (1, '1s', np.sin(theta))]
    if q.order != 'r1':
        terms += [(2, '20', np.ones_like(theta)),
                  (2, '2c', np.cos(2 * theta)), (2, '2s', np.sin(2 * theta))]
    if q.order == 'r3':
        terms += [(3, '3c1', np.cos(theta)), (3, '3s1', np.sin(theta)),
                  (3, '3c3', np.cos(3 * theta)), (3, '3s3', np.sin(3 * theta))]
    weights = np.column_stack([angular for power, suffix, angular in terms])
    samples, splines = [], []
    for coordinate in 'XYZ':
        for power, suffix, angular in terms:
            # Tangential displacement starts at r2. Broadcast scalar higher
            # order coefficients onto the same phi grid as the array inputs.
            data = (np.zeros(q.nphi) if coordinate == 'Z' and power == 1 else
                    r ** power * getattr(q, coordinate + suffix + '_untwisted'))
            data = np.broadcast_to(data, q.phi.shape)
            samples.append(data)
            # X/Y follow the signed normal/binormal for half helicity;
            # tangential Z keeps the original converter's ordinary period.
            splines.append(q.convert_to_spline(
                data, half_period=q.flag_half and coordinate != 'Z', varphi=False))
    # samples[coordinate, harmonic, phi]; weights[theta, harmonic]. Keep the
    # samples for constructing reference splines if a row needs a scalar solve.
    samples = np.array(samples).reshape(3, len(terms), q.phi.size)
    return weights, samples, splines


def Frenet_to_cylindrical_fast(self, r, ntheta=20, nphi=None, theta=None,
                               phi=None, *, tol=2e-14, maxiter=12):
    """Return ``(R, Z, phi0)`` with shape ``(ntheta, nphi)``.

    Uses batched Newton steps on
    ``wrap(phi0 - phi + atan2(displacement_phi, R0 + displacement_R))``.
    The original degree-seven splines and signed half-helicity frame are
    preserved; no surface resampling or lower-order interpolation is used.
    Unconverged points use the reference bracketed scalar solver. Custom
    theta/phi grids follow ``Frenet_to_cylindrical``'s conventions.

    Derivatives are analytic for PeriodicSpline objects; arbitrary frame
    callables use a centered difference for Newton's derivative only.
    ``tol`` is the Newton angular residual tolerance in radians. The fallback
    follows the reference bracket/interval convergence criterion, including
    at small discontinuities in smoothed frame callables. A failed fallback
    raises ``RuntimeError`` instead of returning an unconverged root.
    Points numerically on the cylindrical axis (undefined toroidal angle) and
    false bracket convergence on the opposite ray also raise ``RuntimeError``.
    As in the original, a single-valued near-axis surface is assumed; folded
    surfaces with several intersections need an explicit branch choice.
    The method uses one process, has no JIT startup, and does not cache geometry.
    """
    if not np.isfinite(tol) or tol <= 0 or maxiter < 0:
        raise ValueError('tol must be positive and finite, and maxiter nonnegative')
    # Use the same angle grids as the reference converter.
    if theta is None:
        theta = np.linspace(0, 2 * np.pi, ntheta, endpoint=False)
    if phi is None:
        nphi = self.nphi if nphi is None else nphi
        phi = np.linspace(0, 2 * np.pi / self.nfp, nphi, endpoint=False)
    theta, phi = np.asarray(theta, dtype=float), np.asarray(phi, dtype=float)
    if (theta.ndim != 1 or phi.ndim != 1 or not theta.size or not phi.size
            or not np.all(np.isfinite(theta)) or not np.all(np.isfinite(phi))):
        raise ValueError('theta and phi must be nonempty finite one-dimensional grids')

    weights, samples, harmonics = _surface_harmonics(self, r, theta)
    nharmonics = weights.shape[1]
    geometry = [self.R0_func, self.Z0_func,
                self.normal_R_spline, self.normal_phi_spline, self.normal_z_spline,
                self.binormal_R_spline, self.binormal_phi_spline, self.binormal_z_spline,
                self.tangent_R_spline, self.tangent_phi_spline, self.tangent_z_spline]
    ngeometry = len(geometry)
    bundle = _SplineBundle(geometry + harmonics)

    def evaluate(phi0, theta_rows, derivative=False):
        """Evaluate points in the cylindrical basis at their axis angle phi0.

        Inputs are flat point arrays. frame[point, vector, component] contains
        (normal, binormal, tangent), each with components (R, phi, z).
        displacement[point, vector] contains the corresponding (X, Y, Z).
        """
        values, derivatives = bundle(phi0, derivative)
        angular_weights = weights[theta_rows, None, :]
        coefficients = values[:, ngeometry:].reshape(-1, 3, nharmonics)
        displacement = np.sum(coefficients * angular_weights, axis=-1)
        frame = values[:, 2:ngeometry].reshape(-1, 3, 3)

        # r_surface = r_axis + X normal + Y binormal + Z tangent. Keep the
        # components in the local cylindrical basis; no Cartesian rotation is
        # needed to recover R, z, or the angular offset atan2(B, A).
        components = displacement[:, :, None] * frame
        position = np.sum(components, axis=1)
        position[:, 0] += values[:, 0]  # R0
        position[:, 2] += values[:, 1]  # Z0

        # If R is no larger than rounding in the summed terms, its azimuth
        # cannot be determined. Mark it invalid for Newton and check it again
        # after fallback; atan2(0, 0) must not count as a converged angle.
        scale = np.abs(values[:, 0]) + np.sum(np.abs(components[:, :, :2]), axis=(1, 2))
        on_axis = np.hypot(position[:, 0], position[:, 1]) <= 32 * np.finfo(float).eps * scale
        position[on_axis, :2] = np.nan
        if not derivative:
            return position

        # Product rule for the same components. Newton only uses R and phi
        # components, so the axis contribution needed here is dR0/dphi0.
        dcoefficients = derivatives[:, ngeometry:].reshape(-1, 3, nharmonics)
        ddisplacement = np.sum(dcoefficients * angular_weights, axis=-1)
        dframe = derivatives[:, 2:ngeometry].reshape(-1, 3, 3)
        dposition = np.sum(ddisplacement[:, :, None] * frame
                           + displacement[:, :, None] * dframe, axis=1)
        dposition[:, 0] += derivatives[:, 0]
        return position, dposition

    # Flatten the surface for the root search. theta_rows maps each point back
    # to its angular weights, even after converged points leave the active set.
    shape = (theta.size, phi.size)
    theta_rows = np.repeat(np.arange(theta.size), phi.size)
    target = np.tile(phi, theta.size)
    phi0 = target.copy()
    lower, upper = target - 1 / self.nfp, target + 1 / self.nfp
    active = np.ones(phi0.shape, dtype=bool)
    for _ in range(maxiter):
        indices = np.flatnonzero(active)
        current = phi0[indices]
        position, dposition = evaluate(current, theta_rows[indices], derivative=True)
        a, b = position[:, 0], position[:, 1]

        # x + i*y = exp(i*phi0) * (A + i*B), so the surface angle is
        # phi0 + atan2(B, A) modulo 2*pi. Wrap just as the Cartesian residual
        # does. Away from the cut, differentiate atan2 for Newton:
        # f' = 1 + (A B' - B A') / (A^2 + B^2).
        residual = _wrap_angle(current - target[indices] + np.arctan2(b, a))
        converged = np.abs(residual) <= tol
        if np.all(converged):
            break
        with np.errstate(divide='ignore', invalid='ignore'):
            slope = 1 + (a * dposition[:, 1] - b * dposition[:, 0]) / (a * a + b * b)
            proposed = current - residual / slope
        # Keep Newton on the same near-axis branch as the reference bracket.
        # Invalid or stalled steps leave the active set and use Brent below.
        valid = np.isfinite(proposed) & (proposed >= lower[indices]) & (proposed <= upper[indices])
        active[indices] = ~converged & valid & (proposed != current)
        phi0[indices] = np.where(~converged & valid, proposed, current)
        if not np.any(active):
            break

    position = evaluate(phi0, theta_rows)
    residual = _wrap_angle(phi0 - target + np.arctan2(position[:, 1], position[:, 0]))
    failed = ~np.isfinite(residual) | (np.abs(residual) > tol)
    phi0, failed = phi0.reshape(shape), failed.reshape(shape)
    for j in np.flatnonzero(np.any(failed, axis=1)):
        # Reconstruct the reference X/Y/Z splines only for rows that need a
        # bracketed solve. Use the original samples, without another resampling.
        row_data = np.sum(samples * weights[j, None, :, None], axis=1)
        row_splines = [self.convert_to_spline(
            data, half_period=self.flag_half and coordinate != 2, varphi=False)
            for coordinate, data in enumerate(row_data)]
        for k in np.flatnonzero(failed[j]):
            phi_target = phi[k]
            try:
                result = root_scalar(
                    Frenet_to_cylindrical_residual_func,
                    # The original residual corrects at most one turn. Give
                    # it a principal target so custom multi-turn grids work.
                    args=(float(_wrap_angle(phi_target)), self, *row_splines),
                    bracket=(phi_target - 1 / self.nfp, phi_target + 1 / self.nfp),
                    xtol=1e-17, rtol=1e-15, maxiter=2000)
            except ValueError as error:
                if not np.all(np.isfinite(position[j * phi.size + k])):
                    raise RuntimeError(
                        f'Surface has undefined toroidal angle on the cylindrical axis '
                        f'or non-finite geometry at theta={theta[j]}, phi={phi[k]}') from error
                raise RuntimeError(
                    f'Could not bracket surface point theta={theta[j]}, phi={phi[k]}') from error
            if not result.converged:
                raise RuntimeError(f'Could not convert surface point theta={theta[j]}, phi={phi[k]}')
            phi0[j, k] = result.root
    if np.any(failed):
        # Match the reference solver's bracket convergence at small seam
        # discontinuities in user-supplied/smoothed frame callables as well.
        position = evaluate(phi0.ravel(), theta_rows)

    # Brent's interval convergence alone does not prove a root: an angular
    # branch cut can have opposite signs at its ends without crossing zero.
    # Check that the result has a defined azimuth and faces the target ray.
    if not np.all(np.isfinite(position)):
        raise RuntimeError('Surface has undefined toroidal angle on the cylindrical axis or non-finite geometry')
    delta = phi0.ravel() - target
    target_projection = position[:, 0] * np.cos(delta) - position[:, 1] * np.sin(delta)
    if np.any(target_projection <= 0):
        raise RuntimeError('Surface root search converged at an angular branch cut, opposite the target ray')
    R = np.hypot(position[:, 0], position[:, 1]).reshape(shape)
    Z = position[:, 2].reshape(shape)
    return R, Z, phi0
